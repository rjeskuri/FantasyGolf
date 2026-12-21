"""Portable baseline inputs: `fantasygolf.research_inputs` and `fantasygolf.entry_form`.

The contract these tests pin (docs/design.md specifies the normalized tables, docs/data-source.md
their sources and what happens when one is missing):

`entry_form.read_groups(path) -> DataFrame` reads the league entry-form workbook (.xlsx: the
first worksheet and its shared strings). Each roster slot `E<row>` carries a `list` data
validation whose `formula1` is a single-column absolute range on that sheet (`$H$30:$H$32`); the
slot's group number is in `D<row>`, a number or text ending in `*`. The frame has exactly the
columns `group` (int) and `entry_name` (the candidate cell's text, stripped), one row per
candidate, ordered by group. Other data validations (other cells, other types) are ignored. It
raises `ValueError` unless the groups are exactly 1..20, no candidate repeats within a group and
every group range is such a single-column range.

`research_inputs.load_inputs(input_root, *, output_root=None) -> InputBundle` reads an input
root laid out like the reference `data/` directory, so it can be pointed at real data, and never
writes to it:

- `fantasygolf.duckdb`, opened read-only: `main.players`, `main.player_xref`, `main.events`,
  `main.results`, `main.season_stats`, `pga_archive.tournament_results`.
- `manual/`: `tour_departures.csv`, `tour_graduates.csv`, `historical_field_corrections.csv`,
  `historical_payout_editions.csv` and `historical_payout_players.csv` (reviewed payout boards),
  `identity_overrides.csv` (`name,player_id,effective_from,effective_to,evidence_url`) and the
  entry form, `entry_form.xlsx`.
- `raw/analytics-schedules/<year>.json` and `raw/pgatour-public/<year>/schedule.json`: cached
  pgatour.com schedules, `{"url", "downloaded", "data": [entries]}`.
- `raw/developmental/schedule-<year>.json` and one `raw/developmental/<event id>.json` board per
  Korn Ferry Tour event, in the same envelope.

`InputBundle` attributes:

- `features`: name -> DataFrame of feature sources, at least `schedules` (one row per schedule
  entry; a missing purse stays missing), `skill` (one row per player and season with a strokes
  gained average: `ott`, `approach`, `around_green`, `putting`, `total` from stats 02567, 02568,
  02569, 02564, 02675, `rounds` from 02675 MEASURED ROUNDS; a missing component stays missing),
  `players`, `identity` (the identity evidence), `status` (tour departures), `graduates` and
  `developmental` (verified boards; `player_id` is `pgatour:` plus the board id zero-padded to
  five digits, `known_on` the event's closing date).
- `labels`: name -> DataFrame of realized outcomes, at least `payouts` and `fields`. No name is
  in both and no feature table carries `money`. `payouts` (`year`, `event_id`, `player_id`,
  `name`, `pos`, `money`) holds archive rows whose `check_status` is 'winner and payout match',
  the reviewed boards (which replace the archive for their event) and `main.results` rows for
  events neither covers; `event_id` is the tournament id the schedules use (`R2016010`).
  `fields` (`event_id`, `player_id`, `pos`) holds the entrants of payout events whose every
  entrant is resolved.
- `groups`: `group`, `entry_name`, `player_id` for every entry-form candidate.
- `coverage`: one row per source with `kind` (`file`, `table`, `identity`), `source` (a path
  relative to the input root, `<schema>.<table>`, or the name as published) and `status`
  (`present`, `missing`, `unresolved`); `rows` is a table's row count, missing (not 0) when the
  table is.
- `inventory`: `path` (relative to the input root, `/`-separated) and `sha256` of every input
  file read, the database included.

With an `output_root` it writes `inventory.csv`, `coverage.csv`, `groups.csv` and every table as
`features/<name>.csv` or `labels/<name>.csv` there and nowhere else; without one it writes
nothing. An `output_root` equal to or inside `input_root` raises `ValueError`.

Identity: a name resolves only to the one player it can mean. A name matching no player, or
several, keeps a missing `player_id` and gets an `unresolved` coverage row: never guessed. An
override resolves a name only on a row its dated window covers (`effective_from` to
`effective_to`, inclusive; a blank `effective_to` is open-ended): payout rows are dated by their
event, and entry-form names, the current decision, only by an open-ended override. A field
correction resolves the one archive row it names. A missing source gives a `missing` coverage
row and no rows, never zeros.

The fixture players are fictional. Two are named Jon Avery (`pgatour:90001`, born 1958, and
`pgatour:90002`, born 1999); an override from 2024-07-01 names the contemporary one, and a field
correction names the older one at the 2015 Synthetic Desert Open. Two are named Kai Moreno; the
only override for that name (`pgatour:90011`) ended in 2012, before a 2025 archive row that
carries no player id. Nobody is named Wren Halvorsen.
"""

# noqa: I001 until fantasygolf.research_inputs exists, ruff files it under third-party.
from __future__ import annotations  # noqa: I001

import contextlib
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

import duckdb
import pandas as pd
import pytest

from fantasygolf.entry_form import read_groups
from fantasygolf.research_inputs import InputBundle, load_inputs

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

FEATURES = {"schedules", "skill", "players", "identity", "status", "graduates", "developmental"}
LABELS = {"payouts", "fields"}
COLUMNS = {
    "schedules": {"year", "event_id", "name", "start_date", "purse"},
    "skill": {"player_id", "year", "ott", "approach", "around_green", "putting", "total", "rounds"},
    "players": {"player_id", "full_name", "birth_date", "turned_pro"},
    "identity": {"player_id"},
    "status": {"player_id", "known_on", "effective_on", "event"},
    "graduates": {"season", "known_on", "player_id"},
    "developmental": {"event_id", "player_id", "finish", "known_on", "route"},
    "payouts": {"year", "event_id", "player_id", "name", "pos", "money"},
    "fields": {"event_id", "player_id", "pos"},
}
GROUP_COLUMNS = {"group", "entry_name", "player_id"}
COVERAGE_COLUMNS = {"kind", "source", "status", "rows"}
TABLES = [
    "main.players",
    "main.player_xref",
    "main.events",
    "main.results",
    "main.season_stats",
    "pga_archive.tournament_results",
]
# The reference checkout's orchestration graph: none of it may be imported.
REFERENCE_ONLY = {
    "fantasygolf.analytics",
    "fantasygolf.store",
    "fantasygolf.career_analysis",
    "fantasygolf.sources.developmental",
    "fantasygolf.sources.reviewed_payouts",
    "fantasygolf.sources.payout_archive",
    "fantasygolf.sources.entry_archive",
    "fantasygolf.sources.player_ages",
    "fantasygolf.sources.season_context",
    "fantasygolf.sources.pgatour.public_pages",
}

# ---------------------------------------------------------------- synthetic players

JON_OLD, JON_NEW = "pgatour:90001", "pgatour:90002"
KAI_OLD, KAI_NEW = "pgatour:90011", "pgatour:90012"
BRYN, OLAFUR, LIOR = "pgatour:90021", "pgatour:90022", "pgatour:90023"

# player_id, full_name, birth_date, turned_pro
NAMED_PLAYERS = [
    (JON_OLD, "Jon Avery", "1958-04-02", 1980),
    (JON_NEW, "Jon Avery", "1999-09-14", 2024),
    (KAI_OLD, "Kai Moreno", "1969-06-21", 1991),
    (KAI_NEW, "Kai Moreno", "2000-01-30", 2022),
    (BRYN, "Bryn Castellan", None, None),
    (OLAFUR, "Olafur Brekke", "1995-11-03", 2017),
    (LIOR, "Lior Okonkwo", "1990-02-17", 2012),
]
FIRST_NAMES = [
    "Ari", "Beau", "Cal", "Dov", "Eli", "Finn", "Gus", "Hal", "Ira", "Jem",
    "Kip", "Lev", "Max", "Ned", "Oz", "Pax", "Rey", "Sol", "Tam", "Vik",
]  # fmt: skip
GENERIC = {
    group: [f"{FIRST_NAMES[group - 1]} {last}" for last in ("Quillon", "Marsden")]
    for group in range(1, 21)
}
GENERIC_IDS = {
    name: f"pgatour:91{group:02d}{i}"
    for group, names in GENERIC.items()
    for i, name in enumerate(names)
}
# Names exactly as the form's cells publish them.
FORM_EXTRA = {
    3: ["Jon Avery"],
    7: ["Kai Moreno"],
    11: ["Wren Halvorsen"],
    12: [" Bryn Castellan "],
    15: ["Ólafur Brekke"],
}
FORM = {group: GENERIC[group] + FORM_EXTRA.get(group, []) for group in range(1, 21)}
FORM_LABELS = {7: "7*", 20: "20*"}
FORM_ROWS = sum(len(names) for names in FORM.values())

# ---------------------------------------------------------------- synthetic sources

URL = "https://example.test"
DOWNLOADED = "2026-11-01T00:00:00+00:00"
OK = "winner and payout match"

# file -> (tournament id, name, year, displayDate, purse)
SCHEDULES = {
    "raw/analytics-schedules/2015.json": [
        ("R2015010", "Synthetic Desert Open", 2015, "Mar 5 - 8", "$6,000,000"),
    ],
    "raw/analytics-schedules/2016.json": [
        ("R2016010", "Synthetic Desert Open", 2016, "Mar 3 - 6", "$6,200,000"),
        ("R2016020", "Synthetic Bay Invitational", 2016, "Apr 14 - 17", "$6,800,000"),
        ("R2016030", "Synthetic Harbor Classic", 2016, "May 5 - 8", "$7,000,000"),
        ("R2016040", "Synthetic Lakes Pro-Am", 2016, "Jun 9 - 12", None),
    ],
    "raw/analytics-schedules/2025.json": [
        ("R2025010", "Synthetic Desert Open", 2025, "Mar 6 - 9", "$9,000,000"),
        ("R2025020", "Synthetic Canyon Classic", 2025, "Apr 10 - 13", "$7,500,000"),
    ],
    "raw/pgatour-public/2026/schedule.json": [
        ("R2026010", "Synthetic Spring Invitational", 2026, "Mar 5 - 8", "$8,000,000"),
    ],
}
# (year, event_id) -> (start date, purse); None is a missing purse.
EXPECTED_SCHEDULES = {
    (2015, "R2015010"): ("2015-03-05", 6_000_000.0),
    (2016, "R2016010"): ("2016-03-03", 6_200_000.0),
    (2016, "R2016020"): ("2016-04-14", 6_800_000.0),
    (2016, "R2016030"): ("2016-05-05", 7_000_000.0),
    (2016, "R2016040"): ("2016-06-09", None),
    (2025, "R2025010"): ("2025-03-06", 9_000_000.0),
    (2025, "R2025020"): ("2025-04-10", 7_500_000.0),
    (2026, "R2026010"): ("2026-03-05", 8_000_000.0),
}

# season, event_id, Player, Position, player_id, money_usd, check_status
ARCHIVE = [
    (2015, "R2015010", "Bryn Castellan", "1", BRYN, 1_080_000.0, OK),
    (2015, "R2015010", "Jon Avery", "T2", None, 528_000.0, OK),
    (2015, "R2015010", "Lior Okonkwo", "CUT", LIOR, 0.0, OK),
    (2016, "R2016010", "Bryn Castellan", "1", BRYN, 1_116_000.0, OK),
    (2016, "R2016010", "Jon Avery", "2", None, 669_600.0, OK),
    (2016, "R2016010", "Lior Okonkwo", "CUT", LIOR, 0.0, OK),
    (2016, "R2016020", "Lior Okonkwo", "1", LIOR, 999_999.0, "winner payout differs"),
    (2016, "R2016020", "Bryn Castellan", "2", BRYN, 1.0, "winner payout differs"),
    (2016, "R2016030", "Lior Okonkwo", "1", LIOR, None, "winner payout unavailable"),
    (2016, "R2016030", "Bryn Castellan", "CUT", BRYN, 0.0, "winner payout unavailable"),
    (2025, "R2025010", "Jon Avery", "1", None, 1_620_000.0, OK),
    (2025, "R2025010", "Olafur Brekke", "T2", OLAFUR, 792_000.0, OK),
    (2025, "R2025010", "Kai Moreno", "CUT", KAI_NEW, 0.0, OK),
    (2025, "R2025020", "Bryn Castellan", "1", BRYN, 1_350_000.0, OK),
    (2025, "R2025020", "Kai Moreno", "3", None, 345_000.0, OK),
]
# The reviewed board for R2016030: year, event_id, event_name, player_id, name, pos, money
BOARD = [
    (2016, "R2016030", "Synthetic Harbor Classic", LIOR, "Lior Okonkwo", "1", 1_260_000.0),
    (2016, "R2016030", "Synthetic Harbor Classic", BRYN, "Bryn Castellan", "CUT", 0.0),
]
# main.results for the 2026 event: player_id, position_text, position, earnings_official
RESULTS = [
    (JON_NEW, "1", 1, 1_440_000.0),
    (BRYN, "T2", 2, 872_000.0),
    (KAI_NEW, "CUT", None, 0.0),
]
# (year, event_id, player_id, name, pos, money); None is an unresolved player.
EXPECTED_PAYOUTS = {
    (2015, "R2015010", BRYN, "Bryn Castellan", "1", 1_080_000.0),
    (2015, "R2015010", JON_OLD, "Jon Avery", "T2", 528_000.0),
    (2015, "R2015010", LIOR, "Lior Okonkwo", "CUT", 0.0),
    (2016, "R2016010", BRYN, "Bryn Castellan", "1", 1_116_000.0),
    (2016, "R2016010", None, "Jon Avery", "2", 669_600.0),
    (2016, "R2016010", LIOR, "Lior Okonkwo", "CUT", 0.0),
    (2016, "R2016030", LIOR, "Lior Okonkwo", "1", 1_260_000.0),
    (2016, "R2016030", BRYN, "Bryn Castellan", "CUT", 0.0),
    (2025, "R2025010", JON_NEW, "Jon Avery", "1", 1_620_000.0),
    (2025, "R2025010", OLAFUR, "Olafur Brekke", "T2", 792_000.0),
    (2025, "R2025010", KAI_NEW, "Kai Moreno", "CUT", 0.0),
    (2025, "R2025020", BRYN, "Bryn Castellan", "1", 1_350_000.0),
    (2025, "R2025020", None, "Kai Moreno", "3", 345_000.0),
    (2026, "R2026010", JON_NEW, "Jon Avery", "1", 1_440_000.0),
    (2026, "R2026010", BRYN, "Bryn Castellan", "T2", 872_000.0),
    (2026, "R2026010", KAI_NEW, "Kai Moreno", "CUT", 0.0),
}

SG_STATS = {
    "ott": "02567",
    "approach": "02568",
    "around_green": "02569",
    "putting": "02564",
    "total": "02675",
}
# (player, season) -> averages and measured rounds; an absent component has no value.
SKILL = {
    (BRYN, 2016): {"total": 1.05, "rounds": 70},
    (BRYN, 2025): {
        "ott": 0.41,
        "approach": 0.25,
        "around_green": -0.10,
        "putting": 0.30,
        "total": 0.86,
        "rounds": 62,
    },
    (OLAFUR, 2025): {"total": -0.20, "rounds": 40},
}

DEPARTURES = [
    (KAI_OLD, "Kai Moreno", "2012-11-02", "2012-12-31", "retired"),
    (LIOR, "Lior Okonkwo", "2025-08-01", "2025-08-15", "left_full_time_touring"),
]
GRADUATES = [(2025, "2024-10-06", OLAFUR, "Olafur Brekke", 3)]
# name, player_id, effective_from, effective_to
OVERRIDES = [
    ("Jon Avery", JON_NEW, "2024-07-01", ""),
    ("Kai Moreno", KAI_OLD, "2010-01-01", "2012-12-31"),
]

# Korn Ferry Tour: event id -> (name, displayDate, closing date, first board id)
DEVELOPMENTAL = {
    "H2025001": ("Synthetic Valley Classic", "Feb 6 - 9", "2025-02-09", 7001),
    "H2025002": ("Synthetic Coast Open", "Mar 13 - 16", "2025-03-16", 7101),
}

# A failed archive audit and an audited archive with a paid namesake still unresolved.
FAILED_BACKFILL = "R2016020"
AMBIGUOUS_BACKFILL = "R2025020"
BACKFILL_EDITIONS = "manual/payout_backfill_editions.csv"
FAILED_ROWS = [
    (LIOR, "Lior Okonkwo", "1", 3_950_000.11),
    (BRYN, "Bryn Castellan", "2", 2_950_000.12),
    (OLAFUR, "Olafur Brekke", "CUT", 0),
]


# ---------------------------------------------------------------- builders


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, data) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False))


def write_csv(path: Path, header: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def envelope(url: str, data) -> dict:
    return {"url": url, "downloaded": DOWNLOADED, "data": data}


def numeric_id(player_id: str) -> str:
    return player_id.split(":", 1)[1]


def all_players() -> list[tuple]:
    generic = [(pid, name, None, None) for name, pid in GENERIC_IDS.items()]
    return NAMED_PLAYERS + generic


def season_stat_rows() -> list[tuple]:
    rows = []
    for (player_id, season), values in SKILL.items():
        for column, stat_id in SG_STATS.items():
            if column in values:
                value = values[column]
                rows.append(("pgatour", player_id, season, stat_id, "AVG", value, str(value)))
        rows.append(
            ("pgatour", player_id, season, "02675", "MEASURED ROUNDS", values["rounds"], "")
        )
    # A published stat with no value is not a zero.
    rows.append(("pgatour", OLAFUR, 2025, "02564", "AVG", None, "--"))
    return rows


def build_database(path: Path, *, drop=(), empty=()) -> None:
    con = duckdb.connect(str(path))
    try:
        con.execute(
            """CREATE TABLE players (player_id TEXT, source TEXT, source_player_id TEXT,
            full_name TEXT, first_name TEXT, last_name TEXT, country TEXT, birth_date DATE,
            turned_pro INTEGER, amateur BOOLEAN, career_earnings DOUBLE)"""
        )
        con.execute("CREATE TABLE player_xref (player_id TEXT, source TEXT, source_player_id TEXT)")
        con.execute(
            """CREATE TABLE events (event_id TEXT, source TEXT, source_event_id TEXT, tour TEXT,
            season_label INTEGER, name TEXT, start_date DATE, end_date DATE, course TEXT,
            purse_usd DOUBLE, official BOOLEAN, event_kind TEXT, is_major BOOLEAN,
            is_signature BOOLEAN, is_playoff BOOLEAN, field_size INTEGER, field_strength DOUBLE)"""
        )
        con.execute(
            """CREATE TABLE results (event_id TEXT, player_id TEXT, position_text TEXT,
            position INTEGER, status TEXT, made_cut BOOLEAN, rounds_played INTEGER,
            total_to_par INTEGER, earnings_official DOUBLE, earnings_unofficial DOUBLE,
            fedex_points DOUBLE)"""
        )
        con.execute(
            """CREATE TABLE season_stats (source TEXT, player_id TEXT, season_label INTEGER,
            stat_id TEXT, measure TEXT, value DOUBLE, value_text TEXT, rank INTEGER,
            rounds INTEGER, events INTEGER)"""
        )
        con.execute(
            """CREATE TABLE rankings (source TEXT, ranking TEXT, as_of_date DATE,
            player_id TEXT, rank INTEGER, points DOUBLE)"""
        )
        con.execute("CREATE SCHEMA pga_archive")
        con.execute(
            """CREATE TABLE pga_archive.tournament_results (season BIGINT, tournament TEXT,
            event_id TEXT, "Player" TEXT, "Position" TEXT, "R1" TEXT, "R2" TEXT, "R3" TEXT,
            "R4" TEXT, "Total" TEXT, "To Par" TEXT, "Money" TEXT, player_id TEXT,
            money_usd DOUBLE, check_status TEXT)"""
        )
        con.executemany(
            "INSERT INTO players VALUES (?, 'pgatour', ?, ?, ?, ?, 'XYZ', ?, ?, false, NULL)",
            [
                (pid, numeric_id(pid), name, *name.split(" ", 1), born, pro)
                for pid, name, born, pro in all_players()
            ],
        )
        con.executemany(
            "INSERT INTO player_xref VALUES (?, 'pgatour', ?)",
            [(pid, numeric_id(pid)) for pid, *_ in NAMED_PLAYERS],
        )
        con.execute(
            """INSERT INTO events VALUES ('pgatour:R2026010', 'pgatour', 'R2026010', 'R', 2026,
            'Synthetic Spring Invitational', DATE '2026-03-05', DATE '2026-03-08',
            'Synthetic Links', 8000000, true, 'stroke', false, false, false, 132, NULL)"""
        )
        con.executemany(
            """INSERT INTO results VALUES
            ('pgatour:R2026010', ?, ?, ?, 'active', ?, 4, 0, ?, NULL, 0)""",
            [(pid, text, pos, text != "CUT", money) for pid, text, pos, money in RESULTS],
        )
        con.executemany(
            "INSERT INTO season_stats VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL)",
            season_stat_rows(),
        )
        con.execute(
            "INSERT INTO rankings VALUES ('owgr', 'owgr', DATE '2026-11-30', ?, 41, 1.92)", [BRYN]
        )
        con.executemany(
            """INSERT INTO pga_archive.tournament_results VALUES
            (?, 'Synthetic', ?, ?, ?, '70', '70', '70', '70', '280', 'E', ?, ?, ?, ?)""",
            [
                (season, eid, name, pos, "" if money is None else f"${money:,.2f}", pid, money, st)
                for season, eid, name, pos, pid, money, st in ARCHIVE
            ],
        )
        for table in empty:
            con.execute(f"DELETE FROM {table}")
        for table in drop:
            con.execute(f"DROP TABLE {table}")
    finally:
        con.close()


def schedule_entry(event_id, name, year, display, purse) -> dict:
    return {
        "tournamentId": event_id,
        "name": name,
        "year": str(year),
        "displayDate": display,
        "status": "COMPLETED",
        "purse": purse,
        "standings": {"heading": "FEDEXCUP", "value": "500 pts"},
        "champions": [],
        "championEarnings": "",
        "tournamentCategory": None,
        "tournamentCategoryInfo": None,
    }


def board(event_id: str, first_id: int) -> dict:
    players = []
    for i in range(20):
        position = "1" if i == 0 else "T2" if i in (1, 2) else str(i + 2)
        players.append(
            {
                "id": str(first_id + i),
                "name": f"Dev {event_id[-3:]} Player {i + 1:02d}",
                "position": position,
                "rounds": [str(66 + i % 7 + r) for r in range(4)],
            }
        )
    return {"id": event_id, "players": players, "checked_leaderboard": True}


def write_overrides(root: Path, rows) -> None:
    write_csv(
        root / "manual" / "identity_overrides.csv",
        ["name", "player_id", "effective_from", "effective_to", "evidence_url"],
        [(*row, f"{URL}/players/{numeric_id(row[1])}") for row in rows],
    )


def build_root(root: Path, *, omit=(), drop=(), empty=()) -> Path:
    """The complete synthetic input root, less the files in `omit` and the tables in `drop`."""
    root.mkdir(parents=True)
    build_database(root / "fantasygolf.duckdb", drop=drop, empty=empty)
    manual = root / "manual"
    write_csv(
        manual / "tour_departures.csv",
        ["player_id", "full_name", "known_on", "effective_on", "event", "evidence", "url"],
        [(*row, "Synthetic notice.", f"{URL}/news/{row[0]}") for row in DEPARTURES],
    )
    write_csv(
        manual / "tour_graduates.csv",
        ["season", "known_on", "player_id", "name", "class_rank", "url"],
        [(*row, f"{URL}/graduates/{row[0]}") for row in GRADUATES],
    )
    write_csv(
        manual / "historical_field_corrections.csv",
        "event_id,archive_name,archive_finish,player_id,tour_name,finish,source".split(","),
        [("R2015010", "Jon Avery", "T2", JON_OLD, "Jon Avery", "T2", f"{URL}/R2015010")],
    )
    write_csv(
        manual / "historical_payout_editions.csv",
        (
            "year,event_id,event_name,purse,purse_source,players,paid_players,official_total,"
            "winner_ids,winner_share,money_source,source_url,season_selector,"
            "stat_players_checked,notes"
        ).split(","),
        [
            (
                f"2016,R2016030,Synthetic Harbor Classic,7000000,{URL}/schedule/2016,2,1,"
                f"1260000.00,{LIOR},1260000,tournamentPastResults,{URL}/R2016030,2016,2,synthetic"
            ).split(",")
        ],
    )
    write_csv(
        manual / "historical_payout_players.csv",
        ["year", "event_id", "event_name", "player_id", "name", "pos", "money", "source_url"],
        [(*row[:6], f"{row[6]:.2f}", f"{URL}/R2016030") for row in BOARD],
    )
    write_overrides(root, OVERRIDES)
    write_workbook(manual / "entry_form.xlsx")
    for rel, entries in SCHEDULES.items():
        data = [schedule_entry(*entry) for entry in entries]
        write_json(root / rel, envelope(f"{URL}/schedule/{entries[0][2]}", data))
    dev = root / "raw" / "developmental"
    schedule = [
        {
            "year": "2025",
            "tournamentId": eid,
            "displayDate": display,
            "name": name,
            "status": "COMPLETED",
            "champions": [{"displayName": f"Dev {eid[-3:]} Player 01", "playerId": str(first)}],
        }
        for eid, (name, display, _, first) in DEVELOPMENTAL.items()
    ]
    write_json(dev / "schedule-2025.json", envelope(f"{URL}/korn-ferry-tour/2025", schedule))
    for eid, (_, _, _, first) in DEVELOPMENTAL.items():
        write_json(dev / f"{eid}.json", envelope(f"{URL}/past-results/{eid}", board(eid, first)))
    for rel in omit:
        (root / rel).unlink()
    return root


def backfill_rows(rows):
    return [dict(zip(("player_id", "name", "pos", "money"), row, strict=True)) for row in rows]


def write_backfill(root, event_id, rows, *, starters, display):
    rel = f"raw/payout-backfill/{event_id}.json"
    write_json(
        root / rel,
        envelope(
            f"{URL}/past-results/{event_id}",
            {"id": event_id, "version": 2, "status": "verified", "rows": backfill_rows(rows)},
        ),
    )
    write_json(
        root / f"raw/entry-archive/{event_id}.json",
        envelope(
            f"{URL}/field/{event_id}",
            {
                "id": event_id,
                "last_updated": 1793000000,
                "listed": [*starters, numeric_id(KAI_OLD)],
                "alternates": [numeric_id(JON_OLD)],
                "started": starters,
            },
        ),
    )
    write_json(
        root / f"raw/payout-investigation/{event_id}.json",
        envelope(
            f"{URL}/leaderboard/{event_id}",
            {
                "tournament": {
                    "seasonYear": event_id[1:5],
                    "displayDate": display,
                    "formatType": "STROKE_PLAY",
                    "tournamentStatus": "COMPLETED",
                    "roundStatus": "OFFICIAL",
                },
                "leaderboard": {
                    "tournamentId": event_id,
                    "formatType": "STROKE_PLAY",
                    "tournamentStatus": "COMPLETED",
                },
            },
        ),
    )
    return rel


def write_failed_backfill(root):
    return write_backfill(
        root,
        FAILED_BACKFILL,
        FAILED_ROWS,
        starters=["90023", "90021", "90022"],
        display="Apr 14 - 17",
    )


def write_paid_total(root, event_id, *, start, end, total, winner):
    # An independent edition record, separate from both the advertised purse and the repair.
    write_csv(
        root / BACKFILL_EDITIONS,
        "event_id,year,start_date,end_date,official_total,winner_ids,source_url,retrieved_at".split(
            ","
        ),
        [
            (
                event_id,
                event_id[1:5],
                start,
                end,
                total,
                winner,
                f"{URL}/edition-audit/{event_id}",
                "2026-11-15T18:00:00+00:00",
            )
        ],
    )


def write_workbook(
    path: Path,
    groups: dict[int, list[str]] = FORM,
    *,
    labels: dict[int, str] = FORM_LABELS,
    formulas: dict | None = None,
) -> Path:
    """A minimal entry-form .xlsx: group slots E5.. with list dropdowns over column H pools."""
    strings: list[str] = []
    cells: dict[str, tuple[str, str]] = {}

    def text(ref: str, value: str) -> None:
        if value not in strings:
            strings.append(value)
        cells[ref] = ("s", str(strings.index(value)))

    text("A1", "KFGL Entry Form (synthetic)")
    text("B2", "Yes")
    text("J1", "Yes")
    text("J2", "No")
    validations = [
        '<dataValidation type="list" allowBlank="1" sqref="B2">'
        "<formula1>$J$1:$J$2</formula1></dataValidation>",
        '<dataValidation type="whole" allowBlank="1" sqref="F5">'
        "<formula1>0</formula1><formula2>9</formula2></dataValidation>",
    ]
    pool = 30
    for slot, (group, names) in enumerate(sorted(groups.items()), start=5):
        text(f"C{slot}", "Group")
        label = labels.get(group, group)
        if isinstance(label, str):
            text(f"D{slot}", label)
        else:
            cells[f"D{slot}"] = ("n", str(label))
        start = pool
        for name in names:
            text(f"H{pool}", name)
            pool += 1
        formula = (formulas or {}).get(group, lambda a, b: f"$H${a}:$H${b}")(start, pool - 1)
        validations.append(
            '<dataValidation type="list" allowBlank="1" showErrorMessage="1" '
            f'sqref="E{slot}"><formula1>{escape(formula)}</formula1></dataValidation>'
        )
    by_row: dict[int, list[str]] = {}
    for ref in sorted(cells, key=lambda r: (int(r[1:]), r[0])):
        kind, value = cells[ref]
        kind_attr = ' t="s"' if kind == "s" else ""
        by_row.setdefault(int(ref[1:]), []).append(f'<c r="{ref}"{kind_attr}><v>{value}</v></c>')
    sheet_rows = "".join(f'<row r="{r}">{"".join(c)}</row>' for r, c in sorted(by_row.items()))
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    sheet = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><worksheet xmlns="{main}">'
        f"<sheetData>{sheet_rows}</sheetData>"
        f'<dataValidations count="{len(validations)}">{"".join(validations)}</dataValidations>'
        "</worksheet>"
    )
    shared = "".join(
        f'<si><t xml:space="preserve">{escape(s)}</t></si>' if s != s.strip() else
        f"<si><t>{escape(s)}</t></si>"
        for s in strings
    )  # fmt: skip
    parts = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/'
            'vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/'
            'vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '<Override PartName="/xl/sharedStrings.xml" ContentType="application/'
            'vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
            "</Types>"
        ),
        "_rels/.rels": (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="{pkg}">'
            f'<Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>"
        ),
        "xl/workbook.xml": (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
            '<sheet name="Entry" sheetId="1" r:id="rId1"/></sheets></workbook>'
        ),
        "xl/_rels/workbook.xml.rels": (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="{pkg}">'
            f'<Relationship Id="rId1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/>'
            f'<Relationship Id="rId2" Type="{rel}/sharedStrings" Target="sharedStrings.xml"/>'
            "</Relationships>"
        ),
        "xl/worksheets/sheet1.xml": sheet,
        "xl/sharedStrings.xml": (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><sst xmlns="{main}" '
            f'count="{len(strings)}" uniqueCount="{len(strings)}">{shared}</sst>'
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as book:
        for name, body in parts.items():
            book.writestr(zipfile.ZipInfo(name, date_time=(2026, 11, 1, 0, 0, 0)), body)
    return path


# ---------------------------------------------------------------- helpers


@pytest.fixture(autouse=True)
def _outside_the_checkout(tmp_path, monkeypatch):
    """Run from an empty directory, so no path can resolve against a checkout's data/."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return cwd


def missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def day(value) -> str:
    return pd.Timestamp(value).date().isoformat()


def table(frame, name: str) -> list[dict]:
    assert isinstance(frame, pd.DataFrame), f"{name} is not a DataFrame: {type(frame)}"
    absent = sorted(COLUMNS[name] - set(frame.columns))
    assert not absent, f"{name} lacks {absent}"
    return frame.to_dict("records")


def feature(bundle, name: str) -> list[dict]:
    return table(bundle.features[name], name)


def label(bundle, name: str) -> list[dict]:
    return table(bundle.labels[name], name)


def groups_of(bundle) -> list[dict]:
    frame = bundle.groups
    assert isinstance(frame, pd.DataFrame)
    assert GROUP_COLUMNS <= set(frame.columns), sorted(frame.columns)
    return frame.to_dict("records")


def coverage(bundle) -> list[dict]:
    frame = bundle.coverage
    assert isinstance(frame, pd.DataFrame)
    assert COVERAGE_COLUMNS <= set(frame.columns), sorted(frame.columns)
    return frame.to_dict("records")


def covered(bundle, kind: str, source: str) -> list[dict]:
    rows = [r for r in coverage(bundle) if r["kind"] == kind and r["source"] == source]
    assert rows, f"no {kind} coverage row for {source}"
    return rows


def unresolved_names(bundle) -> set[str]:
    return {
        r["source"]
        for r in coverage(bundle)
        if r["kind"] == "identity" and r["status"] == "unresolved"
    }


def payout_rows(bundle) -> set[tuple]:
    return {
        (
            int(r["year"]),
            str(r["event_id"]),
            None if missing(r["player_id"]) else r["player_id"],
            str(r["name"]),
            str(r["pos"]),
            float(r["money"]),
        )
        for r in label(bundle, "payouts")
    }


def form_ids(bundle) -> dict[str, str | None]:
    return {
        r["entry_name"]: None if missing(r["player_id"]) else r["player_id"]
        for r in groups_of(bundle)
    }


def files_under(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


def tree_state(root: Path) -> dict[str, tuple[str, int]]:
    """Every file under root: sha256 and modification time."""
    return {
        p.relative_to(root).as_posix(): (
            hashlib.sha256(p.read_bytes()).hexdigest(),
            p.stat().st_mtime_ns,
        )
        for p in files_under(root)
    }


def database_dump(path: Path) -> dict[str, list[tuple]]:
    con = duckdb.connect(str(path), read_only=True)
    try:
        names = con.execute(
            "SELECT schema_name, table_name FROM duckdb_tables() ORDER BY 1, 2"
        ).fetchall()
        return {
            f"{schema}.{name}": sorted(
                con.execute(f'SELECT * FROM "{schema}"."{name}"').fetchall(), key=repr
            )
            for schema, name in names
        }
    finally:
        con.close()


@contextlib.contextmanager
def read_only_tree(root: Path):
    """Make every file and directory under root unwritable, then restore them."""
    files, dirs = files_under(root), sorted(p for p in root.rglob("*") if p.is_dir())
    try:
        for p in files:
            p.chmod(0o444)
        for p in [*reversed(dirs), root]:
            p.chmod(0o555)
        yield
    finally:
        for p in [root, *dirs]:
            p.chmod(0o755)
        for p in files:
            p.chmod(0o644)


# ---------------------------------------------------------------- tests

CHILD = r"""
import json, socket, sys
from pathlib import Path


def _no_network(*args, **kwargs):
    raise OSError("network blocked in the isolation check")


socket.socket.connect = _no_network
socket.create_connection = _no_network
socket.getaddrinfo = _no_network

from fantasygolf.research_inputs import load_inputs

bundle = load_inputs(Path(sys.argv[1]))


def shape(frame):
    return {"rows": int(len(frame)), "columns": [str(c) for c in frame.columns]}


print(json.dumps({
    "modules": {
        name: getattr(module, "__file__", None)
        for name, module in sorted(sys.modules.items())
        if name == "fantasygolf" or name.startswith("fantasygolf.")
    },
    "features": {name: shape(frame) for name, frame in bundle.features.items()},
    "labels": {name: shape(frame) for name, frame in bundle.labels.items()},
    "groups": sorted({int(g) for g in bundle.groups["group"]}),
    "group_rows": int(len(bundle.groups)),
    "group_columns": [str(c) for c in bundle.groups.columns],
}))
"""


def test_load_portable_bundle_without_reference_imports(tmp_path):
    root = build_root(tmp_path / "data")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(elsewhere),
        "PYTHONPATH": str(SRC),
        "PYTHONNOUSERSITE": "1",
    }
    if "TMPDIR" in os.environ:
        env["TMPDIR"] = os.environ["TMPDIR"]
    done = subprocess.run(
        [sys.executable, "-P", "-c", CHILD, str(root)],
        capture_output=True,
        text=True,
        cwd=elsewhere,
        env=env,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    data = json.loads(done.stdout.strip().splitlines()[-1])

    modules = data["modules"]
    assert {"fantasygolf.research_inputs", "fantasygolf.entry_form"} <= modules.keys()
    outside = {
        name: file
        for name, file in modules.items()
        if file is None or not Path(file).resolve().is_relative_to(SRC.resolve())
    }
    assert outside == {}, "modules resolved outside this checkout's src/"
    assert REFERENCE_ONLY & modules.keys() == set()

    assert FEATURES <= data["features"].keys()
    assert LABELS <= data["labels"].keys()
    assert data["features"].keys() & data["labels"].keys() == set()
    for kind in ("features", "labels"):
        for name, shape in data[kind].items():
            if name in COLUMNS:
                assert COLUMNS[name] <= set(shape["columns"]), (name, shape["columns"])
                assert shape["rows"] > 0, f"{name} is empty in the complete bundle"
    assert GROUP_COLUMNS <= set(data["group_columns"])
    assert data["groups"] == list(range(1, 21))
    assert data["group_rows"] == FORM_ROWS


MALFORMED = {
    "two-column range": {"formulas": {4: lambda a, b: f"$H${a}:$I${b}"}},
    "named range": {"formulas": {4: lambda a, b: "GroupFourPool"}},
    "inline list": {"formulas": {4: lambda a, b: '"Dov Quillon,Dov Marsden"'}},
    "range on another sheet": {"formulas": {4: lambda a, b: f"Pools!$H${a}:$H${b}"}},
    "nineteen groups": {"groups": {g: n for g, n in FORM.items() if g != 20}},
    "group 21": {"groups": {(21 if g == 20 else g): n for g, n in FORM.items()}},
    "repeated candidate": {"groups": {**FORM, 9: [GENERIC[9][0], GENERIC[9][0]]}},
}


def test_read_twenty_dropdown_groups(tmp_path):
    frame = read_groups(write_workbook(tmp_path / "form.xlsx"))
    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == ["group", "entry_name"]
    got: dict[int, list[str]] = {}
    for group, name in zip(frame["group"], frame["entry_name"], strict=True):
        got.setdefault(int(group), []).append(name)
    assert sorted(got) == list(range(1, 21))
    assert {g: sorted(n) for g, n in got.items()} == {
        g: sorted(name.strip() for name in names) for g, names in FORM.items()
    }
    assert [int(g) for g in frame["group"]] == sorted(int(g) for g in frame["group"])

    # Other pools give other candidates: nothing about the first form is built in.
    alternate = {g: [f"Alt{g:02d} Entrant{i}" for i in range(1 + g % 3)] for g in range(1, 21)}
    frame = read_groups(write_workbook(tmp_path / "alternate.xlsx", alternate, labels={}))
    got = {}
    for group, name in zip(frame["group"], frame["entry_name"], strict=True):
        got.setdefault(int(group), []).append(name)
    assert {g: sorted(n) for g, n in got.items()} == {g: sorted(n) for g, n in alternate.items()}

    for case, spec in MALFORMED.items():
        path = write_workbook(tmp_path / f"{case.replace(' ', '-')}.xlsx", **spec)
        try:
            read_groups(path)
        except ValueError:
            continue
        pytest.fail(f"{case}: read_groups accepted a malformed entry form")


def test_read_only_import_preserves_sources(tmp_path):
    root = build_root(tmp_path / "data")
    out = tmp_path / "export"
    db_before = database_dump(root / "fantasygolf.duckdb")
    before = tree_state(root)

    # Unwritable sources: a write, or a database opened read-write, fails the load.
    with read_only_tree(root):
        bundle = load_inputs(root, output_root=out)

    assert isinstance(bundle, InputBundle)
    assert tree_state(root) == before
    assert database_dump(root / "fantasygolf.duckdb") == db_before

    hashes = {path: digest for path, (digest, _) in before.items()}
    inventory = bundle.inventory
    assert isinstance(inventory, pd.DataFrame)
    assert {"path", "sha256"} <= set(inventory.columns)
    assert dict(zip(inventory["path"], inventory["sha256"], strict=True)) == hashes
    written = pd.read_csv(out / "inventory.csv", dtype=str)
    assert dict(zip(written["path"], written["sha256"], strict=True)) == hashes

    assert len(pd.read_csv(out / "coverage.csv")) == len(bundle.coverage)
    assert len(pd.read_csv(out / "groups.csv")) == FORM_ROWS
    for kind, tables in (("features", bundle.features), ("labels", bundle.labels)):
        for name, frame in tables.items():
            assert len(pd.read_csv(out / kind / f"{name}.csv")) == len(frame), (kind, name)


def test_missing_sources_and_ambiguous_ids_are_not_zero(tmp_path):
    omitted = (
        "manual/tour_departures.csv",
        "manual/identity_overrides.csv",
        "raw/developmental/H2025002.json",
    )
    root = build_root(
        tmp_path / "data", omit=omitted, drop=("main.season_stats",), empty=("main.player_xref",)
    )
    present = {p.relative_to(root).as_posix() for p in files_under(root)}
    bundle = load_inputs(root)

    for rel in omitted:
        assert {r["status"] for r in covered(bundle, "file", rel)} == {"missing"}, rel
    dropped = covered(bundle, "table", "main.season_stats")
    assert {r["status"] for r in dropped} == {"missing"}
    assert all(missing(r["rows"]) for r in dropped), "a missing table has no row count, not 0"
    emptied = covered(bundle, "table", "main.player_xref")
    assert {r["status"] for r in emptied} == {"present"}
    assert [int(r["rows"]) for r in emptied] == [0]
    assert set(bundle.inventory["path"]) == present

    # Missing sources give no rows: nothing zero-filled or invented.
    assert feature(bundle, "status") == []
    assert feature(bundle, "skill") == []
    dev = feature(bundle, "developmental")
    assert {r["event_id"] for r in dev} == {"H2025001"}
    assert len(dev) == 20
    purses = {r["event_id"]: r["purse"] for r in feature(bundle, "schedules")}
    assert missing(purses["R2016040"]), "an unpublished purse is missing, not 0"
    assert purses["R2016010"] == pytest.approx(6_200_000.0)

    # Without the override file nothing dates either Jon Avery: both stay unresolved.
    ids = form_ids(bundle)
    assert ids["Jon Avery"] is None
    assert ids["Kai Moreno"] is None
    assert ids["Wren Halvorsen"] is None
    assert ids["Bryn Castellan"] == BRYN
    assert ids["Ólafur Brekke"] == OLAFUR
    assert {"Jon Avery", "Kai Moreno", "Wren Halvorsen"} <= unresolved_names(bundle)
    assert {"Bryn Castellan", "Ólafur Brekke", "Olafur Brekke"} & unresolved_names(bundle) == set()

    payouts = payout_rows(bundle)
    assert (2025, "R2025010", None, "Jon Avery", "1", 1_620_000.0) in payouts
    assert (2016, "R2016010", None, "Jon Avery", "2", 669_600.0) in payouts
    assert (2015, "R2015010", JON_OLD, "Jon Avery", "T2", 528_000.0) in payouts
    fields = label(bundle, "fields")
    assert {r["event_id"] for r in fields} == {"R2015010", "R2016030", "R2026010"}
    assert not any(missing(r["player_id"]) for r in fields)


@pytest.mark.parametrize("input_path", ["normalized", "fixture"])
def test_conflicting_additional_event_blocks_annual_label(tmp_path, input_path):
    from dataclasses import replace

    from fantasygolf.baseline_features import build_features, event_coverage

    root = build_root(tmp_path / "data")
    opening, disputed, exhibition = "R2027010", "R2027002", "R2027003"
    with duckdb.connect(str(root / "fantasygolf.duckdb")) as con:
        con.execute(
            "INSERT INTO pga_archive.tournament_results "
            '(season, event_id, "Player", "Position", player_id, money_usd, check_status) '
            "VALUES (2027, ?, 'Bryn Castellan', '1', ?, 1000, ?)",
            [opening, BRYN, OK],
        )

    open_entry = schedule_entry(opening, "Synthetic Open", 2027, "Jan 14 - 17", "$1,000")
    playoff = schedule_entry("R2027027", "Synthetic Playoff", 2027, "Aug 12 - 15", "$5,000")
    ordinary = schedule_entry(disputed, "Synthetic Classic", 2027, "Feb 4 - 7", "$1,000")
    unpointed = schedule_entry(exhibition, "Synthetic Exhibition", 2027, "Mar 4 - 7", "$1,000")
    ordinary["standings"] = unpointed["standings"] = None
    url = f"{URL}/schedule/2027"
    write_json(
        root / "raw/analytics-schedules/2027.json",
        envelope(url, [open_entry, ordinary, unpointed, playoff]),
    )

    def annual_label(data):
        result = build_features(data, decision_at="2027-12-01", mode="complete-coverage")
        return result.labels.set_index(["year", "player_id"]).loc[(2027, BRYN)]

    control = load_inputs(root)
    assert set(event_coverage(control, season=2027)["event_id"]) == {opening}
    label_before = annual_label(control)
    assert (label_before["points"], label_before["share_bps"]) == (1000, 10000)

    additional_name = "Synthetic Classic (Additional Event)"
    exhibition_name = "Synthetic Charity Exhibition"
    public = "raw/pgatour-public/2027/schedule.json"
    if input_path == "normalized":
        write_json(
            root / public,
            envelope(
                url,
                [dict(ordinary, name=additional_name), dict(unpointed, name=exhibition_name)],
            ),
        )
        data = load_inputs(root)
    else:
        schedules = control.features["schedules"]
        names = {disputed: additional_name, exhibition: exhibition_name}
        second = schedules.loc[schedules["event_id"].isin(names)].assign(
            name=lambda rows: rows["event_id"].map(names), source=public
        )
        data = replace(
            control,
            features={
                **control.features,
                "schedules": pd.concat([schedules, second], ignore_index=True),
            },
        )

    report = event_coverage(data, season=2027).set_index("event_id")
    assert report.index.is_unique
    outcome = annual_label(data)
    assert (set(report.index), pd.isna(outcome["points"]), pd.isna(outcome["share_bps"])) == (
        {opening, disputed},
        True,
        True,
    ), f"2027 points={outcome['points']}, share_bps={outcome['share_bps']}"
    assert report.at[opening, "eligible"]
    assert not report.at[disputed, "eligible"]
    assert report.at[disputed, "reason"]

    # A reconciled board cannot settle whether the disputed edition belongs in the scope.
    boards = {
        key: pd.concat(
            [table, table.loc[table["event_id"].eq(opening)].assign(event_id=disputed)],
            ignore_index=True,
        )
        for key, table in data.labels.items()
    }
    report_with_board = event_coverage(replace(data, labels=boards), season=2027).set_index(
        "event_id"
    )
    assert not report_with_board.at[disputed, "eligible"]


def test_bundle_tables_hold_the_synthetic_sources(tmp_path):
    root = build_root(tmp_path / "data")
    bundle = load_inputs(root)
    assert isinstance(bundle, InputBundle)

    schedules = {(int(r["year"]), r["event_id"]): r for r in feature(bundle, "schedules")}
    assert schedules.keys() == EXPECTED_SCHEDULES.keys()
    for key, (start, purse) in EXPECTED_SCHEDULES.items():
        assert day(schedules[key]["start_date"]) == start, key
        if purse is None:
            assert missing(schedules[key]["purse"]), key
        else:
            assert float(schedules[key]["purse"]) == pytest.approx(purse), key

    skill = {(r["player_id"], int(r["year"])): r for r in feature(bundle, "skill")}
    assert skill.keys() == SKILL.keys()
    for key, values in SKILL.items():
        for column in [*SG_STATS, "rounds"]:
            if column in values:
                assert float(skill[key][column]) == pytest.approx(values[column]), (key, column)
            else:
                assert missing(skill[key][column]), (key, column)

    players = {r["player_id"]: r for r in feature(bundle, "players")}
    assert players.keys() == {pid for pid, *_ in all_players()}
    for pid, name, born, pro in NAMED_PLAYERS:
        assert players[pid]["full_name"] == name
        if born is None:
            assert missing(players[pid]["birth_date"]) and missing(players[pid]["turned_pro"])
        else:
            assert day(players[pid]["birth_date"]) == born
            assert int(players[pid]["turned_pro"]) == pro

    status = {
        (r["player_id"], r["event"], day(r["known_on"]), day(r["effective_on"]))
        for r in feature(bundle, "status")
    }
    assert status == {(pid, event, known, eff) for pid, _, known, eff, event in DEPARTURES}
    graduates = {
        (int(r["season"]), r["player_id"], day(r["known_on"])) for r in feature(bundle, "graduates")
    }
    assert graduates == {(season, pid, known) for season, known, pid, *_ in GRADUATES}

    dev = feature(bundle, "developmental")
    for eid, (_, _, closing, first) in DEVELOPMENTAL.items():
        rows = {r["player_id"]: r for r in dev if r["event_id"] == eid}
        assert rows.keys() == {f"pgatour:{first + i:05d}" for i in range(20)}, eid
        assert int(rows[f"pgatour:{first:05d}"]["finish"]) == 1
        assert {day(r["known_on"]) for r in rows.values()} == {closing}
        assert {r["route"] for r in rows.values()} == {"kft"}

    assert {JON_OLD, JON_NEW} <= set(bundle.features["identity"]["player_id"].dropna())

    for path in files_under(root):
        rel = path.relative_to(root).as_posix()
        assert {r["status"] for r in covered(bundle, "file", rel)} == {"present"}, rel
    counts = {
        "main.players": len(all_players()),
        "main.player_xref": len(NAMED_PLAYERS),
        "main.events": 1,
        "main.results": len(RESULTS),
        "main.season_stats": len(season_stat_rows()),
        "pga_archive.tournament_results": len(ARCHIVE),
    }
    for name, count in counts.items():
        rows = covered(bundle, "table", name)
        assert [(r["status"], int(r["rows"])) for r in rows] == [("present", count)], name


def test_labels_hold_audited_payouts_apart_from_features(tmp_path):
    bundle = load_inputs(build_root(tmp_path / "data"))

    assert FEATURES <= bundle.features.keys()
    assert LABELS <= bundle.labels.keys()
    assert bundle.features.keys() & bundle.labels.keys() == set()
    for name, frame in bundle.features.items():
        assert "money" not in frame.columns, f"feature table {name} carries a label"

    # Audited archive rows, the reviewed board in place of an unaudited edition, and
    # main.results for the event neither covers; R2016020 failed its audit.
    assert payout_rows(bundle) == EXPECTED_PAYOUTS
    schedule_ids = {r["event_id"] for r in feature(bundle, "schedules")}
    assert {r["event_id"] for r in label(bundle, "payouts")} <= schedule_ids

    fields = label(bundle, "fields")
    assert {r["event_id"] for r in fields} == {"R2015010", "R2016030", "R2025010", "R2026010"}
    assert not any(missing(r["player_id"]) for r in fields)
    assert {(r["player_id"], str(r["pos"])) for r in fields if r["event_id"] == "R2015010"} == {
        (BRYN, "1"),
        (JON_OLD, "T2"),
        (LIOR, "CUT"),
    }


def assert_payout_board(bundle, event_id, expected, *, source):
    payouts = [r for r in label(bundle, "payouts") if r["event_id"] == event_id]
    assert Counter((r["player_id"], r["name"], r["pos"], r["money"]) for r in payouts) == Counter(
        expected
    ), event_id
    assert {r["source"] for r in payouts} == {source}
    assert {int(r["year"]) for r in payouts} == {int(event_id[1:5])}
    fields = [r for r in label(bundle, "fields") if r["event_id"] == event_id]
    assert Counter((r["player_id"], r["pos"]) for r in fields) == Counter(
        (pid, pos) for pid, _, pos, _ in expected
    ), event_id


def assert_backfill_disposition(bundle, event_id, status, reason):
    rel = f"raw/payout-backfill/{event_id}.json"
    rows = covered(bundle, "payout_backfill", rel)
    assert len(rows) == 1
    assert rows[0]["status"] == status, rows[0]
    detail = rows[0]["detail"]
    assert isinstance(detail, str) and re.search(reason, detail, re.I), detail
    return detail


@pytest.mark.parametrize("event_id", [FAILED_BACKFILL, AMBIGUOUS_BACKFILL])
def test_verified_backfill_repairs_failed_and_ambiguous_editions(tmp_path, event_id):
    root = build_root(tmp_path / "data")
    if event_id == FAILED_BACKFILL:
        expected, basis = FAILED_ROWS, r"documented|cent"
        write_failed_backfill(root)
        write_paid_total(
            root,
            event_id,
            start="2016-04-14",
            end="2016-04-17",
            total="6900000.23",
            winner=LIOR,
        )
    else:
        basis = r"purse"
        expected = [
            (BRYN, "Bryn Castellan", "1", 4_000_000.19),
            (KAI_NEW, "Kai Moreno", "T2", 1_675_000.03),
            (JON_NEW, "Jon Avery", "T2", 1_675_000.02),
        ]
        write_backfill(
            root, event_id, expected, starters=["90021", "90012", "90002"], display="Apr 10 - 13"
        )

    bundle = load_inputs(root)

    assert_payout_board(bundle, event_id, expected, source="verified backfill")
    detail = assert_backfill_disposition(bundle, event_id, "accepted", basis)
    assert f"{URL}/past-results/{event_id}" in detail
    assert DOWNLOADED in detail


def test_verified_backfill_accepts_zero_paid_winner(tmp_path):
    root = build_root(tmp_path / "data")
    event_id = "R2026010"
    rows = [
        (JON_NEW, "Jon Avery", "1", 0),
        (BRYN, "Bryn Castellan", "2", 6_000_000.14),
        (KAI_NEW, "Kai Moreno", "3", 2_480_000.25),
        (OLAFUR, "Olafur Brekke", "W/D", 0),
    ]
    write_backfill(
        root,
        event_id,
        rows,
        starters=["90002", "90021", "90012", "90022"],
        display="Mar 5 - 8",
    )
    # The paid total exceeds 103% of the advertised $8m purse.
    write_paid_total(
        root,
        event_id,
        start="2026-03-05",
        end="2026-03-08",
        total="8480000.39",
        winner=JON_NEW,
    )

    bundle = load_inputs(root)

    assert_payout_board(bundle, event_id, rows, source="verified backfill")
    assert_backfill_disposition(bundle, event_id, "accepted", r"documented|cent")


def test_backfill_precedence_and_failed_archive_guard(tmp_path):
    from fantasygolf.baseline_features import event_coverage

    root = build_root(tmp_path / "data")
    reviewed_id, sound_id = "R2016030", "R2015010"
    competing_review = [(LIOR, "Lior Okonkwo", "1", 7_000_000), (BRYN, "Bryn Castellan", "CUT", 0)]
    write_backfill(
        root,
        reviewed_id,
        competing_review,
        starters=["90023", "90021"],
        display="May 5 - 8",
    )
    write_csv(
        root / "manual/historical_field_corrections.csv",
        "event_id,archive_name,archive_finish,player_id,tour_name,finish,source".split(","),
        [(sound_id, "Jon Avery", "T2", JON_OLD, "Jon Avery", "2", f"{URL}/{sound_id}")],
    )
    sound_rows = [
        (BRYN, "Bryn Castellan", "1", 3_600_000),
        (JON_OLD, "Jon Avery", "2", 2_400_000),
        (LIOR, "Lior Okonkwo", "CUT", 0),
    ]
    write_backfill(
        root,
        sound_id,
        [
            (BRYN, "Bryn Castellan", "1", 3_900_000),
            (JON_OLD, "Jon Avery", "2", 2_100_000),
            sound_rows[2],
        ],
        starters=["90021", "90001", "90023"],
        display="Mar 5 - 8",
    )
    write_paid_total(
        root,
        sound_id,
        start="2015-03-05",
        end="2015-03-08",
        total="6000000.00",
        winner=BRYN,
    )
    invalid = write_failed_backfill(root)
    repair = json.loads((root / invalid).read_bytes())
    repair["data"]["status"] = "unverified"
    write_json(root / invalid, repair)
    with duckdb.connect(str(root / "fantasygolf.duckdb")) as con:
        con.executemany(
            'UPDATE pga_archive.tournament_results SET money_usd = ?, "Money" = ? '
            'WHERE event_id = ? AND "Player" = ?',
            [(money, f"${money:,.2f}", sound_id, name) for _, name, _, money in sound_rows],
        )
        con.execute(
            "INSERT INTO events (event_id, source_event_id, season_label) VALUES (?, ?, 2016)",
            [f"pgatour:{FAILED_BACKFILL}", FAILED_BACKFILL],
        )
        con.executemany(
            "INSERT INTO results (event_id, player_id, position_text, earnings_official) "
            "VALUES (?, ?, ?, ?)",
            [(f"pgatour:{FAILED_BACKFILL}", pid, pos, money) for pid, _, pos, money in FAILED_ROWS],
        )

    bundle = load_inputs(root)

    assert_payout_board(bundle, reviewed_id, [r[3:] for r in BOARD], source="reviewed board")
    assert_payout_board(bundle, sound_id, sound_rows, source="archive")
    for name in ("payouts", "fields"):
        assert FAILED_BACKFILL not in {r["event_id"] for r in label(bundle, name)}
    assert_backfill_disposition(bundle, reviewed_id, "superseded", r"reviewed")
    assert_backfill_disposition(bundle, sound_id, "conflict", r"archive|contradic|conflict")
    assert_backfill_disposition(
        bundle, FAILED_BACKFILL, "rejected", r"status|unverified|not verified"
    )

    flags = ["payout_complete", "field_complete", "eligible"]
    reviewed = event_coverage(bundle, season=2016, event_ids=[reviewed_id]).set_index("event_id")
    assert reviewed.loc[reviewed_id, flags].tolist() == [True, True, True]
    assert reviewed.at[reviewed_id, "reason"] == ""

    report = event_coverage(bundle, season=2015, event_ids=[sound_id]).set_index("event_id")
    conflict = report.loc[sound_id]
    # Both boards match the purse, but they disagree about individual payments.
    assert conflict["source"] == "archive"
    assert conflict["paid_total"] == conflict["purse"] == 6_000_000
    assert conflict[flags].tolist() == [False, False, False]
    assert "conflict" in conflict["reason"].lower()


@pytest.mark.parametrize(
    ("target", "changes", "reason"),
    [
        ("payout", {"version": 1}, r"version"),
        ("payout", {"status": "unverified"}, r"status|unverified|not verified"),
        ("payout", {"id": "R2016029"}, r"\bid\b|edition"),
        ("field", {"id": "R2016029"}, r"\bid\b|edition"),
        ("investigation", {"seasonYear": "2015"}, r"season|year"),
        ("investigation", {"formatType": "TEAM"}, r"team|format"),
        ("schedule", {"status": "UPCOMING"}, r"status|complet"),
        ("schedule", {"displayDate": "Apr 15 - 17"}, r"date|start|end"),
        ("schedule", {"displayDate": "Apr 14 - 18"}, r"date|start|end"),
        ("schedule", {"displayDate": "TBA"}, r"date|start|end"),
        ("schedule", {"purse": "$0"}, r"purse"),
        ("row", {"player_id": LIOR}, r"duplicat"),
        ("row", {"player_id": "90022"}, r"canonical|player.?id"),
        ("row", {"pos": "0"}, r"position|finish"),
        ("row", {"pos": "TBD"}, r"position|finish"),
        ("row", {"money": -0.01}, r"money|amount|nonnegative"),
        ("row", {"money": float("inf")}, r"money|amount|finite"),
        ("row", {"money": float("nan")}, r"money|amount|finite"),
        ("row", {"money": "EUR 0.00"}, r"money|amount|usd|currency"),
        ("row", {"money": False}, r"money|amount|numeric"),
        ("omitted_entrant", {}, r"entrant|field|starter"),
        ("row", {"player_id": KAI_OLD}, r"entrant|field|starter"),
        ("total", {"total": "6900000.24"}, r"cent|paid.total|documented|official.total"),
        ("purse_only", {"money": 5_000_000}, r"purse"),
        ("missing_field", {}, r"field|entrant|starter|corroborat"),
        ("missing_edition", {}, r"edition|evidence|format|corroborat"),
    ],
)
def test_backfill_rejects_unsupported_or_incomplete_boards(tmp_path, target, changes, reason):
    root = build_root(tmp_path / "data")
    eid = FAILED_BACKFILL
    payout = root / write_failed_backfill(root)
    field = root / f"raw/entry-archive/{eid}.json"
    investigation = root / f"raw/payout-investigation/{eid}.json"
    if target == "omitted_entrant":
        # The omitted cut player has $0, so an exact total cannot prove field completeness.
        original = json.loads(payout.read_bytes())
        original["data"]["rows"].pop()
        write_json(payout, original)
        write_paid_total(
            root, eid, start="2016-04-14", end="2016-04-17", total="6900000.23", winner=LIOR
        )
    elif target == "total":
        write_paid_total(root, eid, start="2016-04-14", end="2016-04-17", winner=LIOR, **changes)
    elif target == "missing_field":
        field.unlink()
    elif target == "missing_edition":
        investigation.unlink()
    else:
        path = {
            "field": field,
            "investigation": investigation,
            "schedule": root / "raw/analytics-schedules/2016.json",
        }.get(target, payout)
        original = json.loads(path.read_bytes())
        edited = original["data"]
        if target == "row":
            edited = edited["rows"][-1]
        elif target == "purse_only":
            edited = edited["rows"][0]
        elif target == "investigation":
            original["data"]["leaderboard"].update(
                {k: v for k, v in changes.items() if k == "formatType"}
            )
            edited = edited["tournament"]
        elif target == "schedule":
            edited = next(e for e in edited if e["tournamentId"] == eid)
        edited.update(changes)
        write_json(path, original)

    bundle = load_inputs(root)

    for name in ("payouts", "fields"):
        assert eid not in {r["event_id"] for r in label(bundle, name)}
    assert_backfill_disposition(bundle, eid, "rejected", reason)


def test_backfill_hashes_original_inputs_without_writing(tmp_path):
    root = build_root(tmp_path / "data")
    accepted = write_failed_backfill(root)
    write_paid_total(
        root,
        FAILED_BACKFILL,
        start="2016-04-14",
        end="2016-04-17",
        total="6900000.23",
        winner=LIOR,
    )
    rejected = f"raw/payout-backfill/{AMBIGUOUS_BACKFILL}.json"
    write_json(
        root / rejected,
        envelope(
            f"{URL}/past-results/{AMBIGUOUS_BACKFILL}",
            {
                "id": AMBIGUOUS_BACKFILL,
                "version": 2,
                "status": "unverified",
                "rows": [],
            },
        ),
    )
    for rel in (accepted, rejected):
        path = root / rel
        # Noncanonical bytes distinguish the input hash from a hash of its parsed JSON.
        write_text(path, "\n" + json.dumps(json.loads(path.read_bytes()), indent=3) + "\n\n")
    before = tree_state(root)
    out = tmp_path / "export"

    with read_only_tree(root):
        bundle = load_inputs(root, output_root=out)

    assert tree_state(root) == before
    for inventory in (bundle.inventory, pd.read_csv(out / "inventory.csv", dtype=str)):
        hashes = dict(zip(inventory["path"], inventory["sha256"], strict=True))
        for rel in (
            accepted,
            rejected,
            BACKFILL_EDITIONS,
            f"raw/entry-archive/{FAILED_BACKFILL}.json",
            f"raw/payout-investigation/{FAILED_BACKFILL}.json",
        ):
            assert hashes.get(rel) == before[rel][0], rel
    assert_backfill_disposition(bundle, FAILED_BACKFILL, "accepted", r"documented|cent")
    assert_backfill_disposition(
        bundle, AMBIGUOUS_BACKFILL, "rejected", r"status|unverified|not verified"
    )


def test_identity_overrides_apply_only_within_their_dated_window(tmp_path):
    bundle = load_inputs(build_root(tmp_path / "data"))

    ids = form_ids(bundle)
    assert ids["Jon Avery"] == JON_NEW, "an open-ended override names the current player"
    assert ids["Kai Moreno"] is None, "an override that ended in 2012 does not reach the form"
    assert ids["Wren Halvorsen"] is None
    assert ids["Bryn Castellan"] == BRYN
    assert ids["Ólafur Brekke"] == OLAFUR
    assert {name: ids[name] for name in GENERIC_IDS} == GENERIC_IDS

    payouts = payout_rows(bundle)
    avery = {(year, pid) for year, _, pid, name, *_ in payouts if name == "Jon Avery"}
    assert avery == {(2015, JON_OLD), (2016, None), (2025, JON_NEW), (2026, JON_NEW)}
    # The 2010-2012 override for the older Kai Moreno does not reach a 2025 archive row.
    moreno = {(eid, pid) for _, eid, pid, name, *_ in payouts if name == "Kai Moreno"}
    assert moreno == {("R2025010", KAI_NEW), ("R2025020", None), ("R2026010", KAI_NEW)}

    unresolved = unresolved_names(bundle)
    assert {"Jon Avery", "Kai Moreno", "Wren Halvorsen"} <= unresolved
    assert (set(GENERIC_IDS) | {"Bryn Castellan", "Ólafur Brekke"}) & unresolved == set()


def test_form_identity_uses_decision_window(tmp_path):
    root = build_root(tmp_path / "data")
    write_overrides(
        root,
        [
            *OVERRIDES,
            ("Jon Avery", JON_OLD, "2024-01-17", "2024-06-28"),
            ("Jon Avery", JON_OLD, "2024-05-01", "2024-06-28"),
            ("Bryn Castellan", BRYN, "2024-04-01", "2024-06-28"),
            ("Bryn Castellan", LIOR, "2024-04-02", "2024-06-28"),
        ],
    )

    for decision, avery, castellan in [
        ("2024-01-17", JON_OLD, None),  # inclusive start; no covering override for Bryn
        ("2024-04-01", JON_OLD, BRYN),
        ("2024-06-28", JON_OLD, None),  # inclusive end; two distinct ids for Bryn
        ("2024-06-29", None, None),  # expired and future windows leave a gap
        ("2024-07-01", JON_NEW, None),  # same form spelling now means the other Jon
    ]:
        bundle = load_inputs(root, decision_date=decision)
        form = {row["entry_name"]: row for row in groups_of(bundle)}
        unresolved = {
            row["source"]: row["rows"]
            for row in coverage(bundle)
            if row["kind"] == "identity"
            and row["status"] == "unresolved"
            and row["detail"].startswith("entry form")
        }
        for name, expected in [("Jon Avery", avery), ("Bryn Castellan", castellan)]:
            row = form[name]
            if expected is None:
                assert missing(row["player_id"]) and missing(row["resolution"]), (decision, name)
                assert unresolved[name] == 1, (decision, name)
            else:
                assert (row["player_id"], row["resolution"]) == (expected, "override"), (
                    decision,
                    name,
                )
                assert name not in unresolved


def test_dated_form_preserves_event_identity_and_legacy_calls(tmp_path):
    root = build_root(tmp_path / "data")
    write_overrides(root, [*OVERRIDES, ("Jon Avery", JON_OLD, "2011-01-01", "2011-03-01")])
    # With no schedule, this event's names must resolve across all of 2011.
    with duckdb.connect(str(root / "fantasygolf.duckdb")) as con:
        con.executemany(
            """INSERT INTO pga_archive.tournament_results
            (season, event_id, "Player", "Position", player_id, money_usd, check_status)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [
                (2011, "R2011010", "Kai Moreno", "1", None, 520_000.0, OK),
                (2011, "R2011010", "Jon Avery", "2", None, 300_000.0, OK),
            ],
        )

    for options, jon, kai in [
        ({}, JON_NEW, None),
        ({"decision_date": "2011-02-01"}, JON_OLD, KAI_OLD),
    ]:
        bundle = load_inputs(root, **options)
        ids = form_ids(bundle)
        assert (ids["Jon Avery"], ids["Kai Moreno"]) == (jon, kai)
        payouts = {
            (row["event_id"], row["name"]): (
                None if missing(row["player_id"]) else row["player_id"],
                None if missing(row["resolution"]) else row["resolution"],
            )
            for row in label(bundle, "payouts")
        }
        assert payouts["R2015010", "Jon Avery"] == (JON_OLD, "field_correction")
        assert payouts["R2025010", "Jon Avery"] == (JON_NEW, "override")
        assert payouts["R2025020", "Kai Moreno"] == (None, None)
        assert payouts["R2011010", "Kai Moreno"] == (KAI_OLD, "override")
        assert payouts["R2011010", "Jon Avery"] == (None, None)


@pytest.mark.parametrize("inside", [".", "export", "manual/export", "manual/../export"])
def test_output_root_inside_input_root_is_refused(tmp_path, inside):
    root = build_root(tmp_path / "data")
    before = tree_state(root)
    with pytest.raises(ValueError):
        load_inputs(root, output_root=root / inside)
    assert tree_state(root) == before


def test_without_output_root_nothing_is_written(tmp_path):
    root = build_root(tmp_path / "data")
    before = tree_state(tmp_path)
    load_inputs(root)
    assert tree_state(tmp_path) == before


def test_missing_database_is_reported_not_created(tmp_path):
    root = build_root(tmp_path / "data", omit=("fantasygolf.duckdb",))
    bundle = load_inputs(root)

    assert not (root / "fantasygolf.duckdb").exists()
    assert {r["status"] for r in covered(bundle, "file", "fantasygolf.duckdb")} == {"missing"}
    for name in TABLES:
        rows = covered(bundle, "table", name)
        assert {r["status"] for r in rows} == {"missing"}, name
        assert all(missing(r["rows"]) for r in rows), name
    assert feature(bundle, "players") == []
    assert feature(bundle, "skill") == []
    assert {r["event_id"] for r in label(bundle, "payouts")} == {"R2016030"}
    ids = form_ids(bundle)
    assert all(ids[name] is None for name in GENERIC_IDS), "no directory, no name resolves"


def test_docs_describe_the_portable_inputs():
    design = (ROOT / "docs" / "design.md").read_text(encoding="utf-8")
    for name in ("load_inputs", "InputBundle", "read_groups"):
        assert name in design, name
    source = (ROOT / "docs" / "data-source.md").read_text(encoding="utf-8")
    for name in ("identity_overrides.csv", "entry_form.xlsx"):
        assert name in source, name
