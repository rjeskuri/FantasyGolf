"""Registered research runs: `fantasygolf.research` and the `predict` / `backtest` commands.

The contract these tests pin (docs/design.md documents it):

Run spec, the JSON object in the file passed as `--manifest` (`run.json`):

- `run_id` (str): the run's name in its registry.
- `input_root` (str): an input root laid out like `data/`, read with
  `research_inputs.load_inputs` and never written to; a relative path resolves against the
  directory holding the spec file, never the working directory.
- `method` (str): a `baseline_models` method, which carries its version (`earnings-lag1`,
  `incumbent-v1`, ...).
- `cutoff` (ISO date): the decision cutoff; the forecast `season` is the first season starting
  after it (2027 for `2026-12-01`).
- `seed` (int).
- `scope`: `{"events": [{"event_id", "start_date", "purse", "weight"}, ...]}`, the comparison
  scope: the forecast season's events, purse assumptions and KFGL weights. The candidates are the
  input root's entry-form candidates that resolve to a `player_id`.
- `status` (optional): `"prospective"` asks for a prospective registration.

`research.run(manifest, output_dir, *, offline) -> dict` and
`fantasygolf predict --manifest RUN_JSON --output-dir DIR --offline` (exit 0, or nonzero on a
refusal, never a traceback) register the run in the registry `DIR` as `DIR/<run_id>/` and write
there:

- `forecasts.csv`: one row per candidate `player_id`, with `expected_points`.
- `picks.csv`: one row per entry-form group 1..20: `group`, `entry_name` (the form's spelling),
  `player_id`, `expected_points`. Each group's pick is its candidate with the highest expected
  points; equal expected points go to the lower `player_id` (string order), whatever the form's
  order. A name that resolves to no player is never picked.
- `manifest.json`: `run_id`, `method`, `cutoff`, `season`, `seed`, `scope`, `status`, `hashes`
  (`inputs`, `model`, `rules`, `code`, `environment`: sha256 hex digests; `inputs` hashes the
  input files' contents), `comparison_key` (a sha256 hex digest of what methods must share to be
  compared: the season, the scope's events, purse assumptions and weights, the groups, scoring and
  availability filters; never the method, seed or run_id) and `outputs` (file name -> sha256 of
  its bytes, at least `forecasts.csv` and `picks.csv`). `research.run` returns this object.

Registration is immutable. `research.register_run(spec, root) -> Path` registers a spec (the
`run.json` object) as `root/<run_id>/` and returns that directory; the same spec again returns it
and rewrites nothing, and a different spec under a registered `run_id` raises `ValueError` and
changes nothing. Running a registered `run_id` again replays it: with the same spec and input
bytes it exits 0 and the outputs are byte-identical; a changed input file, method or seed exits
nonzero (`research.run` raises `ValueError`) and leaves the registered run's files
byte-identical. Under a new `run_id` the changed run registers with another identity
(`hashes.inputs` or `hashes.model` differs).

`status` is `exploratory` when the forecast season was already inspected: the input root holds
payouts of that season, or a run in the same registry already registered the season as
exploratory. Otherwise it is `prospective`. Asking for `prospective` on an inspected season exits
nonzero and registers nothing, so replaying an inspected season never relabels it.

Every run here is offline: tests/conftest.py closes the network.

The fixture is synthetic. Twenty entry-form groups (20 labelled `20*`) of fictional players
`pgatour:9GGKK` (group GG, candidate KK); group 5 also lists Wren Halvorsen, whom no player
matches. One counted event per season (2025, 2026) pays every starter (a missed cut pays 0)
before a playoff that marks the cut; its purse is the money paid. `earnings-lag1` therefore
forecasts a candidate's 2026 money x scope budget / 2026 purse for 2027, so 2026 money orders
every group. Groups 4 and 9 tie at the top (group 4 lists the higher id first) and group 12's
candidates never started (0 each).
"""

# noqa: I001 until fantasygolf.research exists, ruff files it under third-party.
from __future__ import annotations  # noqa: I001

import hashlib
import json
import re
import shutil
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from fantasygolf import research
from fantasygolf.cli import main
from fantasygolf.sources.snapshots import capture, freeze_selection, load_records, select_as_of
from test_research_inputs import write_csv, write_overrides, write_workbook

URL = "https://example.test"
DOWNLOADED = "2026-11-01T00:00:00+00:00"
OK = "winner and payout match"
RUN_ID = "fixture-2027"
DRAFT_CUTOFF = "2027-01-17T12:00:00-05:00"
HASHES = {"inputs", "model", "rules", "code", "environment"}
OUTPUTS = ("forecasts.csv", "picks.csv")
SHA256 = re.compile(r"[0-9a-f]{64}")

FIRST = [
    "Ari", "Beau", "Cal", "Dov", "Eli", "Finn", "Gus", "Hal", "Ira", "Jem",
    "Kip", "Lev", "Max", "Ned", "Oz", "Pax", "Rey", "Sol", "Tam", "Vik",
]  # fmt: skip
LAST = ["Quillon", "Marsden", "Ashby", "Brennan", "Calloway"]
UNRESOLVED = "Wren Halvorsen"


def pid(group: int, k: int) -> str:
    return f"pgatour:9{group:02d}{k:02d}"


def name_of(group: int, k: int) -> str:
    return f"{FIRST[group - 1]} {LAST[k - 1]}"


# group -> candidates in dropdown order: (k, 2026 money); None never started in 2026.
FORM = {
    1: [(1, 300_000), (2, 200_000), (3, 900_000)],  # the best is listed last
    2: [(1, 800_000), (2, 100_000)],  # the best is listed first
    3: [(2, None), (1, 50_000), (3, 400_000)],
    4: [(3, 700_000), (1, 700_000), (2, 100_000)],  # tie: 01 wins, listed after 03
    5: [(1, 150_000), (2, 250_000)],  # Wren Halvorsen is listed first
    6: [(1, 120_000), (2, 610_000)],
    7: [(2, 90_000), (1, 330_000), (3, 10_000)],
    8: [(1, 0), (2, 75_000)],  # 01 missed the cut
    9: [(1, 650_000), (2, 650_000), (3, 20_000)],  # tie: 01 wins, listed first
    10: [(3, 510_000), (2, 505_000), (1, 500_000)],
    11: [(1, 40_000), (2, None)],
    12: [(2, None), (1, None)],  # nobody started: a tie at 0, 01 wins
    13: [(1, 270_000), (2, 280_000)],
    14: [(2, 1_200_000), (1, 60_000)],
    15: [(1, 33_000), (2, 330_000), (3, 3_300)],
    16: [(1, 445_000), (2, 455_000)],
    17: [(2, 99_000), (1, 98_000)],
    18: [(1, 0), (2, 0), (3, 5_000)],
    19: [(3, 720_000), (1, 140_000), (2, 160_000)],
    20: [(1, 52_000), (2, 410_000), (3, 47_000), (4, 380_000), (5, 405_000)],
}
NAME = {pid(g, k): name_of(g, k) for g, cands in FORM.items() for k, _ in cands}
MONEY = {
    2023: {pid(1, 2): 800_000},
    2024: {pid(1, 1): 500_000, pid(3, 3): 300_000},
    2026: {pid(g, k): m for g, cands in FORM.items() for k, m in cands if m is not None},
    # Only the season-2026 forecasts read 2025.
    2025: {
        pid(1, 1): 500_000,
        pid(2, 2): 300_000,
        pid(3, 3): 400_000,
        pid(4, 2): 250_000,
        pid(6, 1): 0,
        pid(9, 3): 600_000,
        pid(14, 1): 700_000,
        pid(20, 4): 150_000,
    },
    2027: {pid(12, 2): 8_000_000, pid(14, 2): 1_000_000},
}
PURSE = {season: sum(money.values()) for season, money in MONEY.items()}
DATES = {
    2023: ("Jan 19 - 22", "Aug 17 - 20"),
    2024: ("Jan 18 - 21", "Aug 15 - 18"),
    2025: ("Jan 16 - 19", "Aug 14 - 17"),
    2026: ("Jan 15 - 18", "Aug 13 - 16"),
    2027: ("Jan 14 - 17", "Aug 12 - 15"),
}

SCOPE_2027 = [  # the 2027 comparison scope: event, start, purse assumption, KFGL weight
    {"event_id": "R2027001", "start_date": "2027-01-14", "purse": 9_000_000.0, "weight": 1.0},
    {"event_id": "R2027011", "start_date": "2027-03-11", "purse": 25_000_000.0, "weight": 0.6},
    {"event_id": "R2027014", "start_date": "2027-04-08", "purse": 20_000_000.0, "weight": 0.75},
]
BUDGET_2027 = 9_000_000.0 + 25_000_000.0 * 0.6 + 20_000_000.0 * 0.75
SCOPE_2026 = [
    {"event_id": "R2026001", "start_date": "2026-01-15", "purse": 8_000_000.0, "weight": 1.0}
]
PLAYOFF_2026 = {
    "event_id": "R2026027", "start_date": "2026-08-13", "purse": 20_000_000.0, "weight": 2.0
}  # fmt: skip

DRAFT_STARTED = "R2027002"
DRAFT_PUBLISHED = "R2027001"
DRAFT_MATCHING = "R2027013"
DRAFT_CLASS_MEAN = "R2027015"
DRAFT_UNPRICED = "R2027014"  # major, with no earlier major purse in the fixture
DRAFT_EVENTS = (DRAFT_PUBLISHED, DRAFT_MATCHING, DRAFT_CLASS_MEAN)
DRAFT_HISTORICAL_MATCH = "R2026013"
DRAFT_HISTORICAL_PURSE = 3_000_000
DRAFT_PUBLISHED_PURSE = 11_700_000
DRAFT_EXCLUDED, DRAFT_UNKNOWN = pid(1, 3), pid(2, 1)
DRAFT_EARLY = "2027-01-12T17:00:00Z"
DRAFT_UTC = "2027-01-17T17:00:00Z"
DRAFT_LATE = "2027-01-29T17:00:00Z"
EVENT_FORECASTS = "event_forecasts.csv"
WEEKLY_CHOICES = "weekly_choices.csv"


# ---------------------------------------------------------------- builders


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def schedule_entry(event_id: str, name: str, season: int, display: str, purse: int, points: str):
    return {
        "tournamentId": event_id,
        "name": name,
        "year": str(season),
        "displayDate": display,
        "status": "COMPLETED",
        "purse": f"${purse:,.0f}",
        "standings": {"heading": "FEDEXCUP", "value": points},
    }


def board_rows(season: int) -> list[tuple]:
    """Archive rows of the season's counted event: positions by money, a 0 is a missed cut."""
    money = MONEY[season]
    rows = []
    for player, paid in sorted(money.items(), key=lambda item: (-item[1], item[0])):
        ahead = sum(1 for other in money.values() if other > paid)
        tied = sum(1 for other in money.values() if other == paid) > 1
        pos = "CUT" if paid == 0 else f"{'T' if tied else ''}{ahead + 1}"
        rows.append((season, f"R{season}001", NAME[player], pos, player, float(paid), OK))
    return rows


def build_inputs(root: Path, *, seasons=(2025, 2026)) -> Path:
    """The synthetic input root: players and archived payouts in the database, the cached
    schedules and the entry form."""
    root.mkdir(parents=True)
    con = duckdb.connect(str(root / "fantasygolf.duckdb"))
    try:
        con.execute(
            """CREATE TABLE players (player_id TEXT, full_name TEXT, country TEXT,
            birth_date DATE, turned_pro INTEGER)"""
        )
        con.execute("CREATE SCHEMA pga_archive")
        con.execute(
            """CREATE TABLE pga_archive.tournament_results (season BIGINT, event_id TEXT,
            "Player" TEXT, "Position" TEXT, player_id TEXT, money_usd DOUBLE,
            check_status TEXT)"""
        )
        con.execute(
            """CREATE TABLE season_stats (player_id TEXT, season_label INTEGER, stat_id TEXT,
            measure TEXT, value DOUBLE)"""
        )
        con.executemany(
            "INSERT INTO players VALUES (?, ?, 'XYZ', NULL, NULL)", sorted(NAME.items())
        )
        for season in seasons:
            con.executemany(
                "INSERT INTO pga_archive.tournament_results VALUES (?, ?, ?, ?, ?, ?, ?)",
                board_rows(season),
            )
            # A strokes-gained total (stat 02675) for the season's starters.
            con.executemany(
                "INSERT INTO season_stats VALUES (?, ?, '02675', ?, ?)",
                [
                    (player, season, measure, value)
                    for player in sorted(MONEY[season])
                    for measure, value in (
                        ("AVG", 8.0 if season == 2027 else 0.25),
                        ("MEASURED ROUNDS", 40.0),
                    )
                ],
            )
    finally:
        con.close()
    for season in seasons:
        counted, playoff = DATES[season]
        entries = [
            schedule_entry(
                f"R{season}001", "Synthetic Open", season, counted, PURSE[season], "500 pts"
            ),
            schedule_entry(
                f"R{season}027", "Synthetic Playoff", season, playoff, 20_000_000, "2000 pts"
            ),
        ]
        write_json(
            root / "raw" / "analytics-schedules" / f"{season}.json",
            {"url": f"{URL}/schedule/{season}", "downloaded": DOWNLOADED, "data": entries},
        )
    groups = {g: [name_of(g, k) for k, _ in cands] for g, cands in FORM.items()}
    groups[5] = [UNRESOLVED, *groups[5]]
    write_workbook(root / "manual" / "entry_form.xlsx", groups, labels={20: "20*"})
    return root


def spec_of(**changes) -> dict:
    spec = {
        "run_id": RUN_ID,
        "input_root": "inputs",
        "method": "earnings-lag1",
        "cutoff": "2026-12-01",
        "seed": 11,
        "scope": {"events": SCOPE_2027},
    }
    return {**spec, **changes}


def write_spec(directory: Path, file: str = "run.json", **changes) -> Path:
    path = directory / file
    write_json(path, spec_of(**changes))
    return path


def predict(spec: Path, out: Path) -> int:
    """`fantasygolf predict`'s exit code, whether main returns it or raises SystemExit."""
    argv = ["predict", "--manifest", str(spec), "--output-dir", str(out), "--offline"]
    try:
        code = main(argv)
    except SystemExit as exc:
        code = exc.code
    return 0 if code is None else code


def backtest(manifest: Path, out: Path, *options: str) -> int:
    return main(
        ["backtest", "--manifest", str(manifest), "--output-dir", str(out), "--offline", *options]
    )


def tree(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_of(out: Path, run_id: str = RUN_ID) -> dict:
    return json.loads((out / run_id / "manifest.json").read_text(encoding="utf-8"))


def expected_pick(group: int) -> str:
    """The documented rule, from the fixture: most 2026 money, then the lower player id."""
    money = MONEY[2026]
    return min((pid(group, k) for k, _ in FORM[group]), key=lambda p: (-money.get(p, 0), p))


@pytest.fixture
def work(tmp_path, monkeypatch):
    """The input root and spec directory; the working directory is an empty folder elsewhere."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    directory = tmp_path / "work"
    build_inputs(directory / "inputs")
    return directory


def draft_snapshot(root, key, value, *, retrieved=DRAFT_EARLY, published=None, verified=False):
    """Append a fictional access-store observation using the normalized collector schema."""
    url = f"{URL}/draft/{key}"
    is_notice = key.startswith("availability/")
    body = {**value, "kind": "withdrawal", "effective_from": published} if is_notice else value
    return capture(
        root,
        {
            "key": key,
            "source_url": url,
            "request": {"method": "GET", "url": url},
            "response": {"status": 200, "body": body},
            "value": value,
            "state": "absent" if value is None else "observed",
            "published_at": published,
            "publication_verified": verified,
            "retrieved_at": retrieved,
            "effective_from": published if is_notice else None,
            "effective_to": None,
            "parser_version": "access/2" if is_notice or key.endswith("/routes") else "access/1",
        },
    )


def draft_routes(excluded):
    return {
        "routes": [],
        "exclusions": [
            {
                "rule": "Fictional invitation restriction",
                "players": [excluded.removeprefix("pgatour:")],
            }
        ],
    }


def build_draft_run(directory: Path, *, include_unpriced=False, excluded=DRAFT_EXCLUDED) -> Path:
    """A January decision using only fictional inputs and real snapshot-store files."""
    inputs = build_inputs(directory / "inputs", seasons=(2024, 2025, 2026))
    history = inputs / "raw" / "analytics-schedules" / "2026.json"
    schedule = json.loads(history.read_text(encoding="utf-8"))
    schedule["data"].append(
        schedule_entry(
            DRAFT_HISTORICAL_MATCH,
            "Synthetic Bay Open",
            2026,
            "Mar 5 - 8",
            DRAFT_HISTORICAL_PURSE,
            "500 pts",
        )
    )
    write_json(history, schedule)
    paid = [(pid(3, 3), "1", 2_000_000), (pid(14, 1), "2", 1_000_000)]
    with duckdb.connect(str(inputs / "fantasygolf.duckdb")) as con:
        con.executemany(
            "INSERT INTO pga_archive.tournament_results VALUES (2026, ?, ?, ?, ?, ?, ?)",
            [(DRAFT_HISTORICAL_MATCH, NAME[p], pos, p, money, OK) for p, pos, money in paid],
        )

    archive = directory / "evidence"
    draft_snapshot(archive, f"{DRAFT_PUBLISHED}/purse", DRAFT_PUBLISHED_PURSE, retrieved=DRAFT_UTC)
    draft_snapshot(archive, f"{DRAFT_MATCHING}/purse", None)
    draft_snapshot(archive, "R2026001/purse", PURSE[2026])
    draft_snapshot(archive, f"{DRAFT_HISTORICAL_MATCH}/purse", DRAFT_HISTORICAL_PURSE)
    draft_snapshot(archive, f"{DRAFT_PUBLISHED}/routes", draft_routes(excluded))
    draft_snapshot(archive, f"{DRAFT_CLASS_MEAN}/routes", draft_routes(excluded))
    draft_snapshot(archive, f"{DRAFT_PUBLISHED}/field", {"listed": ["90303"], "alternates": []})
    selection = freeze_selection(archive, DRAFT_UTC, select_as_of(load_records(archive), DRAFT_UTC))

    # The asserted scope comes from this calendar even if the input root has a later schedule.
    calendar = [
        (DRAFT_STARTED, "2027-01-14", 1.0),
        (DRAFT_PUBLISHED, "2027-01-21", 1.0),
        (DRAFT_MATCHING, "2027-01-21", 1.0),
        (DRAFT_CLASS_MEAN, "2027-01-28", 1.0),
    ]
    if include_unpriced:
        calendar.append((DRAFT_UNPRICED, "2027-04-08", 0.75))
    return write_spec(
        directory,
        cutoff=DRAFT_CUTOFF,
        target_season=2027,
        method="weekly-choice-v1",
        draft_evidence=selection.relative_to(directory).as_posix(),
        scope={"events": [dict(event_id=e, start_date=d, weight=w) for e, d, w in calendar]},
    )


# ---------------------------------------------------------------- tests


def test_predict_uses_frozen_weekly_choices(tmp_path):
    directory = tmp_path / "draft"
    spec = build_draft_run(directory)
    out = tmp_path / "out"
    sources = {name: tree(directory / name) for name in ("inputs", "evidence")}

    assert predict(spec, out) == 0, "an explicit January draft with frozen evidence must run"

    run_dir = out / RUN_ID
    manifest = manifest_of(out)
    assert (manifest["method"], manifest["season"]) == ("weekly-choice-v1", 2027)
    assert pd.Timestamp(manifest["cutoff"]) == pd.Timestamp(DRAFT_CUTOFF)
    assert set(manifest["hashes"]) >= HASHES
    assert all(SHA256.fullmatch(manifest["hashes"][name]) for name in HASHES)
    for name in (*OUTPUTS, EVENT_FORECASTS, WEEKLY_CHOICES):
        assert manifest["outputs"][name] == sha256(run_dir / name)

    events = pd.read_csv(run_dir / EVENT_FORECASTS).set_index(["player_id", "event_id"])
    players = pd.read_csv(run_dir / "forecasts.csv").set_index("player_id")
    assert events.index.is_unique and players.index.is_unique
    assert set(players.index) == set(NAME)
    assert set(events.index) == {(player, event) for player in NAME for event in DRAFT_EVENTS}
    assert events.loc[(DRAFT_UNKNOWN, DRAFT_PUBLISHED), "expected_points"] > 0
    assert events.loc[(DRAFT_EXCLUDED, DRAFT_PUBLISHED), "expected_points"] == 0
    assert events.loc[(DRAFT_EXCLUDED, DRAFT_MATCHING), "expected_points"] > 0
    columns = (("expected_points", "expected_points"), ("p_start", "expected_starts"))
    for event_column, player_column in columns:
        totals = events[event_column].groupby("player_id").sum(min_count=1)
        pd.testing.assert_series_equal(
            totals,
            players[player_column].sort_index(),
            check_names=False,
            check_exact=False,
        )

    # Match the benchmark's conditional payout at the same events and prices.
    prices = {
        DRAFT_PUBLISHED: DRAFT_PUBLISHED_PURSE,
        DRAFT_MATCHING: DRAFT_HISTORICAL_PURSE,
        DRAFT_CLASS_MEAN: (PURSE[2026] + DRAFT_HISTORICAL_PURSE) / 2,
    }
    benchmark = write_spec(
        directory,
        "benchmark.json",
        run_id="benchmark",
        method="event-base-v1",
        cutoff=DRAFT_CUTOFF,
        target_season=2027,
        scope={
            "events": [
                {**event, "purse": prices[event["event_id"]]}
                for event in json.loads(spec.read_text(encoding="utf-8"))["scope"]["events"]
                if event["event_id"] in prices
            ]
        },
    )
    assert predict(benchmark, out) == 0
    base = pd.read_csv(out / "benchmark" / EVENT_FORECASTS).set_index(["player_id", "event_id"])
    pair = (DRAFT_UNKNOWN, DRAFT_PUBLISHED)
    assert 0 < base.loc[pair, "p_start"] < 1
    assert events.loc[pair, "expected_points"] / events.loc[pair, "p_start"] == pytest.approx(
        base.loc[pair, "expected_points"] / base.loc[pair, "p_start"],
    )

    original = tree(run_dir)
    assert research.run(spec, out, offline=True) == manifest
    other_out = tmp_path / "replay"
    replayed = research.run(spec, other_out, offline=True)
    assert replayed["hashes"] == manifest["hashes"]
    assert replayed["outputs"] == manifest["outputs"]
    assert tree(other_out / RUN_ID) == original
    assert tree(run_dir) == original
    assert {name: tree(directory / name) for name in sources} == sources

    changed = json.loads(spec.read_text(encoding="utf-8"))
    changed["seed"] += 1
    changed_spec = directory / "other-seed.json"
    write_json(changed_spec, changed)
    assert predict(changed_spec, out) != 0
    assert tree(run_dir) == original

    # A replay has to verify the recorded digest of the event CSV too.
    manifest["outputs"][EVENT_FORECASTS] = "0" * 64
    write_json(other_out / RUN_ID / "manifest.json", manifest)
    altered = tree(other_out / RUN_ID)
    assert predict(spec, other_out) != 0
    assert tree(other_out / RUN_ID) == altered


def test_draft_purse_fallback_ignores_later_publication(tmp_path):
    spec = build_draft_run(tmp_path / "draft", include_unpriced=True)
    archive = spec.parent / "evidence"
    later_publications = zip(
        (*DRAFT_EVENTS, DRAFT_UNPRICED),
        range(25_000_000, 29_000_000, 1_000_000),
        strict=True,
    )
    for event, purse in later_publications:
        # One second after the deadline, expressed in Pacific time.
        draft_snapshot(archive, f"{event}/purse", purse, retrieved="2027-01-17T09:00:01-08:00")
    out = tmp_path / "out"

    assert predict(spec, out) == 0, "unresolved purses must be surfaced in the registration"

    scope = manifest_of(out)["scope"]
    events = {row["event_id"]: row for row in scope["events"]}
    expected = {
        DRAFT_PUBLISHED: (DRAFT_PUBLISHED_PURSE, "published", {DRAFT_PUBLISHED}),
        DRAFT_MATCHING: (DRAFT_HISTORICAL_PURSE, "prior_event", {DRAFT_HISTORICAL_MATCH}),
        DRAFT_CLASS_MEAN: (
            (PURSE[2026] + DRAFT_HISTORICAL_PURSE) / 2,
            "prior_class_mean",
            {"R2026001", DRAFT_HISTORICAL_MATCH},
        ),
        DRAFT_UNPRICED: (None, "unavailable", set()),
    }
    assert set(events) == set(expected)
    for event, (purse, source, basis) in expected.items():
        row = events[event]
        assert row["purse_source"] == source, event
        assert row["purse"] == purse, event
        assert set(filter(None, row["purse_basis"].split(","))) == basis, event

    forecasts = pd.read_csv(out / RUN_ID / EVENT_FORECASTS)
    missing = forecasts.loc[forecasts["event_id"].eq(DRAFT_UNPRICED)].set_index("player_id")
    assert missing.loc[DRAFT_UNKNOWN, "p_start"] > 0
    assert missing["expected_points"].isna().all(), "an unresolved purse became a points estimate"


def test_draft_purse_fallback_uses_declared_event_class(tmp_path):
    spec = build_draft_run(tmp_path / "draft")
    schedules = spec.parent / "inputs" / "raw" / "analytics-schedules"
    history = schedules / "2026.json"
    schedule = json.loads(history.read_text(encoding="utf-8"))
    schedule["data"].extend(
        [
            schedule_entry("R2026580", "Synthetic Coast", 2026, "Feb 5 - 8", 3_200_000, "300 pts"),
            schedule_entry(
                "R2026581", "Synthetic Hills", 2026, "Feb 12 - 15", 4_800_000, "300 pts"
            ),
        ]
    )
    write_json(history, schedule)

    event = "R2027560"
    # The later schedule classifies the new event as regular and supplies no purse.
    later = schedule_entry(event, "Synthetic Valley", 2027, "Feb 4 - 7", 0, "500 pts")
    del later["purse"]
    write_json(
        schedules / "2027.json",
        {"url": f"{URL}/schedule/2027", "downloaded": DRAFT_LATE, "data": [later]},
    )
    config = json.loads(spec.read_text(encoding="utf-8"))
    config["scope"]["events"] = [
        {"event_id": event, "start_date": "2027-02-04", "weight": 1.0, "event_class": "additional"}
    ]
    write_json(spec, config)
    out = tmp_path / "out"

    assert predict(spec, out) == 0, "a frozen event can declare its decision-time class"

    (row,) = manifest_of(out)["scope"]["events"]
    assert row["event_id"] == event
    assert row["purse_source"] == "prior_class_mean"
    assert row["purse"] == 4_000_000
    assert set(row["purse_basis"].split(",")) == {"R2026580", "R2026581"}


def test_draft_exclusion_matches_override_only_candidate(tmp_path):
    # This form name has no directory entry, and the fixture has no cross-reference table.
    player = "pgatour:99999"
    spec = build_draft_run(tmp_path / "draft", excluded=player)
    write_overrides(spec.parent / "inputs", [(UNRESOLVED, player, "2027-01-01", "2027-01-31")])
    out = tmp_path / "out"

    assert predict(spec, out) == 0

    events = pd.read_csv(out / RUN_ID / EVENT_FORECASTS).set_index(["player_id", "event_id"])
    assert events.loc[(player, DRAFT_MATCHING), "p_start"] > 0
    assert events.loc[(player, DRAFT_PUBLISHED), "p_start"] == 0


def test_draft_forecast_ignores_future_starts_and_withdrawals(tmp_path):
    spec = build_draft_run(tmp_path / "early")
    later = tmp_path / "later"
    shutil.copytree(spec.parent, later)
    archive = later / "evidence"
    # A fresh selection would use this verified backdated correction. Replay uses the freeze.
    draft_snapshot(
        archive,
        f"{DRAFT_PUBLISHED}/routes",
        draft_routes(DRAFT_UNKNOWN),
        retrieved=DRAFT_LATE,
        published="2027-01-16T17:00:00Z",
        verified=True,
    )
    numeric = DRAFT_UNKNOWN.removeprefix("pgatour:")
    draft_snapshot(
        archive,
        f"{DRAFT_PUBLISHED}/field",
        {"listed": [numeric], "alternates": []},
        retrieved=DRAFT_LATE,
    )
    draft_snapshot(
        archive, f"{DRAFT_PUBLISHED}/leaderboard", {"started": [numeric]}, retrieved=DRAFT_LATE
    )
    draft_snapshot(archive, f"{DRAFT_PUBLISHED}/purse", 90_000_000, retrieved=DRAFT_LATE)
    draft_snapshot(
        archive,
        f"availability/{numeric}/withdrawal/20270116T170000000000Z",
        {"player_id": numeric, "kind": "injury"},
        retrieved=DRAFT_LATE,
        published="2027-01-16T17:00:00Z",  # An unverified publication claim.
    )
    inputs = later / "inputs"
    write_json(
        inputs / "raw" / "analytics-schedules" / "2027.json",
        {
            "url": f"{URL}/schedule/2027",
            "downloaded": DRAFT_LATE,
            "data": [
                schedule_entry(
                    DRAFT_PUBLISHED, "Synthetic Open", 2027, "Jan 21 - 24", 90_000_000, "500 pts"
                ),
                schedule_entry(
                    "R2027077", "Unselected Exhibition", 2027, "Jan 28 - 31", 10_000_000, "500 pts"
                ),
            ],
        },
    )
    with duckdb.connect(str(inputs / "fantasygolf.duckdb")) as con:
        con.executemany(
            "INSERT INTO pga_archive.tournament_results VALUES (2027, ?, ?, ?, ?, ?, ?)",
            [
                (DRAFT_PUBLISHED, NAME[p], pos, p, money, OK)
                for p, pos, money in (
                    (DRAFT_UNKNOWN, "1", 90_000_000),
                    (DRAFT_EXCLUDED, "WD", 0),
                )
            ],
        )

    out, later_out = tmp_path / "out", tmp_path / "later-out"
    assert predict(spec, out) == 0
    assert predict(later / spec.name, later_out) == 0
    before, after = manifest_of(out), manifest_of(later_out)
    assert before["comparison_key"] == after["comparison_key"]
    for name in (*OUTPUTS, EVENT_FORECASTS, WEEKLY_CHOICES):
        assert before["outputs"][name] == after["outputs"][name]
        assert (out / RUN_ID / name).read_bytes() == (later_out / RUN_ID / name).read_bytes(), name


def test_draft_evidence_identity_and_scope_are_checked(tmp_path):
    spec = build_draft_run(tmp_path / "draft")
    out = tmp_path / "out"
    configuration = json.loads(spec.read_text(encoding="utf-8"))
    selection = spec.parent / configuration["draft_evidence"]
    selected = json.loads(selection.read_text(encoding="utf-8"))

    assert predict(spec, out) == 0, "matching decision instants may use different offsets"

    original = tree(out / RUN_ID)
    registered = manifest_of(out)
    evidence = registered["draft_evidence"]
    assert evidence["selection_sha256"] == sha256(selection)
    assert set(evidence["snapshot_hashes"]) == {row["hash"] for row in selected["selected"]}
    scope = registered["scope"]
    assert {row["event_id"] for row in scope["events"]} == set(DRAFT_EVENTS)
    assert any(
        row["event_id"] == DRAFT_STARTED and row["disposition"] == "already_started"
        for row in scope["dispositions"]
    )

    # Supply the same freeze to a decision one second later on the same calendar date.
    mismatch = spec.parent / "mismatch.json"
    write_json(mismatch, {**configuration, "run_id": "mismatch", "cutoff": "2027-01-17T17:00:01Z"})
    assert predict(mismatch, out) != 0
    assert not (out / "mismatch").exists()

    # Replace the reference's contents with a different valid selection for the same instant.
    archive = selection.parent.parent
    new_hash = draft_snapshot(archive, f"{DRAFT_MATCHING}/purse", 8_300_000, retrieved=DRAFT_UTC)
    revised = select_as_of(load_records(archive), DRAFT_UTC).to_dict("records")
    write_json(selection, {**selected, "selected": revised})
    assert predict(spec, out) != 0, "a changed selection reused the registered run identity"
    assert tree(out / RUN_ID) == original

    replacement = spec.parent / "new-id.json"
    write_json(replacement, {**configuration, "run_id": "new-id"})
    assert predict(replacement, out) == 0, "the changed snapshot is valid under a new run id"
    updated = manifest_of(out, "new-id")
    assert updated["hashes"]["inputs"] != registered["hashes"]["inputs"]
    assert updated["comparison_key"] != registered["comparison_key"]
    assert updated["outputs"][EVENT_FORECASTS] != registered["outputs"][EVENT_FORECASTS]
    assert updated["draft_evidence"]["selection_sha256"] == sha256(selection)

    # Change an actual record's bytes without changing the selection or the record's file name.
    record = archive / "records" / new_hash[:2] / f"{new_hash}.json"
    payload = json.loads(record.read_text(encoding="utf-8"))
    write_json(record, {**payload, "value": 8_500_000})
    updated_files = tree(out / "new-id")
    assert predict(replacement, out) != 0, "replay trusted the claimed hash of a changed snapshot"
    assert tree(out / "new-id") == updated_files
    assert tree(out / RUN_ID) == original


def test_predict_fixture_writes_twenty_group_choices(work, tmp_path):
    spec = write_spec(work)
    out = tmp_path / "out"
    inputs_before = tree(work / "inputs")

    assert predict(spec, out) == 0

    run_dir = out / RUN_ID
    assert {"manifest.json", *OUTPUTS} <= set(tree(run_dir))
    assert tree(work / "inputs") == inputs_before, "the input root was written to"
    assert list((tmp_path / "cwd").iterdir()) == [], "the run wrote into the working directory"

    forecasts = pd.read_csv(run_dir / "forecasts.csv", dtype={"player_id": str})
    forecasts = forecasts.loc[forecasts["player_id"].notna()]
    assert forecasts["player_id"].is_unique
    assert set(forecasts["player_id"]) == set(NAME), "one forecast row per resolved candidate"
    points = forecasts.set_index("player_id")["expected_points"].astype(float)
    # earnings-lag1: the 2026 share of the 2026 purse, priced at the 2027 scope budget.
    for player in (pid(1, 3), pid(14, 2), pid(20, 5), pid(8, 1), pid(12, 1)):
        expected = MONEY[2026].get(player, 0) * BUDGET_2027 / PURSE[2026]
        assert points[player] == pytest.approx(expected, rel=1e-6, abs=1e-6), player

    picks = pd.read_csv(run_dir / "picks.csv", dtype={"player_id": str, "entry_name": str})
    assert sorted(picks["group"].astype(int)) == list(range(1, 21)), "one choice per group"
    chosen = picks.set_index(picks["group"].astype(int))
    for group in range(1, 21):
        row = chosen.loc[group]
        candidates = [pid(group, k) for k, _ in FORM[group]]
        assert row["player_id"] in candidates, f"group {group}: not one of its candidates"
        assert row["entry_name"] == NAME[row["player_id"]], f"group {group}: not the form name"
        assert float(row["expected_points"]) == pytest.approx(points[row["player_id"]])
        assert float(row["expected_points"]) == pytest.approx(points[candidates].max())
        assert row["player_id"] == expected_pick(group), f"group {group}"
    # Equal forecasts go to the lower player id, wherever the form lists it.
    assert chosen.loc[4, "player_id"] == pid(4, 1)
    assert chosen.loc[9, "player_id"] == pid(9, 1)
    assert chosen.loc[12, "player_id"] == pid(12, 1)
    assert UNRESOLVED not in set(picks["entry_name"])

    manifest = manifest_of(out)
    assert manifest["run_id"] == RUN_ID
    assert manifest["method"] == "earnings-lag1"
    assert manifest["cutoff"] == "2026-12-01"
    assert manifest["season"] == 2027
    assert manifest["seed"] == 11
    assert [e["event_id"] for e in manifest["scope"]["events"]] == [
        e["event_id"] for e in SCOPE_2027
    ]
    assert manifest["status"] in {"exploratory", "prospective"}
    assert set(manifest["hashes"]) >= HASHES
    for key in HASHES:
        assert SHA256.fullmatch(manifest["hashes"][key]), key
    for file in OUTPUTS:
        assert manifest["outputs"][file] == sha256(run_dir / file), file


def test_january_draft_forecasts_explicit_season(work, tmp_path):
    inputs = work / "inputs"
    original, draft_player = pid(1, 3), "pgatour:99999"
    name = NAME[original]
    with duckdb.connect(str(inputs / "fantasygolf.duckdb")) as con:
        con.execute("INSERT INTO players VALUES (?, ?, 'XYZ', NULL, NULL)", [draft_player, name])
        con.execute(
            "UPDATE pga_archive.tournament_results SET player_id = ? WHERE player_id = ?",
            [draft_player, original],
        )
    write_overrides(
        inputs,
        [
            (name, draft_player, "2026-10-01", "2027-01-17"),
            (name, original, "2027-02-01", ""),
        ],
    )
    spec = write_spec(work, cutoff=DRAFT_CUTOFF, target_season=2027)
    out = tmp_path / "out"

    assert predict(spec, out) == 0

    manifest = manifest_of(out)
    assert manifest["season"] == 2027
    assert pd.Timestamp(manifest["cutoff"]) == pd.Timestamp(DRAFT_CUTOFF)
    forecasts = pd.read_csv(out / RUN_ID / "forecasts.csv").set_index("player_id")
    assert forecasts.index.is_unique
    assert set(forecasts.index) == (set(NAME) - {original}) | {draft_player}
    expected = MONEY[2026][original] * BUDGET_2027 / PURSE[2026]
    assert forecasts.loc[draft_player, "expected_points"] == pytest.approx(expected)
    picks = pd.read_csv(out / RUN_ID / "picks.csv").set_index("group")
    assert (picks.loc[1, "entry_name"], picks.loc[1, "player_id"]) == (name, draft_player)


@pytest.mark.parametrize(
    "known_on",
    [
        ("2027-01-16", "2027-01-17", "2027-01-18"),
        ("2027-01-18T01:59:59+09:00", "2027-01-18T02:00:00+09:00", "2027-01-18T02:00:02+09:00"),
    ],
    ids=["date evidence", "offset evidence"],
)
def test_explicit_decision_is_frozen_and_timezone_aware(work, tmp_path, known_on):
    players = (pid(1, 1), pid(2, 1), pid(3, 3))
    write_csv(
        work / "inputs" / "manual" / "tour_departures.csv",
        ["player_id", "full_name", "known_on", "effective_on", "event", "evidence", "url"],
        [
            (player, NAME[player], known, "2026-12-31", "deceased", "Synthetic notice", URL)
            for player, known in zip(players, known_on, strict=True)
        ],
    )
    draft = write_spec(work, cutoff=DRAFT_CUTOFF, target_season=2027)
    out = tmp_path / "out"

    assert predict(draft, out) == 0

    frozen = tree(out / RUN_ID)
    forecasts = pd.read_csv(out / RUN_ID / "forecasts.csv").set_index("player_id")
    assert forecasts.loc[list(players[:2]), "expected_points"].tolist() == [0, 0]
    later_points = MONEY[2026][players[2]] * BUDGET_2027 / PURSE[2026]
    assert forecasts.loc[players[2], "expected_points"] == pytest.approx(later_points)

    # One second later, the evidence and the form are the same, but the decision differs.
    changed = {"cutoff": "2027-01-17T12:00:01-05:00", "target_season": 2027}
    assert predict(write_spec(work, "changed.json", **changed), out) != 0
    assert tree(out / RUN_ID) == frozen
    assert predict(write_spec(work, "next.json", run_id="next-decision", **changed), out) == 0
    assert (out / "next-decision" / "forecasts.csv").read_bytes() == frozen["forecasts.csv"]
    assert manifest_of(out, "next-decision")["comparison_key"] != manifest_of(out)["comparison_key"]

    naive = write_spec(
        work, "naive.json", run_id="naive", cutoff="2027-01-17T12:00:00", target_season=2027
    )
    assert predict(naive, out) != 0
    assert not (out / "naive").exists()


def test_explicit_decision_rejects_offset_free_departure_evidence(work, tmp_path):
    player = pid(1, 1)
    write_csv(
        work / "inputs" / "manual" / "tour_departures.csv",
        ["player_id", "full_name", "known_on", "effective_on", "event", "evidence", "url"],
        [(player, NAME[player], "2027-01-17T11:30:00", "2026-12-31", "deceased", "Notice", URL)],
    )
    spec = write_spec(work, cutoff=DRAFT_CUTOFF, target_season=2027)
    out = tmp_path / "out"

    assert predict(spec, out) != 0
    assert not tree(out)


def test_explicit_earnings_forecast_without_season_stats(work, tmp_path):
    with duckdb.connect(str(work / "inputs" / "fantasygolf.duckdb")) as con:
        con.execute("DROP TABLE season_stats")
    spec = write_spec(work, cutoff=DRAFT_CUTOFF, target_season=2027)
    out = tmp_path / "out"

    assert predict(spec, out) == 0

    assert manifest_of(out)["season"] == 2027
    points = pd.read_csv(out / RUN_ID / "forecasts.csv").set_index("player_id")["expected_points"]
    for player in (pid(1, 1), pid(1, 3)):
        expected = MONEY[2026][player] * BUDGET_2027 / PURSE[2026]
        assert points[player] == pytest.approx(expected)


def test_missing_payouts_preserve_a_forecast_cohort_gap(work, tmp_path):
    with duckdb.connect(str(work / "inputs" / "fantasygolf.duckdb")) as con:
        con.execute("DELETE FROM pga_archive.tournament_results")
    # A legacy January 1 run forecasts 2027, but adds form-only candidates to the 2028 cohort.
    spec = write_spec(work, cutoff="2027-01-01")
    out = tmp_path / "out"

    assert predict(spec, out) == 0

    manifest = manifest_of(out)
    assert manifest["season"] == 2027
    assert manifest["feature_mode"] == "complete-coverage"
    forecasts = pd.read_csv(out / RUN_ID / "forecasts.csv").set_index("player_id")
    skill = forecasts.loc[pid(1, 1)]  # Skill keeps him in the cohort.
    assert pd.isna(skill["expected_points"])
    assert skill["reason"] == "no lag1_share_bps"
    gap = forecasts.loc[pid(12, 1)]  # Form only, with no skill season.
    assert pd.isna(gap["expected_points"])
    assert gap["reason"] == "no season-2027 feature row: not in that season's cohort"


def test_target_season_labels_cannot_change_draft_forecasts(tmp_path):
    # 2024 gives the 2025 fold training rows. The known graduates supply its feeder cohort.
    graduates = [(2024, "2023-12-01", pid(1, 1)), (2025, "2024-12-01", pid(3, 3))]
    cases = [
        ("earlier", (2024, 2025, 2026), []),
        ("target-labels", (2024, 2025, 2026, 2027), []),
        ("target-skill-only", (2024, 2025, 2026, 2027), []),
        ("after-fold", (2024, 2025, 2026), [(2025, "2025-01-10", pid(14, 1))]),
        ("at-fold", (2024, 2025, 2026), [(2025, "2025-01-01", pid(14, 1))]),
    ]
    results = {}
    for run_id, seasons, extra_graduates in cases:
        inputs = build_inputs(tmp_path / run_id / "inputs", seasons=seasons)
        if run_id == "target-skill-only":
            with duckdb.connect(str(inputs / "fantasygolf.duckdb")) as con:
                con.execute("DELETE FROM pga_archive.tournament_results WHERE season = 2027")
        write_csv(
            inputs / "manual" / "tour_graduates.csv",
            ["season", "known_on", "player_id", "name", "class_rank", "url"],
            [
                (year, known, player, NAME[player], 2, URL)
                for year, known, player in [*graduates, *extra_graduates]
            ],
        )
        spec = write_spec(
            inputs.parent,
            run_id=run_id,
            method="incumbent-v1",
            cutoff=DRAFT_CUTOFF,
            target_season=2027,
        )
        out = inputs.parent / "out"
        assert predict(spec, out) == 0, run_id
        manifest = manifest_of(out, run_id)
        assert manifest["season"] == 2027
        assert manifest["status"] == ("exploratory" if run_id == "target-labels" else "prospective")
        results[run_id] = manifest["outputs"]

    assert results["target-labels"] == results["earlier"], "2027 payouts or SG changed the fit"
    assert results["target-skill-only"] == results["earlier"], "2027 SG changed the fit"
    assert results["after-fold"] == results["earlier"], "the 2025 fold saw a later announcement"
    assert results["at-fold"]["forecasts.csv"] != results["earlier"]["forecasts.csv"]


def test_offline_replay_reproduces_hashes(work, tmp_path):
    spec = write_spec(work)
    first_out, second_out = tmp_path / "out-1", tmp_path / "out-2"

    assert predict(spec, first_out) == 0
    first = manifest_of(first_out)
    registered = tree(first_out / RUN_ID)

    second = research.run(spec, second_out, offline=True)
    assert second == manifest_of(second_out), "run returns the written manifest"
    assert second["hashes"] == first["hashes"]
    assert second["outputs"] == first["outputs"]
    for file in OUTPUTS:
        assert (second_out / RUN_ID / file).read_bytes() == (first_out / RUN_ID / file).read_bytes()
        assert second["outputs"][file] == sha256(second_out / RUN_ID / file)

    # Replaying the registered run in its own registry reproduces it and rewrites nothing.
    assert predict(spec, first_out) == 0
    again = research.run(spec, first_out, offline=True)
    assert again["outputs"] == first["outputs"]
    assert again["hashes"] == first["hashes"]
    assert tree(first_out / RUN_ID) == registered


def test_pooled_method_registers_reproducibly(tmp_path):
    work = tmp_path / "work"
    build_inputs(work / "inputs", seasons=(2024, 2025, 2026))
    target = {"cutoff": DRAFT_CUTOFF, "target_season": 2027}
    spec = write_spec(work, method="pooled-share-v1", **target)
    incumbent_spec = write_spec(work, "incumbent.json", method="incumbent-v1", **target)
    first, replay, incumbent = (tmp_path / name for name in ("first", "replay", "incumbent"))

    assert predict(spec, first) == 0
    assert predict(spec, replay) == 0
    assert predict(incumbent_spec, incumbent) == 0

    registered = manifest_of(first)
    reference = manifest_of(incumbent)
    assert registered == manifest_of(replay)
    assert registered["method"] == "pooled-share-v1"
    assert registered["feature_mode"] == "complete-coverage"
    assert registered["season"] == 2027
    assert registered["hashes"]["model"] != reference["hashes"]["model"]
    assert registered["comparison_key"] == reference["comparison_key"]
    for file in OUTPUTS:
        original = first / RUN_ID / file
        assert original.read_bytes() == (replay / RUN_ID / file).read_bytes()
        assert registered["outputs"][file] == sha256(original)

    forecasts = pd.read_csv(first / RUN_ID / "forecasts.csv").set_index("player_id")
    assert forecasts.index.tolist() == sorted(NAME)
    known = forecasts.loc[list(MONEY[2026]), "expected_points"]
    assert known.between(0, float("inf"), inclusive="left").all()
    assert known.nunique() > 1
    assert forecasts["expected_starts"].isna().all()


def test_challengers_register_under_matched_scope(tmp_path):
    root = build_inputs(tmp_path / "inputs", seasons=(2023, 2024, 2025, 2026, 2027))
    # Give the 2025 incumbent selection fold an established player with earlier labels.
    returning = pid(1, 1)
    with duckdb.connect(str(root / "fantasygolf.duckdb")) as con:
        con.execute(
            'UPDATE pga_archive.tournament_results SET player_id = ?, "Player" = ? '
            "WHERE season = 2023",
            [returning, NAME[returning]],
        )
        con.execute("UPDATE season_stats SET player_id = ? WHERE season_label = 2023", [returning])

    methods = ("incumbent-v1", "pooled-share-v1", "boosted-share-v1", "blend-share-v1")
    event = {**SCOPE_2027[0], "purse": 12_000_000.0, "weight": 0.75}
    labels = {"timing": "preseason", "evidence": "real"}
    scope = {"events": [event]}
    specs = [
        spec_of(
            run_id=method,
            method=method,
            cutoff=DRAFT_EARLY,
            target_season=2027,
            scope=scope,
            **labels,
        )
        for method in methods
    ]
    manifest = tmp_path / "comparison.json"
    write_json(manifest, specs)
    out, report = tmp_path / "registry", tmp_path / "report"
    evaluation = research.evaluate_runs(manifest, out, report, offline=True)

    assert evaluation["season_blocks"] == [dict(labels, seasons=[2027])]
    assert {run["method"]: run["scored"] for run in evaluation["runs"]} == dict.fromkeys(
        methods, True
    )
    records = {method: manifest_of(out, method) for method in methods}
    assert len({record["comparison_key"] for record in records.values()}) == 1
    assert len({record["hashes"]["model"] for record in records.values()}) == len(methods)
    assert len({record["hashes"]["rules"] for record in records.values()}) == 1
    for method, record in records.items():
        assert (record["method"], record["cutoff"], record["seed"]) == (method, DRAFT_EARLY, 11)
        assert record["scope"] == scope
        assert {key: record[key] for key in labels} == labels
        forecasts = pd.read_csv(out / method / "forecasts.csv").set_index("player_id")
        assert forecasts.index.tolist() == sorted(NAME)
        assert pd.notna(forecasts.loc[returning, "expected_points"])

    common = pd.read_csv(report / "common_set.csv").set_index("player_id")
    assert bool(common.loc[returning, "included"])
    new_winner = pid(12, 2)  # First appears on a paid board after the decision.
    assert not bool(common.loc[new_winner, "included"])
    assert "blend-share-v1" in common.loc[new_winner, "reason"]
    assert common[list(labels)].drop_duplicates().to_dict("records") == [labels]

    decisions = pd.read_csv(report / "decisions.csv")
    # Group 14's best candidate earned $1m at the one event, scored at its declared weight.
    group_14 = decisions.loc[decisions["group"].eq(14)]
    assert set(group_14["method"]) == set(methods)
    assert group_14["best"].eq(750_000).all()
    assert group_14["regret"].eq(750_000 - group_14["points"]).all()

    cohorts = pd.read_csv(report / "cohort_scores.csv")
    limited = cohorts.loc[cohorts["cohort"].eq("limited history") & cohorts["metric"].eq("mae")]
    assert set(limited["method"]) == set(methods)
    assert limited["status"].eq("scored").all()
    assert limited["n"].nunique() == 1 and limited["n"].gt(0).all()

    replay_out, replay_report = tmp_path / "replay", tmp_path / "replay-report"
    assert research.evaluate_runs(manifest, replay_out, replay_report, offline=True) == evaluation
    assert tree(replay_out) == tree(out)
    assert tree(replay_report) == tree(report)

    for run_id, change in (
        ("different-weight", {"scope": {"events": [{**event, "weight": 1.0}]}}),
        ("different-cutoff", {"cutoff": "2027-01-13T17:00:00Z"}),
    ):
        altered = {**specs[-1], **change, "run_id": run_id, "input_root": str(root)}
        research.register_run(altered, out)
        assert manifest_of(out, run_id)["comparison_key"] != records[methods[-1]]["comparison_key"]


def test_evaluate_runs_omits_cohort_scores_when_a_method_has_no_projections(tmp_path):
    # 2025 has payouts for lag1 to read, but no preseason cohort to train the pooled fit.
    build_inputs(tmp_path / "inputs", seasons=(2025, 2026))
    season = {"cutoff": "2025-12-01", "scope": {"events": SCOPE_2026}}
    spec = tmp_path / "runs.json"
    write_json(
        spec,
        [
            spec_of(run_id="lag1", method="earnings-lag1", **season),
            spec_of(run_id="pooled", method="pooled-share-v1", **season),
        ],
    )
    out, report = tmp_path / "out", tmp_path / "report"

    summary = research.evaluate_runs(spec, out, report, offline=True)

    assert {run["method"]: (run["season"], run["scored"]) for run in summary["runs"]} == {
        "earnings-lag1": (2026, True),
        "pooled-share-v1": (2026, True),
    }
    pooled = pd.read_csv(out / "pooled" / "forecasts.csv")
    assert pooled["expected_points"].isna().all()
    lag1 = pd.read_csv(out / "lag1" / "forecasts.csv").set_index("player_id")
    # This player's only preseason rank is in 2025, so he is in the limited-history cohort.
    player = pid(1, 1)
    expected = MONEY[2025][player] * SCOPE_2026[0]["purse"] / PURSE[2025]
    assert lag1.loc[player, "expected_points"] == pytest.approx(expected)
    scores = pd.read_csv(report / "cohort_scores.csv")
    scored = scores.loc[scores["status"].eq("scored"), ["method", "cohort", "metric", "n"]]
    assert scored.empty, scored.to_string(index=False)


def test_registered_research_requires_complete_earnings_and_reference_reproduces(work, tmp_path):
    path = work / "inputs" / "raw" / "analytics-schedules" / "2026.json"
    schedule = json.loads(path.read_text(encoding="utf-8"))
    schedule["data"].append(
        schedule_entry(
            "R2026002", "Synthetic Invitational", 2026, "Feb 5 - 8", 8_000_000, "500 pts"
        )
    )
    write_json(path, schedule)
    spec = write_spec(work)

    # The fictional frozen report used the lone reconciled board as the entire 2026 budget.
    player = pid(1, 3)
    name = name_of(1, 3)
    share = 1e4 * MONEY[2026][player] / PURSE[2026]
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "kfgl_form_player_forecasts.csv").write_text(
        "year,group,entry_name,player_id,lag1_share_bps_forecast_purse_bps\n"
        f"2027,1,{name},{player},{share}\n",
        encoding="utf-8",
    )
    (reference / "kfgl_form_picks.csv").write_text(
        f"year,group,method,pick\n2027,1,lag1_share_bps,{name}\n", encoding="utf-8"
    )
    frozen, ledger = tmp_path / "frozen", tmp_path / "ledger"
    summary = research.reproduce(spec, frozen, reference, ledger, offline=True)
    assert summary["forecast_rows"] == summary["pick_rows"] == 1
    assert summary["discrepancies"] == 0

    out = tmp_path / "research"
    assert predict(spec, out) == 0
    forecasts = pd.read_csv(out / RUN_ID / "forecasts.csv").set_index("player_id")
    for candidate in (player, pid(12, 1)):
        assert pd.isna(forecasts.at[candidate, "expected_points"]), candidate
        assert isinstance(forecasts.at[candidate, "reason"], str)
    assert manifest_of(out)["hashes"]["model"] != manifest_of(frozen)["hashes"]["model"]


def test_repaired_reference_ledger_is_reproducible(work, tmp_path, capsys):
    spec = write_spec(work)
    reference = tmp_path / "reference"
    reference.mkdir()
    best, second = pid(1, 3), pid(1, 1)
    best_share = 1e4 * 900_000 / PURSE[2026]
    second_share = 1e4 * 300_000 / PURSE[2026]
    (reference / "kfgl_form_player_forecasts.csv").write_text(
        "year,group,entry_name,player_id,lag1_share_bps_forecast_purse_bps\n"
        f"2027,1,{NAME[best]},{best},{best_share}\n"
        f"2027,1,{NAME[second]},{second},{second_share + 30}\n",
        encoding="utf-8",
    )
    (reference / "kfgl_form_picks.csv").write_text(
        f"year,group,method,pick\n2027,1,lag1_share_bps,{NAME[best]}\n", encoding="utf-8"
    )
    frozen = tree(reference)
    out = tmp_path / "out"
    first, second_ledger = tmp_path / "first", tmp_path / "second"
    for ledger in (first, second_ledger):
        code = backtest(spec, out, "--reference", str(reference), "--ledger", str(ledger))
        assert code == 0, capsys.readouterr().err
    assert tree(first) == tree(second_ledger)
    assert tree(reference) == frozen

    summary = json.loads((first / "summary.json").read_text(encoding="utf-8"))
    assert (summary["forecast_rows"], summary["pick_rows"], summary["discrepancies"]) == (2, 1, 1)
    ledger = pd.read_csv(first / "ledger.csv")
    differences = ledger[ledger["status"].ne("match")]
    assert differences["kind"].tolist() == ["forecast"]
    assert differences["player_id"].tolist() == [second]
    assert differences["status"].tolist() == ["discrepancy"]
    assert float(differences.iloc[0]["difference"]) == pytest.approx(-30.0)
    assert ledger.loc[ledger["kind"].eq("pick"), "reproduced"].tolist() == [NAME[best]]


def evaluation_spec(run_id: str, events: list[dict], **changes) -> dict:
    return spec_of(run_id=run_id, cutoff="2025-12-01", scope={"events": events}, **changes)


def evaluate_manifest(work, tmp_path, capsys, specs) -> tuple[Path, dict]:
    manifest, report = work / "backtest.json", tmp_path / "report"
    write_json(manifest, specs)
    code = backtest(manifest, tmp_path / "out", "--report", str(report))
    assert code == 0, capsys.readouterr().err
    return report, json.loads((report / "evaluation.json").read_text(encoding="utf-8"))


def evaluation_coverage(report: Path) -> pd.DataFrame:
    path = report / "coverage.csv"
    assert path.is_file(), "the evaluation must report the disposition of each scoped event"
    return pd.read_csv(path)


def assert_unscored(report: Path, summary: dict, *, run_id: str, reason: str) -> None:
    assert [(run["run_id"], run["scored"]) for run in summary["runs"]] == [(run_id, False)]
    assert summary["season_blocks"] == []
    coverage = evaluation_coverage(report)
    assert coverage["run_id"].tolist() == [run_id]
    assert coverage["reason"].str.contains(reason, case=False, na=False).all()
    for name in (
        "scores",
        "probabilities",
        "reliability",
        "decisions",
        "common_set",
        "summary",
        "pairs",
    ):
        table = report / f"{name}.csv"
        if table.exists():
            assert pd.read_csv(table).empty, name


def test_backtest_scores_only_complete_scopes(tmp_path, capsys):
    work = tmp_path / "work"
    build_inputs(work / "inputs", seasons=(2023, 2024, 2025, 2026))
    methods = ("earnings-lag1", "earnings-rolling")
    complete = [evaluation_spec(m, SCOPE_2026, method=m) for m in methods]
    incomplete = [
        evaluation_spec(f"{m}-partial", [*SCOPE_2026, PLAYOFF_2026], method=m, timing="diagnostic")
        for m in methods
    ]
    report, summary = evaluate_manifest(work, tmp_path, capsys, [*incomplete, *complete])

    runs = {run["run_id"]: run for run in summary["runs"]}
    assert set(runs) == {*methods, *(spec["run_id"] for spec in incomplete)}
    for method in methods:
        assert runs[method]["scored"] is True
        partial = runs[f"{method}-partial"]
        assert partial["scored"] is False
        assert (partial["events"], partial["events_with_outcomes"]) == (2, ["R2026001"])
    assert summary["season_blocks"] == [
        {"timing": "preseason", "evidence": "proxy", "seasons": [2026]}
    ]
    decisions = pd.read_csv(report / "decisions.csv")
    assert set(decisions["timing"]) == {"preseason"}
    first_group = decisions[decisions["group"].eq(1)]
    assert set(first_group["method"]) == set(methods)
    assert first_group["player_id"].tolist() == [pid(1, 1)] * 2
    assert first_group["points"].tolist() == [300_000.0] * 2
    for name in ("scores", "common_set", "probabilities", "reliability", "summary", "pairs"):
        frame = pd.read_csv(report / f"{name}.csv")
        assert set(frame["timing"]) <= {"preseason"}, name
    pairs = pd.read_csv(report / "pairs.csv")
    assert set(zip(pairs["method"], pairs["versus"], strict=True)) == {methods, methods[::-1]}
    assert pairs["seasons"].tolist() == [1, 1]

    coverage = evaluation_coverage(report).set_index(["run_id", "event_id"])
    for spec in incomplete:
        run_id = spec["run_id"]
        assert set(coverage.loc[run_id].index) == {"R2026001", "R2026027"}
        assert "missing" in coverage.loc[(run_id, "R2026027"), "reason"].lower()


def test_all_incomplete_runs_report_why_they_cannot_score(work, tmp_path, capsys):
    spec = evaluation_spec("missing-playoff", [PLAYOFF_2026])
    report, summary = evaluate_manifest(work, tmp_path, capsys, spec)
    assert summary["runs"][0]["events_with_outcomes"] == []
    assert evaluation_coverage(report)["event_id"].tolist() == ["R2026027"]
    assert_unscored(report, summary, run_id="missing-playoff", reason="missing")


@pytest.mark.parametrize(
    ("position", "money", "identified", "reason"),
    [
        pytest.param("24", None, True, "payout", id="null-money"),
        pytest.param("24", 120_000, False, "identity", id="unresolved-paid-player"),
        pytest.param("DNS", 120_000, True, "payout", id="positive-dns-is-inconsistent"),
        pytest.param("DNS", 0, True, None, id="documented-dns"),
        pytest.param("MISSED CUT", 120_000, True, None, id="paid-cut-earns-no-kfgl-points"),
        pytest.param("MC", 0, True, None, id="documented-unpaid-cut"),
        pytest.param("MC", 0, False, None, id="unresolved-unpaid-identity"),
    ],
)
def test_backtest_rejects_partial_paid_boards(
    work, tmp_path, capsys, position, money, identified, reason
):
    # The 2025 board makes this the group 6 pick. Removing $120k is within the archive purse
    # tolerance, so the null-money row must fail on its own, even though the rest is populated.
    player = pid(6, 1)
    with duckdb.connect(str(work / "inputs" / "fantasygolf.duckdb")) as con:
        con.execute(
            'UPDATE pga_archive.tournament_results SET "Position" = ?, money_usd = ?, '
            'player_id = ?, "Player" = ? WHERE event_id = ? AND player_id = ?',
            [position, money, player if identified else None,
             NAME[player] if identified else UNRESOLVED, "R2026001", player],
        )  # fmt: skip
    spec = evaluation_spec("board-audit", SCOPE_2026)
    report, summary = evaluate_manifest(work, tmp_path, capsys, spec)
    if reason:
        assert_unscored(report, summary, run_id="board-audit", reason=reason)
    else:
        assert summary["runs"][0]["scored"] is True
        decisions = pd.read_csv(report / "decisions.csv").set_index("group")
        assert decisions.loc[6, "player_id"] == player
        assert decisions.loc[6, "points"] == 0.0
        assert decisions.loc[1, "points"] == 300_000.0


@pytest.mark.parametrize("weight", [1.0, 0.5], ids=["identical", "different-weight"])
def test_duplicate_explicit_scope_keys_are_refused(work, tmp_path, capsys, weight):
    event = SCOPE_2026[0]
    out = tmp_path / "out"
    spec = write_spec(
        work, **evaluation_spec("duplicate-scope", [event, {**event, "weight": weight}])
    )
    code = backtest(spec, out, "--report", str(tmp_path / "report"))
    assert code != 0, "duplicate event key was accepted"
    error = capsys.readouterr().err.lower()
    assert "duplicate" in error and event["event_id"].lower() in error
    assert not (out / "duplicate-scope").exists()


def edit_purse(work: Path) -> None:
    """Change one input file: the 2026 schedule's purse of the counted event."""
    path = work / "inputs" / "raw" / "analytics-schedules" / "2026.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["data"][0]["purse"] = f"${PURSE[2026] + 250_000:,.0f}"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


CHANGES = {
    # name -> (what changes in the work directory, spec changes, the identity part that moves)
    "input file": (edit_purse, {}, "inputs"),
    "model version": (lambda work: None, {"method": "earnings-rolling"}, "model"),
    "seed": (lambda work: None, {"seed": 12}, None),
}


@pytest.mark.parametrize("change", list(CHANGES))
def test_registered_run_rejects_changed_inputs(work, tmp_path, change):
    edit, spec_changes, moved = CHANGES[change]
    out = tmp_path / "out"
    assert predict(write_spec(work), out) == 0
    base = manifest_of(out)
    registered = tree(out / RUN_ID)

    edit(work)
    changed = write_spec(work, "changed.json", **spec_changes)
    assert predict(changed, out) != 0, f"a changed {change} reused run id {RUN_ID}"
    assert tree(out / RUN_ID) == registered, "the registered run changed"
    with pytest.raises(ValueError):
        research.run(changed, out, offline=True)
    assert tree(out / RUN_ID) == registered, "the registered run changed"

    # Under a new run id the change registers, with another identity.
    renamed = write_spec(work, "renamed.json", run_id="fixture-2027-b", **spec_changes)
    assert predict(renamed, out) == 0
    other = manifest_of(out, "fixture-2027-b")
    assert tree(out / RUN_ID) == registered
    if moved == "inputs":
        assert other["hashes"]["inputs"] != base["hashes"]["inputs"]
        assert other["hashes"]["model"] == base["hashes"]["model"]
        assert other["outputs"]["forecasts.csv"] != base["outputs"]["forecasts.csv"]
    elif moved == "model":
        assert other["method"] == "earnings-rolling"
        assert other["hashes"]["model"] != base["hashes"]["model"]
        assert other["hashes"]["inputs"] == base["hashes"]["inputs"]
    else:
        assert (other["seed"], base["seed"]) == (12, 11)
        assert other["hashes"]["inputs"] == base["hashes"]["inputs"]


def test_register_run_is_immutable(work, tmp_path):
    root = tmp_path / "registry"
    spec = spec_of(input_root=str(work / "inputs"))

    path = research.register_run(spec, root)
    assert Path(path) == root / RUN_ID
    assert Path(path).is_dir()
    registered = tree(root / RUN_ID)
    assert registered, "registration wrote nothing"

    assert Path(research.register_run(json.loads(json.dumps(spec)), root)) == root / RUN_ID
    assert tree(root / RUN_ID) == registered

    with pytest.raises(ValueError):
        research.register_run({**spec, "method": "earnings-rolling"}, root)
    with pytest.raises(ValueError):
        research.register_run({**spec, "cutoff": "2025-12-01"}, root)
    assert tree(root / RUN_ID) == registered

    other = research.register_run({**spec, "run_id": "other", "seed": 12}, root)
    assert Path(other) == root / "other"
    assert tree(root / RUN_ID) == registered


def test_registered_runs_share_a_comparison_key(work, tmp_path):
    root = tmp_path / "registry"
    base = spec_of(input_root=str(work / "inputs"))
    other_purse = [dict(event) for event in SCOPE_2027]
    other_purse[1]["purse"] = 30_000_000.0
    changes = {
        "lag1": {},
        "rolling": {"method": "earnings-rolling", "seed": 12},
        "other-purse": {"scope": {"events": other_purse}},
        "fewer-events": {"scope": {"events": SCOPE_2027[:2]}},
    }
    keys = {}
    for run_id, change in changes.items():
        research.register_run({**base, "run_id": run_id, **change}, root)
        keys[run_id] = manifest_of(root, run_id).get("comparison_key")

    assert isinstance(keys["lag1"], str) and SHA256.fullmatch(keys["lag1"]), keys["lag1"]
    # Two methods on one scope and form are one comparison set.
    assert keys["rolling"] == keys["lag1"]
    # Another purse assumption or event list is another.
    assert keys["other-purse"] != keys["lag1"]
    assert keys["fewer-events"] != keys["lag1"]
    assert keys["other-purse"] != keys["fewer-events"]


def test_manifest_separates_trial_from_prospective_validation(work, tmp_path):
    out = tmp_path / "out"
    build_inputs(work / "inputs-2025", seasons=(2025,))  # 2026's outcomes left out
    season_2026 = {"cutoff": "2025-12-01", "scope": {"events": SCOPE_2026}}

    # The inputs hold 2026's payouts: a 2026 forecast is a trial on an inspected season.
    trial = write_spec(work, "trial.json", run_id="trial-2026", **season_2026)
    assert predict(trial, out) == 0
    assert manifest_of(out, "trial-2026")["season"] == 2026
    assert manifest_of(out, "trial-2026")["status"] == "exploratory"
    registered = tree(out / "trial-2026")

    refused = {
        "the same run": ("trial-2026", "inputs"),
        "a new run id": ("trial-2026-b", "inputs"),
        "inputs without 2026 outcomes": ("trial-2026-c", "inputs-2025"),
    }
    for case, (run_id, inputs) in refused.items():
        relabel = write_spec(
            work,
            f"{run_id}.json",
            run_id=run_id,
            input_root=inputs,
            status="prospective",
            **season_2026,
        )
        assert predict(relabel, out) != 0, f"{case}: an inspected season relabelled prospective"
        assert tree(out / "trial-2026") == registered, case
        if run_id != "trial-2026":
            assert not (out / run_id).exists(), f"{case}: the refused run was registered"

    # Replayed from inputs without its outcomes, the season stays exploratory in this registry.
    replay = write_spec(
        work, "replay.json", run_id="replay-2026", input_root="inputs-2025", **season_2026
    )
    assert predict(replay, out) == 0
    assert manifest_of(out, "replay-2026")["status"] == "exploratory"

    # Control: the 2027 season has no outcomes in the inputs and was never inspected.
    future = write_spec(work, "future.json", run_id="season-2027", status="prospective")
    assert predict(future, out) == 0
    assert manifest_of(out, "season-2027")["status"] == "prospective"
    unasked = write_spec(work, "unasked.json", run_id="season-2027-b")
    assert predict(unasked, out) == 0
    assert manifest_of(out, "season-2027-b")["status"] == "prospective"


@pytest.mark.parametrize("command", ["predict", "backtest"])
def test_research_commands_are_registered(command, capsys):
    with pytest.raises(SystemExit) as info:
        main([command, "--help"])
    assert info.value.code == 0
    usage = capsys.readouterr().out
    for option in ("--manifest", "--output-dir", "--offline"):
        assert option in usage, f"{command} --help lacks {option}"
