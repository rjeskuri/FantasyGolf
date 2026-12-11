"""League intake: `fantasygolf.league_intake` (ticket #38).

The contract these tests pin (docs/design.md, League intake, and docs/data-source.md describe it):

`intake_league(input_manifest, *, output_root) -> LeagueBundle` reads the league records an input
manifest lists and never writes beside them. The manifest is JSON:

- `seasons`: the seasons the coverage spans.
- `private_root`: the local-only directory for the entrant linkage mapping, relative to the
  manifest's directory. Its documented home is under `data/private/`, which git ignores.
- `records`: one object per file: `season`, `artifact`, `path` (relative to the manifest's
  directory, the input root), `source_date` (ISO date of the evidence), an optional `version`
  and, for a CSV record, `columns`: an explicit mapping from a closed set of analysis fields to
  the file's headers. A column no mapping names never reaches an output; an unknown artifact or
  mapping field (`email`, say) raises ValueError before anything is written.

Artifact kinds, a closed vocabulary: `entry_form` (.xlsx, read by `entry_form.read_groups`),
`roster` and `playoff_roster` (CSV, one row per entrant and slot: `entrant`, `slot`, `player`;
a slot reads as the form prints it, `20*` included), `action` (CSV: `entrant`, `slot`, `outgoing`,
`incoming`, `effective_on`), `rules` (CSV: `rule`, `value`), `prizes` (CSV: `phase`, `place`,
`amount`) and `standings`.

`LeagueBundle`:

- `tables`: artifact -> DataFrame for every kind but `standings`. Rows carry `season`, the mapped
  fields (`entry_form`: `version`, `group`, `entry_name`; rosters: `entrant_id`, `slot`,
  `player`; `action`: `entrant_id`, `slot`, `outgoing`, `incoming`, `effective_on`, the date as
  the source gives it) and their provenance: `source` (the record's path), `source_sha256`,
  `locator` (where in the file) and `source_date` (the record's).
- `coverage`: one row per season and artifact kind. `availability` is `imported`, `partial` (some
  rows became exceptions), `unresolved` (competing records), `unsupported` (a shape the intake
  cannot read) or `unavailable` (no record); `rows` counts imported rows, missing (not 0) when
  unavailable.
- `exceptions`: `season`, `artifact`, `source`, `reason`: competing forms, one per undated
  action, unsupported shapes, a roster pick outside its group on the season's form.
- `analyses`: `season`, `analysis`, `supported` (bool), `reason`, at least `points_only` and
  `sensitivity` (always supported), `roster_policy` (needs the season's form, roster and actions
  all imported) and `prize_estimate`.
- `inventory`: `path` and `sha256` of every record file read, unreadable ones included.

Entrant ids are `E<digits>`, kept in `<private_root>/entrants.csv` (`entrant_id`, `name`): an
existing row is honoured, a new person gets a new id, names match ignoring case and spacing. It is
the only output holding names; contact, payment and other unmapped fields go nowhere. The output
root (never inside the input root, and never holding the private root) gets `manifest.json`
(`seasons`, `analyses`, `coverage`), `coverage.csv`, `exceptions.csv`, `inventory.csv` and
`tables/<artifact>.csv`.

Searches for real records are dated in the tracked `data/manual/league_search_ledger.csv`.

The fixture (`tests/fixtures/league/`) is synthetic text; its entry forms are written as .xlsx at
test time. Everyone in it is a fake "Sentinel" with `example.invalid` mail, `555-01xx` phones,
`$37`/`$45` payments, a "Squad" team and a `tiebreak-4xx` value nobody maps, so any of those
strings in an output is a leak.
"""

# noqa: I001 until fantasygolf.league_intake exists, ruff files it under third-party.
from __future__ import annotations  # noqa: I001

import contextlib
import csv
import hashlib
import json
import logging
import re
import shutil
import subprocess
import warnings
import zipfile
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
import pytest

from fantasygolf.league_intake import LeagueBundle, intake_league

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "league"
LEDGER = ROOT / "data" / "manual" / "league_search_ledger.csv"

SEASONS = [2024, 2025]
GROUPS = range(1, 21)
ARTIFACTS = {"entry_form", "roster", "action", "playoff_roster", "rules", "prizes", "standings"}
TABLES = {
    "entry_form": {"season", "version", "group", "entry_name"},
    "roster": {"season", "entrant_id", "slot", "player"},
    "playoff_roster": {"season", "entrant_id", "slot", "player"},
    "action": {"season", "entrant_id", "slot", "outgoing", "incoming", "effective_on"},
    "rules": {"season", "rule", "value"},
    "prizes": {"season", "phase", "place", "amount"},
}
PROVENANCE = {"source", "source_sha256", "locator", "source_date"}
AVAILABILITY = ("imported", "partial", "unresolved", "unsupported", "unavailable")
ANALYSES = {"points_only", "sensitivity", "roster_policy", "prize_estimate"}
DISPOSITIONS = {"imported", "inventoried", "unsupported", "not_found", "withheld"}
LEDGER_COLUMNS = {"season", "artifact", "location", "method", "searched_on", "disposition"}
# The seasons a historical evaluation can use (#1 backtests 2019-2025) and the latest one.
LEDGER_SEASONS = range(2019, 2027)
ENTRANT_ID = re.compile(r"E\d+")

# Names may reach only the private mapping; the rest may reach no output at all.
NAME_TOKENS = ("sentinel",)
NEVER_TOKENS = ("squad", "example.invalid", "555-01", "$37", "$45", "tiebreak-4")
UNMAPPED_HEADERS = {
    "teamname", "email", "phone", "paid", "tiebreak", "owneremail", "fee", "notes", "payee",
}  # fmt: skip

# ---------------------------------------------------------------- synthetic league

FIRST_NAMES = [
    "Ari", "Beau", "Cal", "Dov", "Eli", "Finn", "Gus", "Hal", "Ira", "Jem",
    "Kip", "Lev", "Max", "Ned", "Oz", "Pax", "Rey", "Sol", "Tam", "Vik",
]  # fmt: skip


def form(*surnames: str, extra: tuple[str, ...] = ()) -> dict[int, list[str]]:
    """Candidates by group: one golfer per surname, plus `extra` in group 20."""
    return {
        group: [f"{FIRST_NAMES[group - 1]} {surname}" for surname in surnames]
        + (list(extra) if group == 20 else [])
        for group in GROUPS
    }


FORM_2024 = form("Quillon", "Marsden", extra=("Wes Thorne",))
FORM_2025 = form("Quillon", "Ostrander", extra=("Wes Thorne",))
FORM_2025_V2 = form("Quillon", "Ostrander", extra=("Wes Thorne", "Abe Lindqvist"))
FORMS = {"forms/entry_form_2024.xlsx": FORM_2024, "forms/entry_form_2025.xlsx": FORM_2025}

# The fixture's people and their picks (tests/fixtures/league/rosters, actions).
ZED, YARA, XAN = "Zed Sentinel", "Yara Sentinel", "Xan Sentinel"
REGULAR_2024 = {
    ZED: {group: FORM_2024[group][0] for group in GROUPS},
    YARA: {group: FORM_2024[group][-1 if group == 20 else 1] for group in GROUPS},
}
# owner -> (slot, outgoing, incoming, effective on)
SWAPS_2024 = {
    ZED: (3, "Cal Quillon", "Cal Marsden", "2024-03-14"),
    YARA: (7, "Gus Marsden", "Gus Quillon", "2024-05-02"),
}
PLAYOFF_2024 = {
    who: {**picks, SWAPS_2024[who][0]: SWAPS_2024[who][2]} for who, picks in REGULAR_2024.items()
}
# The 2025 roster spells Zed "ZED SENTINEL".
REGULAR_2025 = {
    ZED: {group: FORM_2025[group][0] for group in GROUPS},
    XAN: {group: FORM_2025[group][1] for group in GROUPS},
}
# owner, group, outgoing, incoming, effective: a blank date and one no date can be read from.
UNDATED_SWAPS = [
    (ZED, "12", "Lev Quillon", "Lev Marsden", ""),
    (YARA, "9", "Ira Marsden", "Ira Quillon", "mid-June"),
]


def write_form(path: Path, groups: dict[int, list[str]]) -> Path:
    """An entry-form .xlsx shaped like the league's: the entrant's name and e-mail beside
    `Name:`/`Email:` in A5:B6, a commissioner contact line, group slots E22.. labelled in D (group
    20 as `20*`) with list dropdowns over each group's pool in column AA."""
    strings: list[str] = []
    cells: dict[str, tuple[str, str]] = {}

    def text(ref: str, value: str) -> None:
        if value not in strings:
            strings.append(value)
        cells[ref] = ("s", str(strings.index(value)))

    text("A1", "KFGL Fantasy Golf League Entry Form (synthetic)")
    text("A5", "Name:")
    text("B5", ZED)
    text("A6", "Email:")
    text("B6", "zed@example.invalid")
    text("A18", "Return the completed form to commish@example.invalid")
    text("D21", "Group")
    text("E21", "Selection")
    validations = []
    row = 50
    for slot, group in enumerate(sorted(groups), start=22):
        if group == 20:
            text(f"D{slot}", "20*")
        else:
            cells[f"D{slot}"] = ("n", str(group))
        text(f"AA{row}", f"Group {group}")
        names = groups[group]
        for offset, name in enumerate(names, start=1):
            text(f"AA{row + offset}", name)
        validations.append(
            f'<dataValidation type="list" allowBlank="1" sqref="E{slot}">'
            f"<formula1>$AA${row + 1}:$AA${row + len(names)}</formula1></dataValidation>"
        )
        row += len(names) + 1

    def order(ref: str) -> tuple[int, int, str]:
        column, number = re.fullmatch(r"([A-Z]+)(\d+)", ref).groups()
        return int(number), len(column), column

    by_row: dict[int, list[str]] = {}
    for ref in sorted(cells, key=order):
        kind, value = cells[ref]
        kind_attr = ' t="s"' if kind == "s" else ""
        by_row.setdefault(order(ref)[0], []).append(f'<c r="{ref}"{kind_attr}><v>{value}</v></c>')
    sheet_rows = "".join(f'<row r="{r}">{"".join(c)}</row>' for r, c in sorted(by_row.items()))
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    shared = "".join(f"<si><t>{escape(s)}</t></si>" for s in strings)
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
            '<sheet name="Entry Form" sheetId="1" r:id="rId1"/></sheets></workbook>'
        ),
        "xl/_rels/workbook.xml.rels": (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="{pkg}">'
            f'<Relationship Id="rId1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/>'
            f'<Relationship Id="rId2" Type="{rel}/sharedStrings" Target="sharedStrings.xml"/>'
            "</Relationships>"
        ),
        "xl/worksheets/sheet1.xml": (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><worksheet xmlns="{main}">'
            f"<sheetData>{sheet_rows}</sheetData>"
            f'<dataValidations count="{len(validations)}">{"".join(validations)}'
            "</dataValidations></worksheet>"
        ),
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


# ---------------------------------------------------------------- archives


def build_archive(tmp_path: Path) -> Path:
    """The fixture copied to `tmp_path/archive` with its entry forms written; the manifest."""
    archive = tmp_path / "archive"
    shutil.copytree(FIXTURE, archive)
    for rel, groups in FORMS.items():
        write_form(archive / rel, groups)
    return archive / "manifest.json"


def fixture_records() -> list[dict]:
    return json.loads((FIXTURE / "manifest.json").read_text(encoding="utf-8"))["records"]


def edit_manifest(manifest: Path, change) -> None:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    change(data)
    manifest.write_text(json.dumps(data, indent=2), encoding="utf-8")


def add_record(manifest: Path, record: dict) -> None:
    edit_manifest(manifest, lambda data: data["records"].append(record))


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return list(reader.fieldnames or []), list(reader)


def write_csv_rows(path: Path, header: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def add_competing_form(manifest: Path) -> None:
    """A second 2025 entry form: a later-dated version with a different group-20 pool."""
    write_form(manifest.parent / "forms" / "entry_form_2025_v2.xlsx", FORM_2025_V2)
    add_record(
        manifest,
        {
            "season": 2025,
            "artifact": "entry_form",
            "path": "forms/entry_form_2025_v2.xlsx",
            "version": "2025-v2",
            "source_date": "2025-01-03",
        },
    )


def add_undated_swaps(manifest: Path) -> None:
    path = manifest.parent / "actions" / "swaps_2024.csv"
    header, rows = read_csv_rows(path)
    for owner, group, outgoing, incoming, effective in UNDATED_SWAPS:
        rows.append(
            {
                "Owner": owner,
                "Owner Email": "zed@example.invalid",
                "Group": group,
                "Out": outgoing,
                "In": incoming,
                "Effective": effective,
                "Fee": "$45 paid",
                "Notes": f"{owner} called from 555-0101",
            }
        )
    write_csv_rows(path, header, rows)


def pick_off_the_form(manifest: Path) -> None:
    """Yara's group-5 pick becomes a golfer the 2024 form lists only in group 1."""
    path = manifest.parent / "rosters" / "regular_2024.csv"
    header, rows = read_csv_rows(path)
    for row in rows:
        if row["Team Owner"] == YARA and row["Group"] == "5":
            row["Selection"] = "Ari Marsden"
    write_csv_rows(path, header, rows)


def add_unreadable_playoff_roster(manifest: Path) -> None:
    """A 2025 playoff roster that lacks its mapped selection column."""
    write_csv_rows(
        manifest.parent / "rosters" / "playoff_2025.csv",
        ["Team Owner", "Email", "Phone", "Paid", "Group"],
        [
            {
                "Team Owner": ZED,
                "Email": "zed@example.invalid",
                "Phone": "555-0100",
                "Paid": "$37 paid",
                "Group": "1",
            }
        ],
    )
    add_record(
        manifest,
        {
            "season": 2025,
            "artifact": "playoff_roster",
            "path": "rosters/playoff_2025.csv",
            "source_date": "2025-08-11",
            "columns": {"entrant": "Team Owner", "slot": "Group", "player": "Selection"},
        },
    )


# ---------------------------------------------------------------- helpers


@pytest.fixture(autouse=True)
def _outside_the_checkout(tmp_path, monkeypatch):
    """Run from an empty directory, so no relative path can land in a checkout's data/."""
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


def day(value) -> str | None:
    if missing(value):
        return None
    try:
        return pd.Timestamp(value).date().isoformat()
    except (TypeError, ValueError):
        return str(value)


def plain(value) -> str:
    """A cell as text: 2, 2.0 and "2" all read "2"."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def norm(text) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def leaks(text: str, tokens) -> list[str]:
    lowered = text.lower()
    return [token for token in tokens if token in lowered]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(bundle, kind: str, season: int | None = None) -> list[dict]:
    records = bundle.tables[kind].to_dict("records")
    return [r for r in records if season is None or int(r["season"]) == season]


def coverage_rows(bundle) -> dict[tuple[int, str], dict]:
    frame = bundle.coverage
    assert {"season", "artifact", "availability", "rows"} <= set(frame.columns)
    found = {}
    for row in frame.to_dict("records"):
        key = (int(row["season"]), row["artifact"])
        assert key not in found, f"two coverage rows for {key}"
        assert row["availability"] in AVAILABILITY, row
        found[key] = row
    return found


def availability(bundle) -> dict[tuple[int, str], str]:
    return {key: row["availability"] for key, row in coverage_rows(bundle).items()}


def flagged(bundle) -> set[tuple[int, str]]:
    frame = bundle.exceptions
    assert {"season", "artifact", "source", "reason"} <= set(frame.columns)
    return {
        (int(r["season"]), r["artifact"])
        for r in frame.to_dict("records")
        if not missing(r["season"])
    }


def exceptions_for(bundle, season: int, artifact: str) -> list[dict]:
    flagged(bundle)
    return [
        r
        for r in bundle.exceptions.to_dict("records")
        if not missing(r["season"]) and int(r["season"]) == season and r["artifact"] == artifact
    ]


def supported(bundle) -> dict[tuple[int, str], bool]:
    frame = bundle.analyses
    assert {"season", "analysis", "supported", "reason"} <= set(frame.columns)
    lens = {}
    for row in frame.to_dict("records"):
        assert row["supported"] in (True, False), row
        key = (int(row["season"]), row["analysis"])
        assert key not in lens, f"two analysis rows for {key}"
        lens[key] = bool(row["supported"])
        if not lens[key]:
            assert isinstance(row["reason"], str) and row["reason"].strip(), row
    assert {(season, name) for season in SEASONS for name in ANALYSES} <= set(lens)
    return lens


def rosters(bundle, kind: str, season: int) -> dict[str, dict[int, str]]:
    """entrant_id -> slot -> player."""
    found: dict[str, dict[int, str]] = {}
    for row in rows(bundle, kind, season):
        slots = found.setdefault(row["entrant_id"], {})
        assert int(row["slot"]) not in slots, row
        slots[int(row["slot"])] = row["player"]
    return found


def entrant(bundle, kind: str, season: int, slot: int, player: str) -> str:
    """The one entrant whose `kind` roster holds `player` in `slot`."""
    ids = {
        row["entrant_id"]
        for row in rows(bundle, kind, season)
        if int(row["slot"]) == slot and row["player"] == player
    }
    assert len(ids) == 1, (kind, season, slot, player, ids)
    return ids.pop()


def files_under(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


def tree_state(root: Path) -> dict[str, tuple[str, int]]:
    """Every file under root: sha256 and modification time."""
    return {
        p.relative_to(root).as_posix(): (sha256(p), p.stat().st_mtime_ns) for p in files_under(root)
    }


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


def is_ignored(path: str) -> bool:
    proc = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", path],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode in (0, 1), proc.stderr
    return proc.returncode == 0


# ---------------------------------------------------------------- tests


def test_import_form_and_anonymous_roster_with_dates(tmp_path):
    manifest = build_archive(tmp_path)
    archive, out = manifest.parent, tmp_path / "out"
    before = tree_state(archive)

    # Unwritable sources: a write beside them fails the intake.
    with read_only_tree(archive):
        bundle = intake_league(manifest, output_root=out)

    assert isinstance(bundle, LeagueBundle)
    assert tree_state(archive) == before

    # Each season's own form: groups 1..20 with every candidate, under the record's version.
    for season, groups, version in ((2024, FORM_2024, "2024-final"), (2025, FORM_2025, "2025-v1")):
        found = rows(bundle, "entry_form", season)
        assert sorted((int(r["group"]), r["entry_name"]) for r in found) == sorted(
            (group, name) for group, names in groups.items() for name in names
        ), season
        assert {r["version"] for r in found} == {version}, season

    # Rosters and actions name entrants only by id; one person keeps one id across seasons,
    # phases and spellings ("ZED SENTINEL" in 2025).
    ids = {
        ZED: entrant(bundle, "roster", 2024, 1, "Ari Quillon"),
        YARA: entrant(bundle, "roster", 2024, 1, "Ari Marsden"),
        XAN: entrant(bundle, "roster", 2025, 1, "Ari Ostrander"),
    }
    assert len(set(ids.values())) == 3, ids
    assert all(ENTRANT_ID.fullmatch(entrant_id) for entrant_id in ids.values()), ids
    assert rosters(bundle, "roster", 2024) == {ids[w]: p for w, p in REGULAR_2024.items()}
    assert rosters(bundle, "playoff_roster", 2024) == {ids[w]: p for w, p in PLAYOFF_2024.items()}
    assert rosters(bundle, "roster", 2025) == {ids[w]: p for w, p in REGULAR_2025.items()}
    actions = {
        (r["entrant_id"], int(r["slot"]), r["outgoing"], r["incoming"], day(r["effective_on"]))
        for r in rows(bundle, "action", 2024)
    }
    assert actions == {(ids[who], *swap) for who, swap in SWAPS_2024.items()}

    assert {r["rule"]: plain(r["value"]) for r in rows(bundle, "rules", 2024)} == {
        "regular_swaps": "2",
        "playoff_swaps": "3",
        "playoff_wildcards": "1",
        "wildcard_barred_slot": "19",
    }
    prizes = sorted(
        (r["phase"], plain(r["place"]), float(r["amount"])) for r in rows(bundle, "prizes", 2024)
    )
    assert prizes == [("regular", "1", 500.0), ("regular", "2", 250.0), ("weekly", "leader", 75.0)]

    # Every row keeps its own record's provenance: path, file hash, place in the file, date.
    dated = {record["path"]: record["source_date"] for record in fixture_records()}
    for kind, columns in TABLES.items():
        frame = bundle.tables[kind]
        assert columns | PROVENANCE <= set(frame.columns), kind
        assert not frame.duplicated(["source", "locator"]).any(), kind
        for row in frame.to_dict("records"):
            assert row["source"] in dated, (kind, row["source"])
            assert row["source_sha256"] == sha256(archive / row["source"]), (kind, row["source"])
            assert day(row["source_date"]) == dated[row["source"]], (kind, row["source"])
            assert not missing(row["locator"]), (kind, row["source"])
    assert {kind: set(bundle.tables[kind]["source"]) for kind in TABLES} == {
        "entry_form": {"forms/entry_form_2024.xlsx", "forms/entry_form_2025.xlsx"},
        "roster": {"rosters/regular_2024.csv", "rosters/regular_2025.csv"},
        "playoff_roster": {"rosters/playoff_2024.csv"},
        "action": {"actions/swaps_2024.csv"},
        "rules": {"rules/rules_2024.csv"},
        "prizes": {"rules/prizes_2024.csv"},
    }

    # Availability per season and artifact kind, each classified on its own.
    imported = {(2024, kind) for kind in TABLES} | {(2025, "entry_form"), (2025, "roster")}
    assert availability(bundle) == {
        (season, kind): "imported" if (season, kind) in imported else "unavailable"
        for season in SEASONS
        for kind in ARTIFACTS
    }
    for (season, kind), row in coverage_rows(bundle).items():
        if (season, kind) in imported:
            assert int(row["rows"]) == len(rows(bundle, kind, season)), (season, kind)
        else:
            assert missing(row["rows"]), (season, kind)
    assert flagged(bundle) & imported == set()

    lens = supported(bundle)
    assert lens[(2024, "roster_policy")] is True
    assert lens[(2025, "roster_policy")] is False, "2025 has no swap record"
    assert all(
        lens[(season, name)] for season in SEASONS for name in ("points_only", "sensitivity")
    )

    # The written bundle.
    for kind in TABLES:
        written = pd.read_csv(out / "tables" / f"{kind}.csv", dtype=str)
        assert len(written) == len(bundle.tables[kind]), kind
    written = pd.read_csv(out / "tables" / "action.csv", dtype=str)
    assert sorted(written["effective_on"]) == ["2024-03-14", "2024-05-02"], "no time or zone added"
    assert len(pd.read_csv(out / "coverage.csv")) == len(SEASONS) * len(ARTIFACTS)
    assert (out / "exceptions.csv").is_file()
    hashes = {record["path"]: sha256(archive / record["path"]) for record in fixture_records()}
    for inventory in (bundle.inventory, pd.read_csv(out / "inventory.csv", dtype=str)):
        listed = dict(zip(inventory["path"], inventory["sha256"], strict=True))
        assert hashes.items() <= listed.items()
    saved = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert saved["seasons"] == SEASONS
    assert {(int(a["season"]), a["analysis"]): a["supported"] for a in saved["analyses"]} == lens
    assert {
        (int(c["season"]), c["artifact"]): c["availability"] for c in saved["coverage"]
    } == availability(bundle)


def test_private_fields_never_leave_local_mapping(tmp_path, caplog, capsys, _outside_the_checkout):
    manifest = build_archive(tmp_path)
    add_competing_form(manifest)
    add_undated_swaps(manifest)
    pick_off_the_form(manifest)
    add_unreadable_playoff_roster(manifest)
    before = tree_state(tmp_path)

    caplog.set_level(logging.DEBUG)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = intake_league(manifest, output_root=tmp_path / "out")
    streams = capsys.readouterr()

    # Every diagnostic path below has fired, so the checks that follow cover it.
    assert {
        (2025, "entry_form"),
        (2024, "action"),
        (2024, "roster"),
        (2025, "playoff_roster"),
    } <= flagged(bundle)

    # No name, contact, payment or unmapped value in the bundle or any diagnostic.
    texts = {
        "logs": caplog.text,
        "stdout": streams.out,
        "stderr": streams.err,
        "warnings": "\n".join(str(w.message) for w in caught),
        "coverage": bundle.coverage.to_csv(index=False),
        "exceptions": bundle.exceptions.to_csv(index=False),
        "analyses": bundle.analyses.to_csv(index=False),
        "inventory": bundle.inventory.to_csv(index=False),
        **{f"tables[{k}]": frame.to_csv(index=False) for k, frame in bundle.tables.items()},
    }
    for where, text in texts.items():
        assert leaks(text, NAME_TOKENS + NEVER_TOKENS) == [], where
    for kind, frame in bundle.tables.items():
        assert {norm(c) for c in frame.columns} & UNMAPPED_HEADERS == set(), kind

    # Files land only in the output root and the private root; names only in the latter.
    after = tree_state(tmp_path)
    written = sorted(rel for rel in after if before.get(rel) != after[rel])
    assert written
    assert all(rel.startswith(("out/", "private/")) for rel in written), written
    assert list(_outside_the_checkout.iterdir()) == []
    linkage = []
    for rel in written:
        text = (tmp_path / rel).read_bytes().decode("utf-8", "replace")
        if rel.startswith("private/"):
            assert leaks(text, NEVER_TOKENS) == [], rel
            if leaks(text, NAME_TOKENS):
                linkage.append(rel)
            continue
        assert leaks(text, NAME_TOKENS + NEVER_TOKENS) == [], rel
        if rel.endswith(".csv") and text:
            header = next(csv.reader([text.splitlines()[0]]))
            assert {norm(c) for c in header} & UNMAPPED_HEADERS == set(), rel
    assert linkage, "the entrant mapping, names included, stays in the private root"


def test_duplicate_forms_and_undated_swaps_are_unresolved(tmp_path):
    manifest = build_archive(tmp_path)
    add_competing_form(manifest)
    add_undated_swaps(manifest)
    bundle = intake_league(manifest, output_root=tmp_path / "out")
    status = availability(bundle)

    # Two different 2025 forms: neither is chosen, not even the later-dated version.
    assert status[(2025, "entry_form")] == "unresolved"
    assert rows(bundle, "entry_form", 2025) == []
    named = " ".join(
        f"{r['source']} {r['reason']}" for r in exceptions_for(bundle, 2025, "entry_form")
    )
    assert "forms/entry_form_2025.xlsx" in named and "forms/entry_form_2025_v2.xlsx" in named
    assert status[(2024, "entry_form")] == "imported"
    assert len(rows(bundle, "entry_form", 2024)) == sum(map(len, FORM_2024.values()))

    # A swap without a readable date is an exception: never dated by its record or a guess.
    found = {
        (int(r["slot"]), r["outgoing"], r["incoming"], day(r["effective_on"]))
        for r in rows(bundle, "action", 2024)
    }
    assert found == set(SWAPS_2024.values())
    undated = exceptions_for(bundle, 2024, "action")
    assert len(undated) == len(UNDATED_SWAPS)
    assert {r["source"] for r in undated} == {"actions/swaps_2024.csv"}
    assert status[(2024, "action")] == "partial"
    assert int(coverage_rows(bundle)[(2024, "action")]["rows"]) == len(SWAPS_2024)

    # An incomplete swap history cannot drive a roster-policy replay; points-only still runs.
    lens = supported(bundle)
    assert lens[(2024, "roster_policy")] is False
    assert lens[(2024, "points_only")] is True


def test_missing_history_produces_runnable_coverage_disposition(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    manifest = archive / "manifest.json"
    manifest.write_text(
        json.dumps({"seasons": SEASONS, "private_root": "../private", "records": []}),
        encoding="utf-8",
    )
    out = tmp_path / "out"

    bundle = intake_league(manifest, output_root=out)

    assert availability(bundle) == {
        (season, kind): "unavailable" for season in SEASONS for kind in ARTIFACTS
    }
    assert all(missing(row["rows"]) for row in coverage_rows(bundle).values())
    for kind, columns in TABLES.items():
        assert bundle.tables[kind].empty, kind
        assert columns | PROVENANCE <= set(bundle.tables[kind].columns), kind
        written = pd.read_csv(out / "tables" / f"{kind}.csv")
        assert written.empty and columns <= set(written.columns), kind

    lens = supported(bundle)
    for season in SEASONS:
        assert lens[(season, "points_only")] is True
        assert lens[(season, "sensitivity")] is True
        assert lens[(season, "roster_policy")] is False
        assert lens[(season, "prize_estimate")] is False

    saved = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert saved["seasons"] == SEASONS
    assert {(int(a["season"]), a["analysis"]): a["supported"] for a in saved["analyses"]} == lens
    assert {(int(c["season"]), c["artifact"]): c["availability"] for c in saved["coverage"]} == {
        (season, kind): "unavailable" for season in SEASONS for kind in ARTIFACTS
    }
    assert len(pd.read_csv(out / "coverage.csv")) == len(SEASONS) * len(ARTIFACTS)


def test_entrant_ids_come_from_the_local_mapping(tmp_path):
    manifest = build_archive(tmp_path)
    mapping = tmp_path / "private" / "entrants.csv"
    mapping.parent.mkdir()
    mapping.write_text("entrant_id,name\nE042,Zed Sentinel\n", encoding="utf-8")

    first = intake_league(manifest, output_root=tmp_path / "first")

    # The mapping's id wins wherever Zed appears, spelled "ZED SENTINEL" in 2025 included.
    assert entrant(first, "roster", 2024, 1, "Ari Quillon") == "E042"
    assert entrant(first, "roster", 2025, 20, "Vik Quillon") == "E042"
    assert entrant(first, "playoff_roster", 2024, 1, "Ari Quillon") == "E042"
    swappers = {r["entrant_id"] for r in rows(first, "action", 2024) if int(r["slot"]) == 3}
    assert swappers == {"E042"}
    yara = entrant(first, "roster", 2024, 1, "Ari Marsden")
    xan = entrant(first, "roster", 2025, 1, "Ari Ostrander")
    assert len({"E042", yara, xan}) == 3
    assert ENTRANT_ID.fullmatch(yara) and ENTRANT_ID.fullmatch(xan), (yara, xan)

    header, linked = read_csv_rows(mapping)
    assert {"entrant_id", "name"} <= set(header)
    by_name: dict[str, set[str]] = {}
    for row in linked:
        by_name.setdefault(norm(row["name"]), set()).add(row["entrant_id"])
    assert by_name == {norm(ZED): {"E042"}, norm(YARA): {yara}, norm(XAN): {xan}}
    saved = mapping.read_bytes()

    # A rerun with the same mapping changes neither the ids nor the mapping nor the tables.
    intake_league(manifest, output_root=tmp_path / "second")
    assert mapping.read_bytes() == saved
    for rel in [f"tables/{kind}.csv" for kind in TABLES] + ["coverage.csv", "exceptions.csv"]:
        assert (tmp_path / "second" / rel).read_bytes() == (tmp_path / "first" / rel).read_bytes()


def _form_with_nineteen_groups(archive: Path) -> tuple[int, str, str]:
    write_form(archive / "forms" / "entry_form_2025.xlsx", {g: FORM_2025[g] for g in range(1, 20)})
    return 2025, "entry_form", "forms/entry_form_2025.xlsx"


def _form_that_is_not_a_workbook(archive: Path) -> tuple[int, str, str]:
    (archive / "forms" / "entry_form_2025.xlsx").write_text(
        "Team Owner,Email\nZed Sentinel,zed@example.invalid\n", encoding="utf-8"
    )
    return 2025, "entry_form", "forms/entry_form_2025.xlsx"


def _roster_without_its_mapped_column(archive: Path) -> tuple[int, str, str]:
    path = archive / "rosters" / "regular_2025.csv"
    header, rows_ = read_csv_rows(path)
    kept = [column for column in header if column != "Selection"]
    write_csv_rows(path, kept, [{c: row[c] for c in kept} for row in rows_])
    return 2025, "roster", "rosters/regular_2025.csv"


UNSUPPORTED = {
    case.__name__.lstrip("_"): case
    for case in (
        _form_with_nineteen_groups,
        _form_that_is_not_a_workbook,
        _roster_without_its_mapped_column,
    )
}


@pytest.mark.parametrize("case", sorted(UNSUPPORTED))
def test_unsupported_shapes_become_dispositions(tmp_path, case):
    manifest = build_archive(tmp_path)
    season, kind, source = UNSUPPORTED[case](manifest.parent)

    bundle = intake_league(manifest, output_root=tmp_path / "out")

    status = availability(bundle)
    assert status[(season, kind)] == "unsupported"
    assert rows(bundle, kind, season) == []
    assert [r["source"] for r in exceptions_for(bundle, season, kind)] == [source]
    # The readable record of the same kind still imports, and the unreadable one is inventoried.
    assert status[(2024, kind)] == "imported"
    assert rows(bundle, kind, 2024)
    inventory = dict(zip(bundle.inventory["path"], bundle.inventory["sha256"], strict=True))
    assert inventory.get(source) == sha256(manifest.parent / source)


def test_selection_outside_its_group_is_a_reconciliation_exception(tmp_path):
    manifest = build_archive(tmp_path)
    pick_off_the_form(manifest)

    bundle = intake_league(manifest, output_root=tmp_path / "out")

    # "Ari Marsden" is on the 2024 form, but in group 1, not group 5.
    assert [r["source"] for r in exceptions_for(bundle, 2024, "roster")] == [
        "rosters/regular_2024.csv"
    ]
    zed = entrant(bundle, "roster", 2024, 1, "Ari Quillon")
    assert rosters(bundle, "roster", 2024)[zed] == REGULAR_2024[ZED]
    assert exceptions_for(bundle, 2025, "roster") == []
    assert exceptions_for(bundle, 2024, "playoff_roster") == []


def _output_is_the_archive(manifest: Path, tmp_path: Path) -> Path:
    return manifest.parent


def _output_inside_the_archive(manifest: Path, tmp_path: Path) -> Path:
    return manifest.parent / "export"


def _output_inside_the_archive_via_dotdot(manifest: Path, tmp_path: Path) -> Path:
    return manifest.parent / "forms" / ".." / "export"


def _private_root_inside_the_output(manifest: Path, tmp_path: Path) -> Path:
    edit_manifest(manifest, lambda data: data.update(private_root="../out/private"))
    return tmp_path / "out"


def _unknown_artifact(manifest: Path, tmp_path: Path) -> Path:
    add_record(
        manifest,
        {
            "season": 2024,
            "artifact": "payments",
            "path": "rosters/regular_2024.csv",
            "source_date": "2024-01-20",
            "columns": {"entrant": "Team Owner", "amount": "Paid"},
        },
    )
    return tmp_path / "out"


def _contact_field_mapped(manifest: Path, tmp_path: Path) -> Path:
    def change(data: dict) -> None:
        for record in data["records"]:
            if record["artifact"] == "roster":
                record["columns"]["email"] = "Email"

    edit_manifest(manifest, change)
    return tmp_path / "out"


REFUSED = {
    case.__name__.lstrip("_"): case
    for case in (
        _output_is_the_archive,
        _output_inside_the_archive,
        _output_inside_the_archive_via_dotdot,
        _private_root_inside_the_output,
        _unknown_artifact,
        _contact_field_mapped,
    )
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_unsafe_manifests_are_refused_before_writing(tmp_path, case):
    manifest = build_archive(tmp_path)
    output_root = REFUSED[case](manifest, tmp_path)
    before = tree_state(tmp_path)

    with pytest.raises(ValueError):
        intake_league(manifest, output_root=output_root)

    assert tree_state(tmp_path) == before


@pytest.mark.parametrize(
    "path",
    [
        "data/private/league/entrants.csv",
        "data/private/league/manifest.json",
        "data/private/league/rosters/regular_2024.csv",
        "data/manual/KFGL Entry Form 2025.xlsx",
        "data/manual/KFGL Standings 2025 FINAL.xlsx",
        "data/manual/entry_form.xlsx",
        # League workbooks and documents dropped at the checkout root
        # (the local manifest may read them there); `git add -A` must not
        # stage them.
        "League Entry Form 2027.xlsx",
        "League Intro 2027.docx",
        "entry_form.xlsx",
        "intro.docx",
    ],
)
def test_local_league_records_are_ignored(path):
    assert is_ignored(path)


@pytest.mark.parametrize(
    "path",
    [
        "data/manual/league_search_ledger.csv",
        "data/manual/access_sources.json",
        "tests/fixtures/league/manifest.json",
        "tests/fixtures/league/rosters/regular_2024.csv",
        # Root-level ignore rules for league binaries must not catch the
        # project's own root files.
        "pyproject.toml",
        "README.md",
    ],
)
def test_search_ledger_and_synthetic_fixture_stay_tracked(path):
    assert not is_ignored(path)


def test_search_ledger_has_dated_dispositions():
    assert LEDGER.is_file(), "every search for league records is dated in the ledger"
    header, ledger = read_csv_rows(LEDGER)
    assert LEDGER_COLUMNS <= set(header)
    today = date.today()
    for line, row in enumerate(ledger, start=2):
        assert re.fullmatch(r"\d{4}", row["season"]), line
        assert row["artifact"] in ARTIFACTS, line
        assert row["disposition"] in DISPOSITIONS, line
        assert row["location"].strip() and row["method"].strip(), line
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["searched_on"]), line
        assert date.fromisoformat(row["searched_on"]) <= today, line
    searched = {(int(row["season"]), row["artifact"]) for row in ledger}
    unsearched = {(s, a) for s in LEDGER_SEASONS for a in ARTIFACTS} - searched
    assert not unsearched, sorted(unsearched)
    assert any(row["disposition"] in {"imported", "inventoried"} for row in ledger), (
        "an intake schema alone is not enough: some actual record is imported or inventoried"
    )
    text = LEDGER.read_text(encoding="utf-8")
    assert "@" not in text
    assert not re.search(r"\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b", text)
    assert not re.search(r"\$\s?\d", text)


def test_docs_describe_league_intake():
    design = (ROOT / "docs" / "design.md").read_text(encoding="utf-8")
    match = re.search(
        r"^## [^\n]*`fantasygolf\.league_intake`[^\n]*\n(.*?)(?=^## |\Z)",
        design,
        re.MULTILINE | re.DOTALL,
    )
    assert match, "docs/design.md has no section for fantasygolf.league_intake"
    section = match.group(1)
    for term in (
        "intake_league",
        "LeagueBundle",
        "entrant_id",
        "entrants.csv",
        "data/private/",
        *(f"`{value}`" for value in AVAILABILITY),
        *(f"`{analysis}`" for analysis in sorted(ANALYSES)),
    ):
        assert term in section, f"league intake section does not document {term}"
    source = (ROOT / "docs" / "data-source.md").read_text(encoding="utf-8")
    for term in (
        "league_search_ledger.csv",
        "data/private/",
        "`columns`",
        *(f"`{kind}`" for kind in sorted(ARTIFACTS)),
        *(f"`{disposition}`" for disposition in sorted(DISPOSITIONS)),
    ):
        assert term in source, f"docs/data-source.md does not document {term}"
