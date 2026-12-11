"""League intake: the league's own records, read through an explicit allowlist.

`intake_league` reads the files an input manifest lists (entry forms, roster states, dated actions,
rules, prizes, standings) without writing beside them. It keeps only the sporting and rule fields
each record's `columns` maps, replaces every participant name with a local pseudonymous entrant id
and reports, per season and artifact kind, what was imported, what is missing and what did not
reconcile. Names reach only `<private_root>/entrants.csv`; an unmapped column is never read past
its header. docs/design.md specifies the bundle; docs/data-source.md the manifest and evidence.

This module imports no local analytics code beyond the entry-form reader.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import pandas as pd

from fantasygolf.entry_form import GROUP_LABEL, GROUPS, name_key, read_groups

ARTIFACTS = ("entry_form", "roster", "playoff_roster", "action", "rules", "prizes", "standings")
TABLES = ARTIFACTS[:-1]
# The allowlist: the only fields a record's `columns` may map. Standings and forms map none.
FIELDS = {
    "entry_form": (),
    "roster": ("entrant", "slot", "player"),
    "playoff_roster": ("entrant", "slot", "player"),
    "action": ("entrant", "slot", "outgoing", "incoming", "effective_on"),
    "rules": ("rule", "value"),
    "prizes": ("phase", "place", "amount"),
    "standings": (),
}
RECORD_KEYS = {"season", "artifact", "path", "source_date", "version", "columns"}
PROVENANCE = ["source", "source_sha256", "locator", "source_date"]
COLUMNS = {
    "entry_form": ["season", "version", "group", "entry_name", *PROVENANCE],
    "roster": ["season", "entrant_id", "slot", "player", *PROVENANCE],
    "playoff_roster": ["season", "entrant_id", "slot", "player", *PROVENANCE],
    "action": ["season", "entrant_id", "slot", "outgoing", "incoming", "effective_on", *PROVENANCE],
    "rules": ["season", "rule", "value", *PROVENANCE],
    "prizes": ["season", "phase", "place", "amount", *PROVENANCE],
    "coverage": ["season", "artifact", "availability", "rows", "records", "detail"],
    "exceptions": ["season", "artifact", "source", "locator", "reason"],
    "analyses": ["season", "analysis", "supported", "reason"],
    "inventory": ["path", "sha256"],
}
TYPES = {"season": "int64", "group": "int64", "slot": "int64", "amount": "float64"}
# What each analysis needs imported, with rows and no exception, for its season.
NEEDS = {
    "points_only": (),
    "sensitivity": (),
    "roster_policy": ("entry_form", "roster", "action"),
    "prize_estimate": ("prizes", "roster"),
}
ALWAYS = {
    "points_only": "needs no league record: scores fixed teams on public results",
    "sensitivity": "needs no league record: varies missing league evidence as stated assumptions",
}
MAPPING = "entrants.csv"
ENTRANT_ID = re.compile(r"E(\d+)")
STANDINGS = "inventoried only: standings are hashed, never imported"


@dataclass(frozen=True)
class LeagueBundle:
    tables: dict[str, pd.DataFrame]
    coverage: pd.DataFrame
    exceptions: pd.DataFrame
    analyses: pd.DataFrame
    inventory: pd.DataFrame


class _Unsupported(Exception):
    """A record in a shape the intake cannot read; the message names no value from the file."""


def intake_league(input_manifest: Path, *, output_root: Path) -> LeagueBundle:
    """Read the records `input_manifest` lists and write the bundle to `output_root`; ValueError,
    before anything is written, for an unsafe or malformed manifest."""
    manifest = Path(input_manifest).resolve()
    root = manifest.parent
    seasons, private_root, records = _read_manifest(manifest)
    out = Path(output_root).resolve()
    private = (root / private_root).resolve()
    if out.is_relative_to(root):
        raise ValueError(f"output root {out} is the input root {root} or inside it")
    if private.is_relative_to(out):
        raise ValueError(f"private root {private} is the output root {out} or inside it")
    for record in records:
        if (root / record["path"]).resolve().is_relative_to(out):
            raise ValueError(f"record {record['path']} lies inside the output root {out}")
    entrants = _Entrants(private / MAPPING)
    intake = _Intake(root, entrants)
    for season in seasons:
        intake.read(season, "entry_form", records)
    for season in seasons:
        for artifact in ARTIFACTS[1:]:
            intake.read(season, artifact, records)
    bundle = intake.bundle(seasons)
    entrants.save()
    _write(out, seasons, bundle)
    return bundle


def _read_manifest(path: Path) -> tuple[list[int], str, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("the manifest must be a JSON object")
    seasons, private_root, records = (data.get(k) for k in ("seasons", "private_root", "records"))
    if not isinstance(seasons, list) or not all(_is_int(s) for s in seasons):
        raise ValueError("manifest `seasons` must be a list of years")
    if len(set(seasons)) != len(seasons):
        raise ValueError("manifest `seasons` lists a year twice")
    if not isinstance(private_root, str) or not private_root.strip():
        raise ValueError("manifest `private_root` must name the local-only mapping directory")
    if not isinstance(records, list):
        raise ValueError("manifest `records` must be a list")
    listed = set()
    for number, record in enumerate(records, start=1):
        where = f"record {number}"
        if not isinstance(record, dict) or set(record) - RECORD_KEYS:
            raise ValueError(f"{where}: allowed keys are {sorted(RECORD_KEYS)}")
        artifact = record.get("artifact")
        if artifact not in FIELDS:
            raise ValueError(f"{where}: unknown artifact {artifact!r}")
        if record.get("season") not in seasons or not _is_int(record.get("season")):
            raise ValueError(f"{where}: season is not one of the manifest's seasons")
        rel = record.get("path")
        if not isinstance(rel, str) or not rel.strip() or Path(rel).is_absolute():
            raise ValueError(f"{where}: path must be relative to the manifest's directory")
        try:
            date.fromisoformat(record.get("source_date"))
        except (TypeError, ValueError):
            raise ValueError(f"{where}: source_date must be an ISO date") from None
        if not isinstance(record.get("version", ""), str):
            raise ValueError(f"{where}: version must be text")
        columns = record.get("columns", {})
        if not isinstance(columns, dict):
            raise ValueError(f"{where}: columns must map fields to headers")
        for field, header in columns.items():
            if field not in FIELDS[artifact]:
                raise ValueError(f"{where}: {artifact} may map only {list(FIELDS[artifact])}")
            if not isinstance(header, str) or not header.strip():
                raise ValueError(f"{where}: the {field} mapping must name a header")
        key = (record["season"], artifact, rel)
        if key in listed:
            raise ValueError(f"{where}: lists {rel} as {artifact} for {key[0]} again")
        listed.add(key)
    return seasons, private_root, records


class _Entrants:
    """The local-only linkage of names to `E<digits>` ids: existing rows are honoured, a new name
    (compared ignoring case, accents, spacing and punctuation) gets the next unused id."""

    def __init__(self, path: Path):
        self.path = path
        self.header = ["entrant_id", "name"]
        self.ids: dict[str, str] = {}
        self.added: list[dict[str, str]] = []
        self.next = 1
        if not path.is_file():
            return
        with path.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            self.header = list(reader.fieldnames or [])
            if not {"entrant_id", "name"} <= set(self.header):
                raise ValueError(f"{MAPPING} needs entrant_id and name columns")
            for line, row in enumerate(reader, start=2):
                entrant_id, key = (row["entrant_id"] or "").strip(), name_key(row["name"] or "")
                number = ENTRANT_ID.fullmatch(entrant_id)
                if not number or not key:
                    raise ValueError(f"{MAPPING} row {line}: needs an E<digits> id and a name")
                if self.ids.setdefault(key, entrant_id) != entrant_id:
                    raise ValueError(f"{MAPPING} row {line}: the name already has another id")
                self.next = max(self.next, int(number[1]) + 1)

    def id_for(self, name: str) -> str:
        key = name_key(name)
        if key not in self.ids:
            self.ids[key] = f"E{self.next:03d}"
            self.next += 1
            self.added.append({"entrant_id": self.ids[key], "name": name.strip()})
        return self.ids[key]

    def save(self) -> None:
        """Append the new names; an unchanged mapping is not rewritten."""
        if not self.added:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fresh = not self.path.is_file()
        if not fresh and not self.path.read_bytes().endswith(b"\n"):
            with self.path.open("a", encoding="utf-8") as file:
                file.write("\n")
        with self.path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.header, lineterminator="\n")
            if fresh:
                writer.writeheader()
            writer.writerows(self.added)


class _Intake:
    """Reads one season and artifact kind at a time, hashing every file it opens."""

    def __init__(self, root: Path, entrants: _Entrants):
        self.root = root
        self.entrants = entrants
        self.rows: dict[str, list[dict]] = {kind: [] for kind in TABLES}
        self.exceptions: list[dict] = []
        self.hashes: dict[str, str] = {}
        self.coverage: list[dict] = []
        self.forms: dict[int, dict[int, set[str]]] = {}

    def flag(self, season, artifact, source, reason, locator=None) -> None:
        """An exception row; its reason names the place in the file, never a value from it."""
        self.exceptions.append(
            {"season": season, "artifact": artifact, "source": source, "locator": locator,
             "reason": reason}
        )  # fmt: skip

    def read(self, season: int, artifact: str, records: list[dict]) -> None:
        mine = [r for r in records if r["season"] == season and r["artifact"] == artifact]
        flagged, imported = len(self.exceptions), len(self.rows.get(artifact, []))
        found, unsupported = [], False
        for record in mine:
            data = self._load(record["path"])
            if data is None:
                self.flag(season, artifact, record["path"], "the listed file does not exist")
            else:
                found.append((record, data))
        competing = artifact == "entry_form" and len(found) > 1
        if competing:  # no version is chosen, not even the latest-dated one
            paths = ", ".join(record["path"] for record, _ in found)
            for record, _ in found:
                reason = f"competing entry forms for {season} ({paths}): none is chosen"
                self.flag(season, artifact, record["path"], reason)
        elif artifact != "standings":
            for record, data in found:
                try:
                    self._import(season, artifact, record, data)
                except _Unsupported as error:
                    unsupported = True
                    self.flag(season, artifact, record["path"], str(error))
        if artifact in ("roster", "playoff_roster"):
            self._reconcile(season, artifact, imported, check_groups=artifact == "roster")
        rows = len(self.rows.get(artifact, [])) - imported
        exceptions = len(self.exceptions) - flagged
        if not mine:
            status, detail, rows = "unavailable", "no record listed", None
        elif not found:
            status, detail, rows = "unavailable", "the listed file does not exist", None
        elif artifact == "standings":
            status, detail, rows = "unsupported", STANDINGS, 0
        elif competing:
            status, detail = "unresolved", "competing entry forms: none is chosen"
        elif rows == 0 and unsupported:
            status, detail = "unsupported", "a record's shape cannot be read"
        elif exceptions:
            status, detail = "partial", f"{exceptions} exception(s); see exceptions.csv"
        else:
            status, detail = "imported", None
        self.coverage.append(
            {"season": season, "artifact": artifact, "availability": status, "rows": rows,
             "records": len(mine), "detail": detail}
        )  # fmt: skip

    def _load(self, rel: str) -> bytes | None:
        path = self.root / rel
        if not path.is_file():
            return None
        data = path.read_bytes()
        self.hashes[rel] = hashlib.sha256(data).hexdigest()
        return data

    def _import(self, season: int, artifact: str, record: dict, data: bytes) -> None:
        provenance = {
            "source": record["path"],
            "source_sha256": self.hashes[record["path"]],
            "source_date": record["source_date"],
        }
        if artifact == "entry_form":
            try:  # the bytes parsed are the bytes hashed
                groups = read_groups(io.BytesIO(data))
            except (ValueError, KeyError, IndexError, BadZipFile, ParseError) as error:
                raise _Unsupported(
                    f"not an entry form read_groups can read ({type(error).__name__}): it needs "
                    "list dropdowns for groups 1..20 over single-column pools"
                ) from None
            pools: dict[int, set[str]] = {}
            places: dict[int, int] = {}
            for group, name in zip(groups["group"].astype(int), groups["entry_name"], strict=True):
                pools.setdefault(group, set()).add(name_key(name))
                places[group] = places.get(group, 0) + 1
                self.rows[artifact].append(
                    {"season": season, "version": record.get("version"), "group": group,
                     "entry_name": name, "locator": f"group {group} #{places[group]}",
                     **provenance}
                )  # fmt: skip
            self.forms[season] = pools
            return
        for number, values in _csv_rows(artifact, record, data):
            parsed = _fields(artifact, values, self.entrants)
            if isinstance(parsed, str):
                self.flag(season, artifact, record["path"], parsed, f"row {number}")
            else:
                self.rows[artifact].append(
                    {"season": season, **parsed, "locator": f"row {number}", **provenance}
                )

    def _reconcile(self, season: int, artifact: str, start: int, *, check_groups: bool) -> None:
        """A second pick for one entrant's slot, or a regular pick outside its group on the
        season's imported form, becomes an exception instead of a row."""
        kept, seen = [], set()
        pools = self.forms.get(season) if check_groups else None
        for row in self.rows[artifact][start:]:
            slot = row["slot"]
            if (row["entrant_id"], slot) in seen:
                reason = f"a second slot-{slot} pick for one entrant"
            elif pools is not None and name_key(row["player"]) not in pools.get(slot, set()):
                reason = f"the slot-{slot} pick is not in group {slot} of the season's entry form"
            else:
                seen.add((row["entrant_id"], slot))
                kept.append(row)
                continue
            self.flag(season, artifact, row["source"], reason, row["locator"])
        self.rows[artifact][start:] = kept

    def bundle(self, seasons: list[int]) -> LeagueBundle:
        coverage = _frame(self.coverage, "coverage").astype({"rows": "Int64", "records": "int64"})
        status = {
            (row["season"], row["artifact"]): row["availability"] == "imported" and row["rows"] > 0
            for row in self.coverage
        }
        analyses = []
        for season in seasons:
            for analysis, needs in NEEDS.items():
                lacking = [kind for kind in needs if not status[(season, kind)]]
                if analysis in ALWAYS:
                    reason = ALWAYS[analysis]
                elif lacking:
                    reason = f"needs {', '.join(needs)} imported; lacking {', '.join(lacking)}"
                else:
                    reason = f"{', '.join(needs)} imported"
                analyses.append(
                    {"season": season, "analysis": analysis, "supported": not lacking,
                     "reason": reason}
                )  # fmt: skip
        return LeagueBundle(
            tables={kind: _frame(self.rows[kind], kind) for kind in TABLES},
            coverage=coverage,
            exceptions=_frame(self.exceptions, "exceptions"),
            analyses=_frame(analyses, "analyses").astype({"supported": "bool"}),
            inventory=_frame(sorted(self.hashes.items()), "inventory"),
        )


def _csv_rows(artifact: str, record: dict, data: bytes) -> list[tuple[int, dict[str, str]]]:
    """(row number, mapped field -> text) for each non-blank row; only mapped columns are read.
    Row 1 is the header."""
    suffix = Path(record["path"]).suffix.lower()
    if suffix != ".csv":
        raise _Unsupported(f"a {artifact} record is read as CSV, not {suffix or 'a bare file'}")
    columns = record.get("columns", {})
    unmapped = [field for field in FIELDS[artifact] if field not in columns]
    if unmapped:
        raise _Unsupported(f"the record maps no column for {', '.join(unmapped)}")
    try:
        rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    except (UnicodeDecodeError, csv.Error):
        raise _Unsupported("not UTF-8 CSV text") from None
    header = [cell.strip() for cell in rows[0]] if rows else []
    index = {}
    for field in FIELDS[artifact]:
        hits = [i for i, cell in enumerate(header) if cell == columns[field].strip()]
        if len(hits) != 1:
            count = "no" if not hits else "more than one"
            raise _Unsupported(f"the header has {count} column {columns[field]!r} for {field}")
        index[field] = hits[0]
    found = []
    for number, row in enumerate(rows[1:], start=2):
        if any(cell.strip() for cell in row):
            found.append(
                (number, {f: row[i].strip() if i < len(row) else "" for f, i in index.items()})
            )
    return found


def _fields(artifact: str, values: dict[str, str], entrants: _Entrants) -> dict | str:
    """The row's analysis fields, or why it cannot be used (naming no value)."""
    row: dict = {}
    for field in FIELDS[artifact]:
        text = values[field]
        if not text or (field == "entrant" and not name_key(text)):
            return f"no {field}" + (", so the action is undated" if field == "effective_on" else "")
        if field == "entrant":
            row["entrant_id"] = entrants.id_for(text)
        elif field == "slot":
            label = GROUP_LABEL.fullmatch(text)
            if not label or int(label[1]) not in GROUPS:
                return "the slot is not a group 1..20"
            row[field] = int(label[1])
        elif field == "effective_on":
            if not _iso(text):
                return "effective_on is not an ISO 8601 date, so the action is undated"
            row[field] = text
        elif field == "amount":
            amount = _number(text)
            if amount is None:
                return "the amount is not a number"
            row[field] = amount
        else:
            row[field] = text
    return row


def _iso(text: str) -> bool:
    for parse in (date.fromisoformat, datetime.fromisoformat):
        try:
            parse(text)
            return True
        except ValueError:
            continue
    return False


def _number(text: str) -> float | None:
    try:
        value = float(re.sub(r"[$,\s]", "", text))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _frame(rows: list, table: str) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=COLUMNS[table])
    return frame.astype({c: t for c, t in TYPES.items() if c in frame.columns})


def _write(out: Path, seasons: list[int], bundle: LeagueBundle) -> None:
    (out / "tables").mkdir(parents=True, exist_ok=True)
    for kind, frame in bundle.tables.items():
        frame.to_csv(out / "tables" / f"{kind}.csv", index=False, lineterminator="\n")
    for name in ("coverage", "exceptions", "inventory"):
        getattr(bundle, name).to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    summary = {
        "seasons": seasons,
        "analyses": json.loads(bundle.analyses.to_json(orient="records")),
        "coverage": json.loads(bundle.coverage.to_json(orient="records")),
    }
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m fantasygolf.league_intake",
        description="Import the league records a manifest lists into a pseudonymous bundle.",
    )
    parser.add_argument("--manifest", type=Path, required=True, help="the input manifest (JSON)")
    parser.add_argument("--output-root", type=Path, required=True, help="where the bundle goes")
    args = parser.parse_args(argv)
    bundle = intake_league(args.manifest, output_root=args.output_root)
    # Counts and dispositions only: never a value from a record.
    for row in bundle.coverage.to_dict("records"):
        if row["records"]:
            rows = "-" if pd.isna(row["rows"]) else row["rows"]
            print(f"{row['season']} {row['artifact']}: {row['availability']}, rows {rows}")
    supported = bundle.analyses.loc[bundle.analyses["supported"]]
    print(
        f"{len(bundle.inventory)} file(s) inventoried, {len(bundle.exceptions)} exception(s), "
        f"{len(supported)} of {len(bundle.analyses)} season analyses supported"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
