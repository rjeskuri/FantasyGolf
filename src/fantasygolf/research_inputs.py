"""Portable baseline inputs: normalize an input root laid out like `data/` without changing it.

`load_inputs` opens the DuckDB read-only (never creating it), reads the manual CSVs, the entry
form and the cached pgatour.com JSON, and returns an `InputBundle`: feature sources, realized
labels, the entry-form groups, a coverage report naming every missing table, file or identity,
and an inventory hashing every file it read. It writes only to an explicit output root outside
the input root. docs/design.md specifies the tables; docs/data-source.md their sources.

This module uses the entry-form reader and the payout scoring audit.
"""

import hashlib
import io
import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from functools import cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from fantasygolf.entry_form import name_key, read_groups
from fantasygolf.event_scoring import audit_payouts

DATABASE = "fantasygolf.duckdb"
ARCHIVED = "archived-v1"
ARCHIVE_SOURCES = "archived-sources.json"
FEEDER_BOARD = re.compile(r"raw/developmental/[HR][0-9]{7}\.json")
CARDS = "manual/historical_tour_cards.csv"
CLASSES = "manual/college_classes.csv"
CLASS_LINKS = "manual/college_class_matches.csv"
TABLES = (
    "main.players",
    "main.player_xref",
    "main.events",
    "main.results",
    "main.season_stats",
    "pga_archive.tournament_results",
)
DEPARTURES = "manual/tour_departures.csv"
GRADUATES = "manual/tour_graduates.csv"
CORRECTIONS = "manual/historical_field_corrections.csv"
EDITIONS = "manual/historical_payout_editions.csv"
BOARDS = "manual/historical_payout_players.csv"
OVERRIDES = "manual/identity_overrides.csv"
ENTRY_FORM = "manual/entry_form.xlsx"
AUDITED = "winner and payout match"
BACKFILL_SOURCE = "verified backfill"
ARCHIVE_VERIFICATION = "archive_payout_verification"
RECONCILED = (0.97, 1.03)  # paid total over advertised purse
BACKFILL_EDITIONS = "manual/payout_backfill_editions.csv"
PLAYER_ID = re.compile(r"pgatour:(?:[0-9]{5}|[1-9][0-9]{5,})")
FINISH = re.compile(r"T?[1-9][0-9]*")
NON_FINISHES = {"CUT", "MC", "MISSED CUT", "MDF", "W/D", "WD", "DQ"}
SG = {"02567": "ott", "02568": "approach", "02569": "around_green", "02564": "putting"}
SG_TOTAL = "02675"
QSCHOOL = re.compile(r"q-school|qualifying (school|tournament)", re.I)
UNPOINTED = {"027", "028", "060"}  # kept although no FedEx points are published
# With no decision date, only an open-ended override reaches the entry form.
NOW = pd.Timestamp.max

COLUMNS = {
    "schedules": [
        "year", "event_id", "name", "start_date", "end_date", "status", "purse",
        "purse_source", "fedex_points", "source",
    ],
    "skill": ["player_id", "year", *SG.values(), "total", "rounds"],
    "players": ["player_id", "full_name", "country", "birth_date", "turned_pro"],
    "identity": [
        "evidence", "name", "player_id", "source", "source_player_id", "event_id",
        "effective_from", "effective_to", "evidence_url",
    ],
    "status": ["player_id", "name", "known_on", "effective_on", "event", "evidence", "url"],
    "graduates": ["season", "known_on", "player_id", "name", "class_rank", "url"],
    "developmental": [
        "event_id", "event_name", "known_on", "route", "player_id", "name", "pos", "finish",
        "rounds", "relative_strokes", "field",
    ],
    "payouts": ["year", "event_id", "player_id", "name", "pos", "money", "source", "resolution"],
    "fields": ["event_id", "player_id", "pos"],
    "groups": ["group", "entry_name", "player_id", "resolution"],
    "coverage": ["kind", "source", "status", "rows", "detail"],
    "inventory": ["path", "sha256"],
}  # fmt: skip


@dataclass(frozen=True)
class InputBundle:
    features: dict[str, pd.DataFrame]
    labels: dict[str, pd.DataFrame]
    groups: pd.DataFrame
    coverage: pd.DataFrame
    inventory: pd.DataFrame
    input_profile: str | None = None

    @property
    def verified_archive_editions(self) -> frozenset[str]:
        """Retained archive editions independently reconciled to a documented paid total."""
        if self.coverage.empty:
            return frozenset()
        verified = self.coverage["kind"].eq(ARCHIVE_VERIFICATION)
        verified &= self.coverage["status"].eq("verified")
        return frozenset(self.coverage.loc[verified, "source"])


def load_inputs(
    input_root: Path,
    *,
    output_root: Path | None = None,
    decision_date: str | None = None,
    require_evidence_offsets: bool = False,
    input_profile: str | None = None,
) -> InputBundle:
    """Read `input_root` without writing to it; with `output_root` (which must lie outside it)
    also write the bundle there as CSV. Resolve the form on the ISO `decision_date` when given.
    With `require_evidence_offsets`, departure and graduate timestamps must have a UTC offset.
    """
    root = Path(input_root).resolve()
    out = None if output_root is None else Path(output_root).resolve()
    if out is not None and out.is_relative_to(root):
        raise ValueError(f"output root {out} is inside the input root {root}")
    form_date = NOW if decision_date is None else pd.Timestamp(date.fromisoformat(decision_date))
    src = _Sources(root)
    if input_profile == ARCHIVED:
        src.set_archive_sources()
    elif input_profile is not None:
        raise ValueError(f"unknown input_profile {input_profile!r}")
    db = _read_database(src)
    if src.required is not None:
        for table in ("main.players", "main.season_stats", "pga_archive.tournament_results"):
            if db[table] is None:
                raise ValueError(f"{DATABASE} lacks required table {table}")
    departures = src.csv(DEPARTURES)
    graduates = src.csv(GRADUATES)
    corrections = src.csv(CORRECTIONS)
    editions, boards = src.csv(EDITIONS), src.csv(BOARDS)
    overrides = src.csv(OVERRIDES)
    boards, purses = _reviewed_boards(src, editions, boards)
    schedules = _schedules(src, purses)
    players = _frame(db["main.players"], "players", dates=["birth_date"])
    identity = _Identity(players, overrides)
    payout_identity = identity if src.required is None else _Identity(players, None)
    payouts = _payouts(src, db, boards, editions, corrections, schedules, players, payout_identity)
    if src.required is not None:
        undated = set(payouts["event_id"]) - set(schedules["event_id"]) - src.excluded
        if undated:
            raise ValueError(
                f"missing archive PGA calendar entries for {', '.join(sorted(undated))}"
            )
    entrants = payouts.loc[payouts["pos"].ne("DNS")]
    incomplete = set(entrants.loc[entrants["player_id"].isna(), "event_id"])
    features = {
        "schedules": schedules,
        "skill": _skill(db["main.season_stats"]),
        "players": players,
        "identity": _identity_evidence(db["main.player_xref"], overrides, corrections),
        "status": _frame(
            departures,
            "status",
            rename={"full_name": "name"},
            timestamps=["known_on", "effective_on"],
            require_offsets=require_evidence_offsets,
        ),
        "graduates": _frame(
            graduates,
            "graduates",
            timestamps=["known_on"],
            numbers=["season", "class_rank"],
            require_offsets=require_evidence_offsets,
        ),
        "developmental": _developmental(src),
    }
    labels = {
        "payouts": payouts,
        "fields": entrants.loc[
            ~entrants["event_id"].isin(incomplete), COLUMNS["fields"]
        ].reset_index(drop=True),
    }
    groups = _groups(src, identity, form_date)
    if src.required is not None:
        for event_id in src.excluded:
            src.cover("archive scope", event_id, "excluded", detail="outside retained annual scope")
        for event_id in src.unlinked_unpaid:
            src.cover("archive entrants", event_id, "identified only")
        for event_id, rel in src.paid_totals.items():
            data = src.json(rel)
            if not data or data.get("id") != event_id:
                raise ValueError(f"{ARCHIVE_SOURCES} lacks a paid-total source for {event_id}")
            column = data["additionalDataHeaders"].index("Official Money")
            amounts = pd.Series([_money(p["additionalData"][column]) for p in data["players"]])
            total = amounts.sum(min_count=1)
            board = payouts.loc[payouts["event_id"].eq(event_id), "money"]
            if board.empty or board.isna().any() or not abs(board.sum() - total) < 0.005:
                raise ValueError(f"{ARCHIVE_SOURCES} paid total does not match {event_id}")
            src.cover(ARCHIVE_VERIFICATION, event_id, "verified", len(board), rel)
        features["graduates"] = pd.concat(
            [features["graduates"], _archive_links(src, CARDS, identity)], ignore_index=True
        )
        classes = CLASSES if CLASSES in src.required else CLASS_LINKS
        feeder = features["developmental"]
        features["college"] = _archive_links(src, classes, payout_identity, feeder=feeder)
        for rel in sorted(src.required - src.hashes.keys()):
            src.read(rel)
    for resolver in (identity,) if payout_identity is identity else (identity, payout_identity):
        for (table, name), (rows, reasons) in resolver.unresolved.items():
            detail = f"{table}: {'; '.join(sorted(reasons))}"
            src.cover("identity", name, "unresolved", rows, detail)
    bundle = InputBundle(
        features=features,
        labels=labels,
        groups=groups,
        coverage=pd.DataFrame(src.rows, columns=COLUMNS["coverage"]).astype({"rows": "Int64"}),
        inventory=pd.DataFrame(sorted(src.hashes.items()), columns=COLUMNS["inventory"]),
        input_profile=input_profile,
    )
    if out is not None:
        _write(out, bundle)
    return bundle


class _Sources:
    """Reads files under the input root, hashing each one read and noting what was found."""

    def __init__(self, root: Path):
        self.root = root
        self.hashes: dict[str, str] = {}
        self.rows: list[dict] = []
        self.files: dict[str, dict] = {}
        self.required: set[str] | None = None

    def set_archive_sources(self):
        data = self.read(ARCHIVE_SOURCES)
        if data is None:
            raise ValueError(f"missing required archive source {ARCHIVE_SOURCES}")
        spec = json.loads(data)
        self.required = self._source_paths(spec.get("required"))
        expected = self._source_paths(spec.get("expected_sources", []))
        self.excluded = set(spec.get("excluded_editions", []))
        self.unlinked_unpaid = set(spec.get("unlinked_unpaid_editions", []))
        self.paid_totals = spec.get("paid_totals", {})
        self.retrospective_closes = spec.get("retrospective_closes", {})
        if self.retrospective_closes:
            if not expected or not {
                "excluded_editions",
                "unlinked_unpaid_editions",
                "paid_totals",
            }.issubset(spec):
                raise ValueError(f"{ARCHIVE_SOURCES} needs owner coverage and payout dispositions")
            for rel, digest in self.retrospective_closes.items():
                if not FEEDER_BOARD.fullmatch(rel) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError(f"{ARCHIVE_SOURCES} has an invalid retrospective board: {rel}")
        mandatory = {DATABASE, ENTRY_FORM, CARDS}
        mandatory.add(CLASSES if CLASSES in self.required else CLASS_LINKS)
        mandatory |= expected | self._source_paths(list(self.paid_totals.values()))
        mandatory |= self.retrospective_closes.keys()
        if self.required & {BOARDS, EDITIONS}:
            mandatory |= {BOARDS, EDITIONS}
        for rel in sorted(self.required | mandatory):
            if rel not in self.required or not (self.root / rel).is_file():
                raise ValueError(f"missing required archive source {rel}")

    @staticmethod
    def _source_paths(paths):
        if not isinstance(paths, list) or any(
            not isinstance(rel, str)
            or not Path(rel).parts
            or Path(rel).is_absolute()
            or ".." in Path(rel).parts
            or Path(rel).as_posix() != rel
            for rel in paths
        ):
            raise ValueError(f"{ARCHIVE_SOURCES} requires a list of relative source paths")
        return set(paths)

    def cover(self, kind, source, status, rows=None, detail=None) -> dict:
        row = {"kind": kind, "source": source, "status": status, "rows": rows, "detail": detail}
        self.rows.append(row)
        return row

    def read(self, rel: str) -> bytes | None:
        """The file's bytes, or None (with a `missing` coverage row) when it does not exist."""
        path = self.root / rel
        if self.required is not None and rel not in self.required:
            return None
        if not path.is_file():
            self.cover("file", rel, "missing")
            return None
        if rel == DATABASE:  # possibly large: hashed in chunks, opened by DuckDB later
            with path.open("rb") as file:
                data, digest = b"", hashlib.file_digest(file, "sha256")
        else:
            data = path.read_bytes()
            digest = hashlib.sha256(data)
        self.hashes[rel] = digest.hexdigest()
        self.files[rel] = self.cover("file", rel, "present")
        return data

    def csv(self, rel: str) -> pd.DataFrame | None:
        data = self.read(rel)
        if data is None:
            return None
        frame = pd.read_csv(io.BytesIO(data), dtype=str, encoding="utf-8-sig")
        self.files[rel]["rows"] = len(frame)
        return frame

    def json(self, rel: str, *, envelope=False):
        """The cached envelope's `data`, or None when the file is missing."""
        data = self.read(rel)
        if data is None:
            return None
        record = json.loads(data)
        payload = record["data"]
        self.files[rel]["rows"] = len(payload) if isinstance(payload, list) else None
        return record if envelope else payload

    def glob(self, pattern: str) -> list[str]:
        paths = [p.relative_to(self.root).as_posix() for p in sorted(self.root.glob(pattern))]
        return paths if self.required is None else [p for p in paths if p in self.required]


def _read_database(src: _Sources) -> dict[str, pd.DataFrame | None]:
    """Each table this module needs, or None (with a `missing` coverage row) when it is absent."""
    found = dict.fromkeys(TABLES)
    if src.read(DATABASE) is None:
        for name in TABLES:
            src.cover("table", name, "missing")
        return found
    queries = {
        "main.players": f"SELECT {', '.join(COLUMNS['players'])} FROM main.players",
        "main.player_xref": "SELECT player_id, source, source_player_id FROM main.player_xref",
        "main.events": "SELECT event_id, source_event_id, season_label FROM main.events",
        "main.results": """SELECT event_id, player_id, position_text AS pos,
            earnings_official AS money FROM main.results""",
        "main.season_stats": f"""SELECT player_id, season_label AS year, stat_id, measure, value
            FROM main.season_stats WHERE stat_id IN ({", ".join(repr(s) for s in [*SG, SG_TOTAL])})
            AND measure IN ('AVG', 'MEASURED ROUNDS') AND value IS NOT NULL""",
        "pga_archive.tournament_results": """SELECT season AS year, event_id, "Player" AS name,
            "Position" AS pos, player_id, money_usd AS money, check_status
            FROM pga_archive.tournament_results""",
    }
    con = duckdb.connect(str(src.root / DATABASE), read_only=True)
    try:
        present = {
            f"{schema}.{table}"
            for schema, table in con.execute(
                "SELECT schema_name, table_name FROM duckdb_tables() "
                "WHERE database_name = current_database()"
            ).fetchall()
        }
        for name in TABLES:
            if name not in present:
                src.cover("table", name, "missing")
                continue
            count = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
            src.cover("table", name, "present", count)
            found[name] = con.execute(queries[name]).df()
    finally:
        con.close()
    return found


def _frame(
    frame, table, *, rename=None, dates=(), timestamps=(), numbers=(), require_offsets=False
) -> pd.DataFrame:
    """`frame` in the table's columns (empty when its source is missing), types parsed."""
    if frame is None:
        frame = pd.DataFrame(columns=COLUMNS[table])
    frame = frame.rename(columns=rename or {})
    absent = [c for c in COLUMNS[table] if c not in frame.columns]
    if absent:
        raise ValueError(f"{table} source lacks columns {absent}")
    frame = frame[COLUMNS[table]].copy()
    for column in dates:
        frame[column] = pd.to_datetime(frame[column])
    for column in timestamps:
        # Parse separately to preserve calendar dates alongside offset-aware instants.
        stamps = frame[column].map(pd.Timestamp)
        if require_offsets:
            for raw, stamp in zip(frame[column], stamps, strict=True):
                if pd.notna(stamp) and stamp.tzinfo is None:
                    # The original text still distinguishes a date from a naive midnight.
                    try:
                        date.fromisoformat(raw.strip())
                    except ValueError:
                        raise ValueError(f"{table}.{column} timestamp needs a UTC offset") from None
        frame[column] = stamps
    for column in numbers:
        frame[column] = pd.to_numeric(frame[column])
    return frame.reset_index(drop=True)


def _span(year, display) -> tuple[date | None, date | None]:
    """Start and closing dates of a schedule's `displayDate` ("Mar 5 - 8", "Feb 27 - Mar 2",
    "Dec 30 - Jan 2") in calendar `year`; None for both when it cannot be read."""
    try:
        parts = str(display).replace("–", "-").split("-")
        start = datetime.strptime(f"{int(year)} {parts[0].strip()}", "%Y %b %d").date()
        last = parts[-1].strip()
        if last.isdigit():
            return start, date(start.year, start.month, int(last))
        end = datetime.strptime(f"{start.year} {last}", "%Y %b %d").date()
        return start, end.replace(year=start.year + int(end.month < start.month))
    except (TypeError, ValueError):
        return None, None


def _money(text) -> float:
    """A published amount ("$6,200,000"); missing (never 0) when absent, unreadable or $0."""
    try:
        value = float(str(text).replace("$", "").replace(",", "").strip())
    except ValueError:
        return np.nan
    return value if value > 0 else np.nan


def _reviewed_boards(src, editions, boards) -> tuple[pd.DataFrame | None, pd.Series]:
    """Reviewed payout boards reconciled against their editions (ValueError when one does not),
    and the editions' purses by event."""
    if editions is None:
        if boards is not None:
            src.files[BOARDS]["detail"] = f"not applied: {EDITIONS} is missing"
        return None, pd.Series(dtype=float)
    editions = editions.set_index("event_id")
    if not editions.index.is_unique:
        raise ValueError(f"{EDITIONS} lists an event twice")
    purses = editions["purse"].map(_money).dropna()
    if boards is None:
        return None, purses
    rows = boards[["year", "event_id", "player_id", "name", "pos", "money"]].copy()
    if rows.isna().any().any():
        raise ValueError(f"{BOARDS} has blank cells")
    rows["year"] = rows["year"].astype(int)
    rows["money"] = rows["money"].astype(float)
    for column in ("year", "players", "paid_players"):
        editions[column] = editions[column].astype(int)
    for column in ("official_total", "winner_share"):
        editions[column] = editions[column].astype(float)
    if (
        rows.duplicated(["event_id", "player_id"]).any()
        or rows["money"].lt(0).any()
        or rows.loc[rows["pos"].eq("DNS"), "money"].ne(0).any()
        or set(rows["event_id"]) != set(editions.index)
    ):
        raise ValueError(f"{BOARDS} and {EDITIONS} are incomplete or inconsistent")
    for event_id, group in rows.groupby("event_id"):
        ref = editions.loc[event_id]
        winners = group.loc[group["pos"].isin(["1", "T1"])]
        if (
            len(group) != ref["players"]
            or not group["year"].eq(ref["year"]).all()
            or group["money"].gt(0).sum() != ref["paid_players"]
            or (group["money"] * 100).round().sum() != round(ref["official_total"] * 100)
            or set(winners["player_id"]) != set(str(ref["winner_ids"]).split("|"))
            or not winners["money"].eq(ref["winner_share"]).all()
        ):
            raise ValueError(f"The reviewed payout board for {event_id} does not reconcile")
    return rows, purses


def _additional_event_exemption(schedules: pd.DataFrame) -> pd.Series:
    return schedules["year"].eq(2027) & (
        schedules["name"].fillna("").astype(str).str.contains("Additional Event", regex=False)
    )


def _schedule_conflicts(schedules: pd.DataFrame) -> list[str]:
    """Edition IDs with conflicting dates, status, purse or points eligibility evidence."""
    name_exemption = (
        _additional_event_exemption(schedules)
        & schedules["fedex_points"].fillna("").astype(str).eq("")
        & ~schedules["event_id"].astype(str).str[-3:].isin(UNPOINTED)
    )
    calendar = (
        schedules.drop(columns=["source", "name", "purse_source"])
        .assign(name_exemption=name_exemption)
        .drop_duplicates()
    )
    return calendar.loc[calendar["event_id"].duplicated(keep=False), "event_id"].unique().tolist()


def _schedules(src, purses) -> pd.DataFrame:
    """One row per schedule entry; `year` is the season the file was fetched for."""
    files = src.glob("raw/analytics-schedules/[0-9][0-9][0-9][0-9].json")
    files += src.glob("raw/pgatour-public/[0-9][0-9][0-9][0-9]/schedule.json")
    if not files:
        src.cover("file", "raw/analytics-schedules/<year>.json", "missing", detail="no schedules")
    rows = []
    for rel in files:
        season = int(re.search(r"(\d{4})", rel)[1])
        for e in src.json(rel):
            start, end = _span(e.get("year") or season, e.get("displayDate"))
            reviewed = purses.get(e["tournamentId"], np.nan)
            published = _money(e.get("purse"))
            source = "reviewed edition" if pd.notna(reviewed) else "schedule"
            rows.append(
                {
                    "year": season,
                    "event_id": e["tournamentId"],
                    "name": e.get("name"),
                    "start_date": start,
                    "end_date": end,
                    "status": e.get("status"),
                    "purse": reviewed if pd.notna(reviewed) else published,
                    "purse_source": source if pd.notna(reviewed) or pd.notna(published) else None,
                    "fedex_points": (e.get("standings") or {}).get("value"),
                    "source": rel,
                }
            )
    frame = pd.DataFrame(rows, columns=COLUMNS["schedules"])
    for event in _schedule_conflicts(frame):
        src.cover("schedule conflict", event, "conflicting")
    frame = frame.drop_duplicates("event_id", keep="first")
    return _frame(frame, "schedules", dates=["start_date", "end_date"])


def _skill(stats) -> pd.DataFrame:
    """One row per player and season with a strokes-gained average; absent components missing."""
    if stats is None or not stats["measure"].eq("AVG").any():
        return _frame(None, "skill")
    names = {**SG, SG_TOTAL: "total"}
    averages = (
        stats.loc[stats["measure"].eq("AVG")]
        .pivot(index=["player_id", "year"], columns="stat_id", values="value")
        .rename(columns=names)
    )
    rounds = stats.loc[stats["stat_id"].eq(SG_TOTAL) & stats["measure"].eq("MEASURED ROUNDS")]
    skill = averages.join(rounds.set_index(["player_id", "year"])["value"].rename("rounds"))
    return skill.rename_axis(columns=None).reset_index().reindex(columns=COLUMNS["skill"])


class _Identity:
    """Resolves published names to player ids from dated overrides and the player directory."""

    def __init__(self, players: pd.DataFrame, overrides: pd.DataFrame | None):
        self.directory: dict[str, set[str]] = {}
        for player_id, name in zip(players["player_id"], players["full_name"], strict=True):
            if isinstance(name, str):
                self.directory.setdefault(name_key(name), set()).add(player_id)
        self.windows: dict[str, list[tuple]] = {}
        for row in (overrides if overrides is not None else pd.DataFrame()).itertuples():
            if not all(isinstance(v, str) for v in (row.name, row.player_id, row.effective_from)):
                raise ValueError(f"{OVERRIDES} needs a name, player_id and effective_from")
            window = (pd.Timestamp(row.effective_from), pd.Timestamp(row.effective_to))
            self.windows.setdefault(name_key(row.name), []).append((*window, row.player_id))
        self.unresolved: dict[tuple[str, str], tuple[int, set[str]]] = {}

    def resolve(
        self, table, name, start, end, *, record=True, additional_ids=()
    ) -> tuple[str | None, str | None]:
        """The one player `name` can mean on a row spanning `start`..`end`, and how it was
        resolved; a name that has overrides resolves only inside one of their windows."""
        if not isinstance(name, str):
            return self._unresolved(table, "(no name)", "no name", record)
        key = name_key(name)
        windows = self.windows.get(key, [])
        ids = {pid for lo, hi, pid in windows if lo <= start and (pd.isna(hi) or end <= hi)}
        if len(ids) == 1:
            return ids.pop(), "override"
        if ids:
            return self._unresolved(table, name, "overrides disagree", record)
        if windows:
            return self._unresolved(table, name, "no identity override covers its date", record)
        ids = self.directory.get(key, set()).union(additional_ids)
        if len(ids) == 1:
            return next(iter(ids)), "name_match"
        reason = f"{len(ids)} players share the name" if ids else "no player has the name"
        return self._unresolved(table, name, reason, record)

    def _unresolved(self, table, name, reason, record) -> tuple[None, None]:
        if record:
            rows, reasons = self.unresolved.get((table, name), (0, set()))
            self.unresolved[(table, name)] = (rows + 1, reasons | {reason})
        return None, None


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _provenance(url, retrieved):
    _require(re.fullmatch(r"https?://[^\s]+", url), "missing source URL")
    stamp = datetime.fromisoformat(retrieved)
    _require(stamp.tzinfo is not None, "retrieval timestamp needs a UTC offset")
    return stamp


def _historical_backfill(read, event_id, event, rows, winners):
    """Cross-check the Tour board and its independently published OWGR field."""
    directory = "raw/historical-field-strength"
    board = read(f"{directory}/{event_id}.json")
    _require(board is not None, "missing individual edition evidence")
    _require(board["id"] == event_id, "historical board edition ID mismatch")
    _require(not board["teams"] and not board["winningTeam"], "unsupported team format")
    _require("Official Money" in board["additionalDataHeaders"], "missing Official Money evidence")
    money_index = board["additionalDataHeaders"].index("Official Money")
    players = {"pgatour:" + p["player"]["id"].zfill(5): p for p in board["players"]}
    if len(players) != len(board["players"]) or players.keys() != rows.keys():
        raise ValueError("historical board entrants disagree")
    for pid, player in players.items():
        money = player["additionalData"][money_index].replace("$", "").replace(",", "")
        _require(float(money) == rows[pid]["money"], "historical board money disagrees")
        _require(player["position"] == rows[pid]["pos"], "historical board positions disagree")
    winner = "pgatour:" + board["winner"]["id"].zfill(5)
    _require({winner} == winners, "historical winner disagrees")

    editions = read("manual/historical_field_strength_2018_2026.csv")
    members = read("manual/historical_field_members_2018_2026.csv")
    if editions is None or members is None:
        raise ValueError("missing independent OWGR field crosswalk")
    editions = editions.loc[editions["event_id"].eq(event_id)]
    _require(len(editions) == 1, "missing or duplicate OWGR edition crosswalk")
    ref = editions.iloc[0]
    _require(ref.year == str(event["year"]), "OWGR edition season differs from schedule")
    _require(ref.start_date == event["start_date"].date().isoformat(), "OWGR dates disagree")
    _require(int(ref.field_size) == len(rows), "OWGR edition field size mismatch")
    _require(re.fullmatch(r"[0-9]+", ref.owgr_event_id), "invalid OWGR edition ID")
    published = read(f"{directory}/owgr-event-{ref.owgr_event_id}.json", raw=True)
    _require(published and published["event_id"] == event_id, "missing or wrong OWGR edition")
    _require(str(published["owgr_id"]) == ref.owgr_event_id, "published OWGR edition ID mismatch")
    _require(published["url"] == ref.official_rating_url, "published OWGR edition URL mismatch")
    field = members.loc[members["event_id"].eq(event_id)].set_index("player_id")
    world = {str(p["owgr_id"]): p for p in published["results"]}
    _require(set(field.index) == rows.keys(), "OWGR field crosswalk Tour entrants disagree")
    _require(set(field["owgr_event_player_id"]) == world.keys(), "published OWGR entrants disagree")
    unique = field.index.is_unique and field["owgr_event_player_id"].is_unique
    _require(unique and len(world) == len(published["results"]), "duplicate OWGR field entrant")
    for pid, pos, owgr in field[["finish", "owgr_event_player_id"]].itertuples():
        result = world[owgr]
        if FINISH.fullmatch(pos):
            matches = result["position"] == int(pos.lstrip("T"))
        else:
            statuses = {"CUT", "MC"} if pos in {"CUT", "MC", "MISSED CUT", "MDF"} else {"WD", "DQ"}
            matches = result["position"] is None and result["status"] in statuses
        _require(pos == rows[pid]["pos"] and matches, "published OWGR field positions disagree")
    return {winner} if players[winner]["player"]["amateur"] is True else set()


def _check_competition_positions(rows):
    ranks = {}
    for row in rows.values():
        pos = row["pos"]
        if FINISH.fullmatch(pos):
            ranks.setdefault(int(pos.lstrip("T")), []).append(pos)
    expected = 1
    for rank, positions in sorted(ranks.items()):
        _require(rank == expected, "impossible finish position for complete board")
        _require(
            len(positions) == 1 or all(pos.startswith("T") for pos in positions),
            "contradictory outright finish positions",
        )
        expected += len(positions)


def _verify_backfill(read, event_id, event, payload, stamp):
    version = payload["version"]
    _require(type(version) is int and version == 2, "unsupported envelope version")
    _require(payload["status"] == "verified", "payout status is unverified")
    if payload["id"] != event_id or not re.fullmatch(r"R[0-9]{7}", event_id):
        raise ValueError("edition ID mismatch")
    if not event or event["status"] != "COMPLETED":
        raise ValueError("missing or incomplete schedule edition")
    year, start, end = (event[k] for k in ("year", "start_date", "end_date"))
    _require(str(year) == event_id[1:5], "edition season mismatch")
    if pd.isna(start) or pd.isna(end) or start > end or end.date() > stamp.date():
        raise ValueError("invalid completed schedule dates")
    purse = event["purse"]
    _require(np.isfinite(purse) and purse > 0, "missing or invalid positive schedule purse")

    rows = {}
    for row in payload["rows"]:
        pid, name, pos, money = (row[k] for k in ("player_id", "name", "pos", "money"))
        if not isinstance(pid, str) or not PLAYER_ID.fullmatch(pid) or pid == "pgatour:00000":
            raise ValueError("invalid canonical player ID")
        _require(pid not in rows, "duplicate player ID")
        _require(isinstance(name, str) and name.strip(), "missing player name")
        if not isinstance(pos, str) or not (FINISH.fullmatch(pos) or pos in NON_FINISHES):
            raise ValueError("invalid finish position")
        if type(money) not in (int, float) or not np.isfinite(float(money)) or money < 0:
            raise ValueError("money must be finite, nonnegative numeric USD")
        rows[pid] = dict(player_id=pid, name=name, pos=pos, money=money)
    winners = {pid for pid, row in rows.items() if row["pos"] in {"1", "T1"}}
    _require(winners, "missing winner position")

    facts = read(f"raw/payout-investigation/{event_id}.json")
    amateur = set()
    if facts is None:
        amateur = _historical_backfill(read, event_id, event, rows, winners)
    else:
        tour, board = facts["tournament"], facts["leaderboard"]
        _require(board["tournamentId"] == event_id, "documented edition ID mismatch")
        _require(str(tour["seasonYear"]) == str(year), "documented edition season mismatch")
        if tour["formatType"] != "STROKE_PLAY" or board["formatType"] != "STROKE_PLAY":
            raise ValueError("unsupported edition format")
        completed = tour["tournamentStatus"] == board["tournamentStatus"] == "COMPLETED"
        _require(completed and tour["roundStatus"] == "OFFICIAL", "edition status is incomplete")
        dates = _span(start.year, tour["displayDate"])
        _require(dates == (start.date(), end.date()), "documented edition dates disagree")
        _check_competition_positions(rows)
    entry = read(f"raw/entry-archive/{event_id}.json")
    _require(entry and entry["id"] == event_id, "missing or mismatched starter field edition")
    starters = {"pgatour:" + pid.zfill(5) for pid in entry["started"]}
    if len(starters) != len(entry["started"]) or not starters <= rows.keys():
        raise ValueError("starter field entrants disagree")
    extra = rows.keys() - starters
    if extra and facts is None:
        listed = {"pgatour:" + pid.zfill(5) for pid in entry["listed"]}
        for pid in listed & extra:
            if rows[pid]["pos"] in {"W/D", "WD", "DQ"} and rows[pid]["money"] == 0:
                extra.remove(pid)
    _require(not extra, "payout board and starter field entrants disagree")

    repair = pd.DataFrame(rows.values()).assign(year=year, event_id=event_id)
    total = repair["money"].astype(float).sum()
    _require(np.isfinite(total * 100) and total > 0, "invalid paid total")
    return repair, winners, amateur, total


def _backfill_audit(read, event, url, repair, winners, zero_evidence, total):
    cent_sources = []
    for path in (EDITIONS, BACKFILL_EDITIONS):
        editions = read(path)
        if editions is None:
            continue
        found = editions.loc[editions["event_id"].eq(event["event_id"])]
        if found.empty:
            continue
        _require(len(found) == 1, "duplicate documented paid-total edition")
        ref = found.iloc[0]
        _require(ref.year == str(event["year"]), "documented paid-total season disagrees")
        source = ref.source_url
        _require(source != url, "paid-total evidence must be independent")
        if path == BACKFILL_EDITIONS:
            dates = (event["start_date"].date().isoformat(), event["end_date"].date().isoformat())
            _require(
                (ref.start_date, ref.end_date) == dates, "documented paid-total dates disagree"
            )
            _provenance(source, ref.retrieved_at)
            source += f" retrieved {ref.retrieved_at}"
        else:
            _require(re.fullmatch(r"https?://[^\s]+", source), "missing paid-total source URL")
        has_winners = pd.notna(ref.winner_ids)
        if has_winners and set(ref.winner_ids.split("|")) != winners:
            raise ValueError(f"documented winners disagree in {path} ({source})")
        if pd.notna(ref.official_total):
            documented = float(ref.official_total)
            _require(
                np.isfinite(documented * 100) and documented > 0, "invalid documented paid total"
            )
            official = repair.rename(columns={"money": "official_usd"}).assign(evidence=url)
            audit = audit_payouts(official, documented)
            if not audit.ok:
                raise ValueError(
                    f"documented paid total in {path} ({source}) does not reconcile to the cent "
                    f"(board {audit.paid_usd:.2f}, documented {audit.documented_usd:.2f})"
                )
            cent_sources.append(source)
            if has_winners:
                zero_evidence = zero_evidence | winners
    zero_winners = winners & set(repair.loc[repair["money"].eq(0), "player_id"])
    _require(zero_winners <= zero_evidence, "zero-paid winner lacks documented corroboration")
    if cent_sources:
        return f"cent reconciliation ({', '.join(cent_sources)})", True
    ratio = total / event["purse"]
    if not RECONCILED[0] <= ratio <= RECONCILED[1]:
        raise ValueError(f"paid/purse ratio {ratio:.2%} outside 97–103%")
    return f"advertised purse reconciliation ({ratio:.2%}, allowed 97–103%)", False


def _backfills(src, schedules, reviewed, editions):
    pattern = "raw/payout-backfill/*.json"
    files = src.glob(pattern)
    if not files:
        src.cover("file", pattern, "missing", detail="no verified payout envelopes")
    events = schedules.set_index("event_id", drop=False).to_dict("index")
    csv = cache(src.csv)
    for rel in files:
        event_id = Path(rel).stem
        trace = []

        def read(path, *, raw=False, trace=trace):
            trace.append(path)
            if path == EDITIONS:
                return editions
            if path.endswith(".csv"):
                return csv(path)
            if raw:
                data = src.read(path)
                return json.loads(data) if data is not None else None
            return src.json(path)

        status, repair = "rejected", None
        try:
            envelope = read(rel, raw=True)
            url, timestamp = envelope["url"], envelope["downloaded"]
            trace.append(f"{url} retrieved {timestamp}")
            if event_id in reviewed:
                status, reason = "superseded", "reviewed board retained"
            else:
                event = events.get(event_id)
                if event is not None:
                    trace.append(event["source"])
                repair, winners, amateur, total = _verify_backfill(
                    read, event_id, event, envelope["data"], _provenance(url, timestamp)
                )
                reason, cent_reconciled = _backfill_audit(
                    read, event, url, repair, winners, amateur, total
                )
                status = "accepted"
        except (AttributeError, IndexError, KeyError, OverflowError, TypeError, ValueError) as exc:
            reason = f"invalid payout or edition evidence: {exc}"
        detail = " | ".join((reason, *trace))
        count = len(repair) if status == "accepted" else 0
        disposition = src.cover("payout_backfill", rel, status, count, detail)
        if status == "accepted":
            yield event_id, repair, disposition, cent_reconciled


def _archive_disposition(prior, repair, start, identity):
    if prior is None or not prior["check_status"].eq(AUDITED).all():
        return None
    ids = prior["player_id"].copy()
    missing = ids.isna()
    ids.loc[missing] = prior.loc[missing, "name"].map(
        lambda name: identity.resolve("payouts", name, start, start, record=False)[0]
    )
    complete = not ids.isna().any() and ids.is_unique and set(repair["player_id"]) <= set(ids)
    valid_money = np.isfinite(prior["money"]).all() and prior["money"].ge(0).all()
    if not complete or not valid_money:
        return None
    old = set(zip(ids, prior["pos"], prior["money"], strict=True))
    new = set(repair[["player_id", "pos", "money"]].itertuples(index=False, name=None))
    same_season = prior["year"].eq(repair["year"].iat[0]).all()
    return "superseded" if old == new and same_season else "conflict"


def _payouts(src, db, boards, editions, corrections, schedules, players, identity) -> pd.DataFrame:
    """Select complete repairs where needed, preserving reviewed and sound archive boards."""
    frames, covered = [], set()
    reviewed = set(boards["event_id"]) if boards is not None else set()
    starts = schedules.set_index("event_id")["start_date"]
    archive = db["pga_archive.tournament_results"]
    if archive is not None:
        archive = archive.assign(source="archive", resolution=None)
        archive.loc[archive["player_id"].notna(), "resolution"] = "source_id"
        for c in (corrections if corrections is not None else pd.DataFrame()).itertuples():
            hit = (
                archive["event_id"].eq(c.event_id)
                & archive["name"].eq(c.archive_name)
                & archive["pos"].eq(c.archive_finish)
            )
            if hit.sum() != 1:
                raise ValueError(
                    f"The field correction for {c.archive_name} ({c.archive_finish}) at "
                    f"{c.event_id} matches {hit.sum()} archive rows, not one"
                )
            finish = c.finish if isinstance(c.finish, str) else c.archive_finish
            archive.loc[hit, ["player_id", "pos", "resolution"]] = [
                c.player_id,
                finish,
                "field_correction",
            ]
        covered |= set(archive["event_id"])
        archive_groups = archive.groupby("event_id")
    repairs = set()
    backfills = (
        _backfills(src, schedules, reviewed, editions)
        if src.required is None
        else _archived_backfills(src, schedules, reviewed, archive, identity)
    )
    for event_id, repair, disposition, cent_reconciled in backfills:
        prior = archive_groups.get_group(event_id) if event_id in covered else None
        status = None
        if src.required is None:
            status = _archive_disposition(prior, repair, starts[event_id], identity)
        if status:
            disposition["status"] = status
            disposition["detail"] += " | complete audited archive retained"
            if status == "superseded" and cent_reconciled:
                src.cover(
                    ARCHIVE_VERIFICATION, event_id, "verified", len(repair), disposition["detail"]
                )
        else:
            repairs.add(event_id)
            source = BACKFILL_SOURCE if src.required is None else "archive"
            frames.append(repair.assign(source=source, resolution="source_id"))
    if archive is not None:
        audited = archive["check_status"].eq(AUDITED)
        frames.append(archive.loc[audited & ~archive["event_id"].isin(reviewed | repairs)])
    covered |= reviewed | repairs
    if boards is not None:
        frames.append(boards.assign(source="reviewed board", resolution="source_id"))
    results, events = db["main.results"], db["main.events"]
    if results is not None and events is not None:
        results = results.merge(events, on="event_id").drop(columns="event_id")
        results = results.rename(columns={"source_event_id": "event_id", "season_label": "year"})
        results = results.loc[~results["event_id"].isin(covered)].merge(
            players[["player_id", "full_name"]].rename(columns={"full_name": "name"}),
            on="player_id",
            how="left",
        )
        frames.append(results.assign(source="results", resolution="source_id"))
    frames = [f[COLUMNS["payouts"]] for f in frames if not f.empty]
    if not frames:
        return _frame(None, "payouts")
    payouts = pd.concat(frames, ignore_index=True)
    for i in payouts.index[payouts["player_id"].isna()]:
        year, event_id = int(payouts.at[i, "year"]), payouts.at[i, "event_id"]
        start = starts.get(event_id, pd.NaT)
        # Undated by a schedule, a row is dated by its whole season.
        span = (start, start) if pd.notna(start) else (f"{year}-01-01", f"{year}-12-31")
        player_id, how = identity.resolve(
            "payouts", payouts.at[i, "name"], *map(pd.Timestamp, span)
        )
        payouts.loc[i, ["player_id", "resolution"]] = [player_id, how]
    payouts = payouts.sort_values(["year", "event_id"], kind="stable")
    return payouts.reset_index(drop=True)


def _archived_backfills(src, schedules, reviewed, archive, identity):
    """Retain the original archive board when it passes the historical payout audit."""
    from fantasygolf.baseline_features import _audit_board

    calendar = schedules.set_index("event_id")
    prior = dict(tuple(archive.loc[archive["check_status"].eq(AUDITED)].groupby("event_id")))
    for rel in src.glob("raw/payout-backfill/*.json"):
        data = src.json(rel)
        event = Path(rel).stem
        if event in reviewed or event not in calendar.index or data.get("status") != "verified":
            continue
        e = calendar.loc[event]
        board = prior.get(event)
        if board is not None:
            ids = board["name"].map(
                lambda name, start=e.start_date: identity.resolve(
                    "payouts", name, start, start, record=False
                )[0]
            )
            board = board.assign(player_id=board["player_id"].fillna(ids))
            if not _audit_board(board, None, e.year, e.purse, False)[0]:
                continue
        if data["id"] != event or data["version"] != 2:
            raise ValueError(f"archive payout recording does not match {rel}")
        repair = pd.DataFrame(data["rows"]).assign(event_id=event, year=e.year)
        yield event, repair, src.cover("archive payout", rel, "retained", len(repair)), False


def _identity_evidence(xref, overrides, corrections) -> pd.DataFrame:
    """Every identity link the inputs hold: directory cross-references, overrides, corrections."""
    frames = []
    if xref is not None:
        frames.append(xref.assign(evidence="xref"))
    if overrides is not None:
        frames.append(overrides.assign(evidence="override"))
    if corrections is not None:
        frames.append(
            corrections.rename(columns={"archive_name": "name", "source": "evidence_url"})[
                ["name", "player_id", "event_id", "evidence_url"]
            ].assign(evidence="field_correction")
        )
    frames = [f.reindex(columns=COLUMNS["identity"]) for f in frames if not f.empty]
    frame = pd.concat(frames, ignore_index=True) if frames else None
    return _frame(frame, "identity", dates=["effective_from", "effective_to"])


def _archive_links(src, path, identity, *, feeder=None):
    rows = src.csv(path)
    if path == CARDS:
        rows = _frame(rows.assign(class_rank=np.nan), "graduates", numbers=["season"])
    else:
        rows = rows.rename(columns={"known_by": "known_on"})
        rows = rows.astype({"class_year": int, "rank": int})
    rows["known_on"] = rows["known_on"].map(pd.Timestamp)
    if rows["known_on"].isna().any():
        raise ValueError(f"{path} lacks a required evidence date")
    if path == CLASSES:
        for tour in ("korn-ferry-tour", "americas"):
            for player in src.json(f"raw/developmental/{tour}-players.json") or []:
                ids = identity.directory.setdefault(name_key(player["name"]), set())
                ids.add("pgatour:" + str(player["id"]).zfill(5))
        observations = {}
        names = feeder.assign(known_on=pd.to_datetime(feeder["known_on"], utc=True))
        for player, name, stamp in names.sort_values("known_on", kind="stable")[
            ["player_id", "name", "known_on"]
        ].itertuples(index=False):
            observations.setdefault(name_key(name), {}).setdefault(player, stamp)
        linked = []
        for name, stamp in rows[["name", "known_on"]].itertuples(index=False):
            cutoff = pd.to_datetime(stamp, utc=True)
            timely = {
                player
                for player, seen in observations.get(name_key(name), {}).items()
                if seen <= cutoff
            }
            linked.append(identity.resolve(path, name, stamp, stamp, additional_ids=timely)[0])
        rows["player_id"] = linked
    known = set().union(*identity.directory.values())
    broken = sorted(set(rows["player_id"].dropna()) - known)
    if broken and path != CLASSES:
        raise ValueError(f"{path} links to unknown player IDs: {', '.join(broken)}")
    if path == CARDS and rows["player_id"].isna().any():
        raise ValueError(f"{path} requires a player ID for every award")
    return rows


def _developmental(src) -> pd.DataFrame:
    """Results of completed Korn Ferry Tour events whose cached board names a verified winner."""
    schedules = src.glob("raw/developmental/schedule-[0-9][0-9][0-9][0-9].json")
    if not schedules:
        src.cover("file", "raw/developmental/schedule-<year>.json", "missing", detail="none")
    if src.required is not None:
        schedules += src.glob("raw/analytics-schedules/*.json")
        schedules += src.glob("raw/pgatour-public/[0-9][0-9][0-9][0-9]/schedule.json")
    events = {}
    for rel in schedules:
        for e in src.json(rel):
            qschool = QSCHOOL.search(e["name"])
            final = f"raw/developmental/{e['tournamentId']}.json"
            pga = src.required is not None and e["tournamentId"].startswith("R") and qschool
            if not rel.startswith("raw/developmental/") and (not pga or final not in src.required):
                continue
            if e.get("status") != "COMPLETED" or not (e["tournamentId"].startswith("H") or pga):
                continue
            events[e["tournamentId"]] = {
                "id": e["tournamentId"],
                "name": e["name"],
                "known_on": _span(e["year"], e["displayDate"])[1],
                "route": "pga_qschool" if pga else ("kft_qschool" if qschool else "kft"),
                "champions": [p["playerId"] for p in e.get("champions") or []],
            }
    if src.required is not None:
        orphaned = {rel for rel in src.required if FEEDER_BOARD.fullmatch(rel)} - {
            f"raw/developmental/{event_id}.json" for event_id in events
        }
        if orphaned:
            raise ValueError(
                f"missing archive feeder calendar entries for {', '.join(sorted(orphaned))}"
            )
    rows = []
    closes = {}
    for event_id, event in sorted(events.items()):
        rel = f"raw/developmental/{event_id}.json"
        record = src.json(rel, envelope=src.required is not None)
        if record is None:
            if src.required is not None:
                raise ValueError(f"missing required archive source {rel}")
            continue
        board = record
        if src.required is not None:
            board = record["data"]
            capture = pd.Timestamp(_provenance(record["url"], record["downloaded"]))
            end = pd.Timestamp(event["known_on"])
            _require(pd.notna(end), f"missing archive feeder close date for {rel}")
            closes[event_id] = end
            if rel in src.retrospective_closes:
                _require(
                    capture.year > end.year and src.hashes[rel] == src.retrospective_closes[rel],
                    f"retrospective close requires the declared later-year recording for {rel}",
                )
                src.cover(
                    "archive feeder timing", rel, "assumed close", detail=end.date().isoformat()
                )
            elif capture.date() >= end.date():
                event["known_on"] = capture
        results, reason = _event_results(event, board)
        src.files[rel].update(rows=len(results), detail=None if results else reason)
        rows.extend(results)
    data = pd.DataFrame(rows) if rows else None
    if src.required is None:
        return _frame(data, "developmental", dates=["known_on"])
    results = _frame(data, "developmental", timestamps=["known_on"])
    return results.assign(closed_on=pd.to_datetime(results["event_id"].map(closes)))


def _event_results(event, board) -> tuple[list[dict], str]:
    """One row per scored finisher of a verified board, or none and the reason."""
    if board.get("id") != event["id"]:
        return [], f"the board is for {board.get('id')}"
    players = board.get("players", [])
    winners = {p["id"] for p in players if str(p["position"]) in {"1", "T1"}}
    if (
        len(players) < 20
        or not winners
        or (event["champions"] and not winners & set(event["champions"]))
    ):
        return [], "missing or unverified leaderboard"
    finishers, scores = [], []
    for p in players:
        rounds = [
            int(x) if str(x).isdigit() and 45 <= int(x) <= 110 else np.nan for x in p["rounds"]
        ]
        if all(pd.isna(rounds)):
            continue
        place = re.fullmatch(r"T?(\d+)", str(p["position"]))
        scores.append(rounds)
        finishers.append(
            {
                "event_id": event["id"],
                "event_name": event["name"],
                "known_on": event["known_on"],
                "route": event["route"],
                "player_id": "pgatour:" + str(p["id"]).zfill(5),
                "name": p["name"],
                "pos": str(p["position"]),
                "finish": int(place[1]) if place else np.nan,
            }
        )
    if len(finishers) < 20 or len({p["player_id"] for p in finishers}) != len(finishers):
        return [], "insufficient scores or duplicate ids"
    scores = pd.DataFrame(scores, dtype=float)
    relative = scores.mean(axis=0) - scores
    for i, p in enumerate(finishers):
        p.update(
            rounds=int(scores.iloc[i].count()),
            relative_strokes=float(relative.iloc[i].sum()),
            field=len(finishers),
        )
    return finishers, "usable"


def _groups(src, identity, decision: pd.Timestamp) -> pd.DataFrame:
    """Entry-form candidates with the player each name means on the decision date."""
    if src.read(ENTRY_FORM) is None:
        return _frame(None, "groups")
    groups = read_groups(src.root / ENTRY_FORM)
    src.files[ENTRY_FORM]["rows"] = len(groups)
    resolved = [
        identity.resolve("entry form", name, decision, decision) for name in groups["entry_name"]
    ]
    groups["player_id"] = [player_id for player_id, _ in resolved]
    groups["resolution"] = [how for _, how in resolved]
    return groups[COLUMNS["groups"]]


def _write(out: Path, bundle: InputBundle) -> None:
    for kind in ("features", "labels"):
        (out / kind).mkdir(parents=True, exist_ok=True)
    bundle.inventory.to_csv(out / "inventory.csv", index=False)
    bundle.coverage.to_csv(out / "coverage.csv", index=False)
    bundle.groups.to_csv(out / "groups.csv", index=False)
    for kind, tables in (("features", bundle.features), ("labels", bundle.labels)):
        for name, frame in tables.items():
            frame.to_csv(out / kind / f"{name}.csv", index=False)
