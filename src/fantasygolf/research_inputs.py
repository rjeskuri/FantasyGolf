"""Portable baseline inputs: normalize an input root laid out like `data/` without changing it.

`load_inputs` opens the DuckDB read-only (never creating it), reads the manual CSVs, the entry
form and the cached pgatour.com JSON, and returns an `InputBundle`: feature sources, realized
labels, the entry-form groups, a coverage report naming every missing table, file or identity,
and an inventory hashing every file it read. It writes only to an explicit output root outside
the input root. docs/design.md specifies the tables; docs/data-source.md their sources.

This module imports no local analytics code beyond the entry-form reader.
"""

import hashlib
import io
import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from fantasygolf.entry_form import name_key, read_groups

DATABASE = "fantasygolf.duckdb"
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
SG = {"02567": "ott", "02568": "approach", "02569": "around_green", "02564": "putting"}
SG_TOTAL = "02675"
QSCHOOL = re.compile(r"q-school|qualifying (school|tournament)", re.I)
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


def load_inputs(
    input_root: Path,
    *,
    output_root: Path | None = None,
    decision_date: str | None = None,
    require_evidence_offsets: bool = False,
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
    db = _read_database(src)
    departures = src.csv(DEPARTURES)
    graduates = src.csv(GRADUATES)
    corrections = src.csv(CORRECTIONS)
    editions, boards = src.csv(EDITIONS), src.csv(BOARDS)
    overrides = src.csv(OVERRIDES)
    boards, purses = _reviewed_boards(src, editions, boards)
    schedules = _schedules(src, purses)
    players = _frame(db["main.players"], "players", dates=["birth_date"])
    identity = _Identity(players, overrides)
    payouts = _payouts(db, boards, corrections, schedules, players, identity)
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
    for (table, name), (rows, reasons) in identity.unresolved.items():
        src.cover("identity", name, "unresolved", rows, f"{table}: {'; '.join(sorted(reasons))}")
    bundle = InputBundle(
        features=features,
        labels=labels,
        groups=groups,
        coverage=pd.DataFrame(src.rows, columns=COLUMNS["coverage"]).astype({"rows": "Int64"}),
        inventory=pd.DataFrame(sorted(src.hashes.items()), columns=COLUMNS["inventory"]),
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

    def cover(self, kind, source, status, rows=None, detail=None) -> dict:
        row = {"kind": kind, "source": source, "status": status, "rows": rows, "detail": detail}
        self.rows.append(row)
        return row

    def read(self, rel: str) -> bytes | None:
        """The file's bytes, or None (with a `missing` coverage row) when it does not exist."""
        path = self.root / rel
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

    def json(self, rel: str):
        """The cached envelope's `data`, or None when the file is missing."""
        data = self.read(rel)
        if data is None:
            return None
        payload = json.loads(data)["data"]
        self.files[rel]["rows"] = len(payload) if isinstance(payload, list) else None
        return payload

    def glob(self, pattern: str) -> list[str]:
        return [p.relative_to(self.root).as_posix() for p in sorted(self.root.glob(pattern))]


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

    def resolve(self, table, name, start, end) -> tuple[str | None, str | None]:
        """The one player `name` can mean on a row spanning `start`..`end`, and how it was
        resolved; a name that has overrides resolves only inside one of their windows."""
        if not isinstance(name, str):
            return self._unresolved(table, "(no name)", "no name")
        key = name_key(name)
        windows = self.windows.get(key, [])
        ids = {pid for lo, hi, pid in windows if lo <= start and (pd.isna(hi) or end <= hi)}
        if len(ids) == 1:
            return ids.pop(), "override"
        if ids:
            return self._unresolved(table, name, "overrides disagree")
        if windows:
            return self._unresolved(table, name, "no identity override covers its date")
        ids = self.directory.get(key, set())
        if len(ids) == 1:
            return next(iter(ids)), "name_match"
        reason = f"{len(ids)} players share the name" if ids else "no player has the name"
        return self._unresolved(table, name, reason)

    def _unresolved(self, table, name, reason) -> tuple[None, None]:
        rows, reasons = self.unresolved.get((table, name), (0, set()))
        self.unresolved[(table, name)] = (rows + 1, reasons | {reason})
        return None, None


def _payouts(db, boards, corrections, schedules, players, identity) -> pd.DataFrame:
    """Audited archive rows, reviewed boards in place of the archive for their event, and
    main.results for events neither covers; ids filled only from dated evidence or a unique name."""
    frames, covered = [], set()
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
        audited = archive["check_status"].eq(AUDITED)
        if boards is not None:
            audited &= ~archive["event_id"].isin(boards["event_id"])
        frames.append(archive.loc[audited])
    if boards is not None:
        covered |= set(boards["event_id"])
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
    starts = schedules.set_index("event_id")["start_date"]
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


def _developmental(src) -> pd.DataFrame:
    """Results of completed Korn Ferry Tour events whose cached board names a verified winner."""
    schedules = src.glob("raw/developmental/schedule-[0-9][0-9][0-9][0-9].json")
    if not schedules:
        src.cover("file", "raw/developmental/schedule-<year>.json", "missing", detail="none")
    events = {}
    for rel in schedules:
        for e in src.json(rel):
            if e.get("status") != "COMPLETED" or not e["tournamentId"].startswith("H"):
                continue
            events[e["tournamentId"]] = {
                "id": e["tournamentId"],
                "name": e["name"],
                "known_on": _span(e["year"], e["displayDate"])[1],
                "route": "kft_qschool" if QSCHOOL.search(e["name"]) else "kft",
                "champions": [p["playerId"] for p in e.get("champions") or []],
            }
    rows = []
    for event_id, event in sorted(events.items()):
        rel = f"raw/developmental/{event_id}.json"
        board = src.json(rel)
        if board is None:
            continue
        results, reason = _event_results(event, board)
        src.files[rel].update(rows=len(results), detail=None if results else reason)
        rows.extend(results)
    return _frame(pd.DataFrame(rows) if rows else None, "developmental", dates=["known_on"])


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
