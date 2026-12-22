"""Dated access and purse evidence: a manifest-driven refresh into the snapshot store.

    python -m fantasygolf.sources.access refresh --manifest SOURCES.json \\
        --decision-at 2027-01-17T12:00:00-05:00 --output-root data/evidence

captures every manifest source (recorded responses offline, the rest from pgatour.com's public
pages), selects what was knowable at the cutoff through `fantasygolf.sources.snapshots`, freezes
that selection (provisionally, replaced by each run, until the cutoff has passed) and writes the
coverage and access reports. docs/design.md documents the evidence
contracts and docs/data-source.md the acquisition and the refresh.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import httpx

from fantasygolf.fetch import DEFAULT_USER_AGENT, is_retryable_status
from fantasygolf.sources.snapshots import (
    capture,
    freeze_provisional_selection,
    load_records,
    select_as_of,
)

PARSER_VERSION = "access/1"
KINDS = ("field", "leaderboard", "membership", "routes", "purse", "availability")
RECORDED_KINDS = ("routes", "availability")
# The page queries each kind reads. A live page keeps only these, so nothing else on the page
# (the visitor's IP address in `requestMetadata` above all) reaches the archive.
QUERIES = {
    "field": ("field",),
    "leaderboard": ("leaderboard",),
    "membership": ("priorityRankings",),
    "purse": ("schedule",),
}
# The first status that applies wins.
STATUSES = ("started", "excluded", "listed", "alternate", "possible")
COVERAGE_COLUMNS = [
    "decision_at",
    "source",
    "event",
    "tour",
    "kind",
    "disposition",
    "key",
    "url",
    "versions",
    "retrieved_at",
    "published_at",
    "availability",
    "http_status",
]
ACCESS_COLUMNS = ["decision_at", "event", "player", "status", "basis"]
NEXT_DATA = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)
DOLLARS = re.compile(r"\$?\s*(\d[\d,]*)(\.\d+)?")


class ManifestError(ValueError):
    """The manifest cannot be run as written."""


class ParseError(ValueError):
    """A response does not have the shape its kind expects."""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m fantasygolf.sources.access",
        description="Capture dated access and purse evidence and report it at a cutoff.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    refresh = commands.add_parser("refresh", help="capture the manifest's sources and report")
    refresh.add_argument("--manifest", type=Path, required=True, help="the sources JSON")
    refresh.add_argument(
        "--decision-at",
        type=_cutoff,
        required=True,
        help="the cutoff, ISO 8601 with a UTC offset, e.g. 2027-01-17T12:00:00-05:00",
    )
    refresh.add_argument("--output-root", type=Path, required=True, help="the evidence store")
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:  # a usage error (2) or --help (0), returned like any exit code
        return stop.code if isinstance(stop.code, int) else 2
    try:
        sources = load_manifest(args.manifest)
    except ManifestError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return run_refresh(sources, args.decision_at, args.output_root)


def load_manifest(path: Path) -> list[dict]:
    """The manifest's sources, each with its evidence `key` and its recorded `responses` (None for
    a live source). Everything is checked before anything is captured."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ManifestError(f"{path}: {error}") from error
    entries = document.get("sources") if isinstance(document, dict) else None
    if not isinstance(entries, list):
        raise ManifestError(f'{path}: needs a "sources" list')
    sources, names, keys = [], set(), set()
    for entry in entries:
        name = entry.get("source") if isinstance(entry, dict) else None
        try:
            _check_source(entry, names)
            key = _key(entry)
            if (key, entry["url"]) in keys:
                raise ManifestError(f"another source has key {key} and the same url")
            replay = entry.get("replay")
            responses = None
            if replay is not None:
                responses = [_recorded(response, Path(path).parent) for response in replay]
        except ManifestError as error:
            raise ManifestError(f"{path}: source {name!r}: {error}") from error
        names.add(name)
        keys.add((key, entry["url"]))
        sources.append({**entry, "key": key, "responses": responses})
    return sources


def run_refresh(sources: list[dict], decision_at: str, root: Path) -> int:
    """Capture, select at the cutoff, freeze and report; 0 unless the cutoff has passed and its
    frozen selection differs from what the store now holds for it. Until the cutoff passes, the
    frozen selection is provisional and each run replaces it."""
    cutoff = _instant(decision_at, "decision_at")
    root = Path(root)
    pages = _Pages()
    try:
        for entry in sources:
            responses = entry["responses"]
            if responses is None:
                responses = [pages.get(entry["url"], entry["kind"])]
            for response in responses:
                capture(root, _record(entry, response))
    finally:
        pages.close()

    # Serialize selection and report publication for refreshes sharing this store.
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _report_refresh(sources, decision_at, cutoff, root)


def _report_refresh(sources: list[dict], decision_at: str, cutoff: datetime, root: Path) -> int:
    records = load_records(root)
    selected = select_as_of(records, decision_at)
    # Only what was knowable at the cutoff: later captures never change a frozen selection.
    knowable = selected[selected["state"] != "unobserved"]
    provisional = cutoff > datetime.now(UTC)
    try:
        frozen = freeze_provisional_selection(root, decision_at, knowable)
    except FileExistsError:
        print(
            f"error: {decision_at} has passed and a different selection for it is already "
            f"frozen under {root / 'manifests'}; evidence captured since would change it. "
            "Refresh with a later --decision-at.",
            file=sys.stderr,
        )
        return 1
    coverage_path = root / "coverage" / f"{frozen.stem}.csv"
    access_path = root / "access" / f"{frozen.stem}.csv"
    if not provisional and coverage_path.is_file() and access_path.is_file():
        print(f"{decision_at}: retained {frozen} and its reports")
        return 0
    decision_at = json.loads(frozen.read_text(encoding="utf-8"))["decision_at"]
    by_hash = {record["hash"]: record for record in records}
    names = {(entry["key"], entry["url"]): entry["source"] for entry in sources}
    coverage = _coverage(sources, records, knowable, by_hash, decision_at)
    access = _access(knowable.to_dict("records"), by_hash, names, decision_at)
    _write_csv(coverage_path, COVERAGE_COLUMNS, coverage, provisional)
    _write_csv(access_path, ACCESS_COLUMNS, access, provisional)
    counts = Counter(row["disposition"] for row in coverage)
    print(f"{decision_at}: {len(sources)} sources, {len(access)} access rows, frozen {frozen}")
    print("  " + ", ".join(f"{name} {count}" for name, count in sorted(counts.items())))
    return 0


def _cutoff(text: str) -> str:
    try:
        moment = datetime.fromisoformat(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not an ISO 8601 timestamp: {text!r}") from error
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError(
            f"{text!r} has no UTC offset; give one, e.g. 2027-01-17T12:00:00-05:00"
        )
    return text


def _check_source(entry, names: set) -> None:
    if not isinstance(entry, dict):
        raise ManifestError("each source is an object")
    name, kind = entry.get("source"), entry.get("kind")
    if not isinstance(name, str) or not name or name in names:
        raise ManifestError('"source" must be a unique, non-empty name')
    if kind not in KINDS:
        raise ManifestError(f'"kind" must be one of {", ".join(KINDS)}')
    if not isinstance(entry.get("url"), str):
        raise ManifestError('"url" is required')
    needed = "tour" if kind == "membership" else "event"
    if kind != "availability" and (not isinstance(entry.get(needed), str) or not entry[needed]):
        raise ManifestError(f'a {kind} source needs "{needed}"')
    if "year" in entry and not isinstance(entry["year"], int):
        raise ManifestError('"year" must be an integer')
    replay = entry.get("replay")
    if replay is not None and not isinstance(replay, list):
        raise ManifestError('"replay" must be a list')
    if kind in RECORDED_KINDS and replay is None:
        raise ManifestError(f"{kind} is documented by hand: give a replay list")


def _recorded(response, folder: Path) -> dict:
    """One recorded response, its body read from `file` (relative to the manifest) if given."""
    if not isinstance(response, dict):
        raise ManifestError("each replay entry is an object")
    for name in ("retrieved_at", "published_at"):
        if name == "retrieved_at" or response.get(name) is not None:
            _instant(response.get(name), name)
    verified = response.get("publication_verified", False)
    if not isinstance(verified, bool):
        raise ManifestError("publication_verified must be a boolean")
    if verified and response.get("published_at") is None:
        raise ManifestError("publication_verified needs a published_at")
    status = response.get("status", 200)
    if not isinstance(status, int):
        raise ManifestError('"status" must be an integer')
    body = response.get("body")
    if "file" in response:
        try:
            body = json.loads((folder / response["file"]).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ManifestError(f"replay file {response['file']}: {error}") from error
    return {
        "retrieved_at": response["retrieved_at"],
        "status": status,
        "body": body,
        "published_at": response.get("published_at"),
        "publication_verified": verified,
    }


def _instant(text, name: str) -> datetime:
    try:
        moment = datetime.fromisoformat(text)
    except (TypeError, ValueError) as error:
        raise ManifestError(f"{name}: not an ISO 8601 timestamp: {text!r}") from error
    if moment.tzinfo is None:
        raise ManifestError(f"{name}: timestamp needs a UTC offset: {text!r}")
    return moment


def _key(entry: dict) -> str:
    """The source's key; valid availability notices add their identity at capture."""
    if entry["kind"] == "availability":
        return "availability"
    if entry["kind"] == "membership":
        return f"tour:{entry['tour']}/membership"
    return f"{entry['event']}/{entry['kind']}"


def _record(entry: dict, response: dict) -> dict:
    status, body = response["status"], response["body"]
    kind, key = entry["kind"], entry["key"]
    effective_from, normalized = None, None
    state, value = "unavailable", None
    if status is not None and 200 <= status < 300 and body is not None:
        try:
            if kind == "availability":
                notice = _availability_notice(_unwrap(body))
                player, reported_kind = notice["player_id"], notice["kind"]
                moment = _instant(notice["effective_from"], "effective_from")
                instant = moment.astimezone(UTC).isoformat()
                key = f"{key}/{player}/{reported_kind}/{instant}"
                replay_kind = "return" if reported_kind == "return" else "injury"
                value = {"player_id": player, "kind": replay_kind}
                effective_from = notice["effective_from"]
                state, normalized = "observed", notice
            else:
                state, value = PARSERS[kind](_unwrap(body), entry)
                normalized = value
        except (AttributeError, KeyError, TypeError, ValueError):
            state, value = "unavailable", None
    stored = {"status": status, "body": normalized if kind in RECORDED_KINDS else body}
    if response.get("error"):
        stored["error"] = response["error"]
    return {
        "key": key,
        "source_url": entry["url"],
        "request": {"method": "GET", "url": entry["url"]},
        "response": stored,
        "value": value,
        "state": state,
        "published_at": response.get("published_at"),
        "publication_verified": bool(response.get("publication_verified")),
        "retrieved_at": response["retrieved_at"],
        "effective_from": effective_from,
        "effective_to": None,
        "parser_version": "access/2" if kind in RECORDED_KINDS else PARSER_VERSION,
    }


def _unwrap(body):
    """A local cache file of the earlier collectors, `{"url", "downloaded", "data"}`, holds its
    parsed page under `data`; anything else is the body itself."""
    if isinstance(body, dict) and {"url", "downloaded", "data"} <= set(body):
        return body["data"]
    return body


def _page(body, query: str, accept):
    """The data of the page query `query` that `accept` takes (None if there is none), or the body
    itself when it is not a dehydrated page."""
    if not (isinstance(body, dict) and isinstance(body.get("queries"), list)):
        return body
    for item in body["queries"]:
        key = item.get("queryKey") or [None]
        data = (item.get("state") or {}).get("data")
        if key[0] == query and data is not None and accept(data):
            return data
    return None


def _field(body, entry: dict) -> tuple[str, dict | None]:
    """The published field and alternates: commitments, never starts."""
    event = entry["event"]
    data = _page(body, "field", lambda d: d.get("id") == event)
    if data is None:
        return "absent", None
    if data.get("id") != event:
        raise ParseError(f"a field for {data.get('id')!r}, not {event}")
    if "listed" in data:  # the entry archive's parsed form
        listed, alternates = data["listed"], data.get("alternates") or []
    else:
        listed = [p.get("id") for p in data.get("players") or []]
        alternates = [p.get("id") for p in data.get("alternates") or []]
    value = {"listed": _ids(listed), "alternates": _ids(alternates)}
    if not (value["listed"] or value["alternates"]):
        return "absent", None
    return "observed", value


def _leaderboard(body, entry: dict) -> tuple[str, dict | None]:
    """The players a leaderboard proves started: an outcome."""
    event = entry["event"]
    data = _page(body, "leaderboard", lambda d: d.get("tournamentId") == event)
    if data is None:
        return "absent", None
    if "started" in data:  # the entry archive's parsed form
        if data.get("id") != event:
            raise ParseError(f"starts for {data.get('id')!r}, not {event}")
        started = data["started"]
    else:
        if data.get("tournamentId") != event:
            raise ParseError(f"a leaderboard for {data.get('tournamentId')!r}, not {event}")
        started = [
            p.get("id")
            for p in data.get("players") or []
            if p.get("kind") == "player" and _started(p.get("scoringData") or {})
        ]
    started = _ids(started)
    return ("observed", {"started": started}) if started else ("absent", None)


def _started(scoring: dict) -> bool:
    """A round-one score, a finishing position or a missed cut proves a start; WD alone does not."""
    rounds = scoring.get("rounds") or []
    first = str((rounds[0] or {}).get("display") or "") if rounds else ""
    position = str(scoring.get("position") or "")
    return (
        (first.isdigit() and 45 <= int(first) <= 120)
        or position.removeprefix("T").isdigit()
        or position in ("CUT", "MC")
    )


def _membership(body, entry: dict) -> tuple[str, dict | None]:
    """A tour's priority ranking, categories in order; another tour or year is not evidence."""
    tour, year = entry["tour"], entry.get("year")
    data = _page(body, "priorityRankings", lambda d: d.get("tourCode") == tour)
    if data is None or data.get("tourCode", tour) != tour:
        return "absent", None
    if year is not None and data.get("year") != year:
        return "absent", None
    categories = [
        {
            "name": category.get("displayName"),
            "players": _ids(p.get("playerId") for p in category.get("players") or []),
        }
        for category in data["categories"]
    ]
    if not any(category["players"] for category in categories):
        return "absent", None
    return "observed", {"year": data.get("year"), "categories": categories}


def _routes(body, entry: dict) -> tuple[str, dict]:
    """An event's documented qualification routes and hard exclusions."""
    value = {"routes": [], "exclusions": []}
    for group, rules in value.items():
        claims = body.get(group, [])
        if not isinstance(claims, list):
            raise ParseError(f"{group} must be a list")
        for claim in claims:
            rule = claim["rule"]
            if not isinstance(rule, str) or not rule.strip():
                raise ParseError("a qualification claim needs a rule")
            membership = claim.get("membership")
            if membership is not None:
                if group != "routes" or not isinstance(membership, str) or not membership.strip():
                    raise ParseError("only qualification routes can name a tour code")
                rules.append({"rule": rule.strip(), "membership": membership.strip()})
                continue
            players = claim["players"]
            if not isinstance(players, list) or any(
                type(player) not in (str, int) or not str(player).strip() for player in players
            ):
                raise ParseError("a qualification claim needs player IDs or a tour code")
            rules.append({"rule": rule.strip(), "players": _ids(players)})
    if not any(value.values()):
        raise ParseError("no qualification rules documented")
    return "observed", value


def _availability_notice(body) -> dict:
    """Keep the public notice's player, reported status and effective time only."""
    player, kind, effective_from = body["player_id"], body["kind"], body["effective_from"]
    if not re.fullmatch(r"[0-9]+", str(player)) or kind not in ("injury", "withdrawal", "return"):
        raise ParseError("an availability notice needs a PGA TOUR player ID and a recognized kind")
    return {"player_id": str(player).zfill(5), "kind": kind, "effective_from": effective_from}


def _purse(body, entry: dict) -> tuple[str, int | None]:
    """The purse in whole dollars; unpublished ($0, null, missing from the schedule) is absent."""
    event = entry["event"]

    def lists(d):
        return any(t.get("tournamentId") == event for t in d.get("tournaments") or [])

    data = _page(body, "schedule", lists)
    if isinstance(data, dict) and "tournaments" in data:
        data = data["tournaments"]
    if isinstance(data, list):  # a schedule, live or cached: one entry per tournament
        data = next((t for t in data if t.get("tournamentId") == event), None)
    if data is None:
        return "absent", None
    dollars = _dollars(data["purse"])
    return ("observed", dollars) if dollars else ("absent", None)


def _dollars(purse) -> int | None:
    if purse is None or isinstance(purse, bool):
        return None
    if isinstance(purse, int | float):
        return int(purse) if purse > 0 else None
    text = str(purse).strip()
    if not any(ch.isdigit() for ch in text):
        return None  # "TBD", "": not published
    match = DOLLARS.fullmatch(text)
    if match is None:
        raise ParseError(f"purse {purse!r} is not whole dollars")
    dollars = int(Decimal(match[1].replace(",", "")))
    return dollars if dollars > 0 else None


PARSERS = {
    "field": _field,
    "leaderboard": _leaderboard,
    "membership": _membership,
    "routes": _routes,
    "purse": _purse,
}


def _ids(values) -> list[str]:
    """Player ids as pgatour.com spells them: strings, numeric ones zero-padded to five digits."""
    ids = set()
    for value in values:
        text = str(value).strip() if value is not None else ""
        if text:
            ids.add(text.zfill(5) if text.isdigit() else text)
    return sorted(ids)


def _coverage(sources, records, knowable, by_hash, decision_at: str) -> list[dict]:
    """One row per manifest source: what it contributed at the cutoff."""
    own = defaultdict(list)
    for record in records:
        key = record["key"]
        source_key = "availability" if key.startswith("availability/") else key
        own[(source_key, record["source_url"])].append(record)
    unresolved = set(knowable.loc[knowable["state"] == "unresolved", "key"])
    rows = []
    for entry in sources:
        versions = own.get((entry["key"], entry["url"]), [])
        row = {
            "decision_at": decision_at,
            "source": entry["source"],
            "event": entry.get("event", ""),
            "tour": entry.get("tour", ""),
            "kind": entry["kind"],
            "key": entry["key"],
            "url": entry["url"],
            "versions": len(versions),
        }
        if not versions:
            rows.append({**row, "disposition": "missing"})
            continue
        # The store's own precedence, applied to this source alone.
        choices = select_as_of(versions, decision_at).to_dict("records")
        available = [choice for choice in choices if choice["state"] != "unobserved"]
        if not available:
            rows.append({**row, "disposition": "retrospective"})
            continue
        chosen = max(available, key=lambda choice: _coverage_recency(choice, by_hash))
        record = by_hash[chosen["hash"]]
        status = record["response"].get("status")
        if chosen["state"] == "unavailable":
            disposition = "not_found" if status == 404 else "unavailable"
        elif chosen["key"] in unresolved:
            disposition = "conflict"
        else:
            disposition = chosen["state"]
        rows.append(
            {
                **row,
                "key": chosen["key"],
                "disposition": disposition,
                "retrieved_at": record["retrieved_at"],
                "published_at": record["published_at"] or "",
                "availability": chosen["availability"],
                "http_status": "" if status is None else status,
            }
        )
    return rows


def _coverage_recency(choice: dict, by_hash: dict) -> tuple:
    """For a source with multiple notices, report its latest available evidence if any."""
    record = by_hash[choice["hash"]]
    retrieved = _instant(record["retrieved_at"], "retrieved_at")
    knowable = retrieved
    if choice["availability"] == "reconstructed":
        knowable = _instant(record["published_at"], "published_at")
    return choice["state"] != "unavailable", knowable, retrieved, choice["hash"]


def _access(selected: list[dict], by_hash, names, decision_at: str) -> list[dict]:
    """One row per event and player the selected evidence names, with the first status that
    applies and its basis."""
    rows = {row["key"]: row for row in selected}

    def observed(key):
        row = rows.get(key)
        return row["value"] if row and row["state"] == "observed" else None

    def source(key):
        url = by_hash[rows[key]["hash"]]["source_url"]
        return names.get((key, url), url)

    out = []
    events = {
        key.split("/")[0] for key in rows if key.endswith(("/field", "/leaderboard", "/routes"))
    }
    for event in sorted(events):
        claims: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for players, status, basis in _claims(event, observed, source):
            for player in players:
                claims[player][status].append(basis)
        for player in sorted(claims):
            status = next(status for status in STATUSES if status in claims[player])
            basis = "; ".join(dict.fromkeys(claims[player][status]))
            row = {"event": event, "player": player, "status": status, "basis": basis}
            out.append({"decision_at": decision_at, **row})
    return out


def _claims(event: str, observed, source):
    """(players, status, basis) for each piece of an event's selected evidence. Exclusions come
    only from the event's own routes; nothing else ever excludes."""
    board = observed(f"{event}/leaderboard")
    if board:
        yield board["started"], "started", f"{source(f'{event}/leaderboard')}: leaderboard"
    field = observed(f"{event}/field")
    if field:
        name = source(f"{event}/field")
        yield field["listed"], "listed", f"{name}: field list"
        yield field["alternates"], "alternate", f"{name}: alternates"
    routes = observed(f"{event}/routes")
    if routes:
        name = source(f"{event}/routes")
        for rule in routes["exclusions"]:
            yield rule["players"], "excluded", f"{name}: {rule['rule']}"
        for route in routes["routes"]:
            players = route.get("players", [])
            if "membership" in route:
                ranking = observed(f"tour:{route['membership']}/membership") or {}
                players = sorted({p for c in ranking.get("categories", []) for p in c["players"]})
            yield players, "possible", f"{name}: {route['rule']}"


def _write_csv(path: Path, columns: list[str], rows: list[dict], provisional: bool) -> None:
    """Publish a complete report; only a provisional report may be replaced."""
    if not provisional and path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, restval="")
            writer.writeheader()
            writer.writerows(rows)
        if provisional:
            os.replace(tmp, path)
        else:
            try:
                os.link(tmp, path)
            except FileExistsError:
                pass
    finally:
        Path(tmp).unlink(missing_ok=True)


class _Pages:
    """pgatour.com public pages for live sources: each URL fetched once per run, one request at a
    time, at least `min_interval` seconds apart, with backoff on 429 and 5xx
    (docs/data-source.md). A failure is returned as a failed retrieval, never raised."""

    def __init__(self, min_interval: float = 2.0, attempts: int = 3) -> None:
        self.min_interval = min_interval
        self.attempts = attempts
        self._client: httpx.Client | None = None
        self._last: float | None = None
        self._seen: dict[str, dict] = {}

    def get(self, url: str, kind: str) -> dict:
        if url not in self._seen:
            self._seen[url] = self._fetch(url)
        fetched = self._seen[url]
        body = None
        if fetched.get("queries") is not None:
            kept = [
                q for q in fetched["queries"] if (q.get("queryKey") or [None])[0] in QUERIES[kind]
            ]
            body = {
                "queries": [
                    {
                        "queryKey": q["queryKey"],
                        "state": {"data": (q.get("state") or {}).get("data")},
                    }
                    for q in kept
                ]
            }
        return {
            "retrieved_at": fetched["retrieved_at"],
            "status": fetched["status"],
            "body": body,
            "error": fetched.get("error"),
        }

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    def _fetch(self, url: str) -> dict:
        if self._client is None:
            self._client = httpx.Client(
                headers={"User-Agent": DEFAULT_USER_AGENT}, follow_redirects=True, timeout=45.0
            )
        for attempt in range(self.attempts):
            self._wait()
            retrieved_at = datetime.now(UTC).isoformat()
            try:
                response = self._client.get(url)
            except httpx.TransportError as error:
                status, error_text = None, type(error).__name__
            else:
                status, error_text = response.status_code, f"status {response.status_code}"
                if 200 <= status < 300:
                    queries = _dehydrated(response.text)
                    error_text = None if queries is not None else "no page data"
                    return {
                        "retrieved_at": retrieved_at,
                        "status": status,
                        "queries": queries,
                        "error": error_text,
                    }
                if not is_retryable_status(status):
                    break
            if attempt + 1 < self.attempts:
                time.sleep(2 ** (attempt + 1))
        return {"retrieved_at": retrieved_at, "status": status, "error": error_text}

    def _wait(self) -> None:
        if self._last is not None:
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
        self._last = time.monotonic()


def _dehydrated(html: str) -> list | None:
    """The dehydrated query list a Next.js page embeds, or None when there is none."""
    match = NEXT_DATA.search(html)
    if match is None:
        return None
    try:
        queries = json.loads(match[1])["props"]["pageProps"]["dehydratedState"]["queries"]
    except (KeyError, TypeError, ValueError):
        return None
    return queries if isinstance(queries, list) else None


if __name__ == "__main__":
    raise SystemExit(main())
