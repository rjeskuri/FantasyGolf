"""Complete amateur, college and feeder cohorts: acquisition, identity and player coverage.

`collect_cohorts` fetches every source a manifest lists, stores each retrieval in the snapshot
store (`snapshots.capture`) minimized to the fields its parser reads, and writes the cohort view
as of the manifest's `as_of` cutoff to `members.json`, `rounds.json` and `coverage.json`.
docs/data-source.md describes the manifest and payloads, docs/design.md the view.

Membership comes only from dated entry lists, never from later professional outcomes; a missing
score stays missing, never zero; a failed or malformed fetch never erases evidence an earlier run
stored. Only minimal identity fields (IDs, name, link) reach the snapshots and the outputs.
"""

import hashlib
import json
import os
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import quote, unquote

import pandas as pd

from fantasygolf.fetch import FetchError, PoliteClient, RawCache, _graphql_errors
from fantasygolf.sources.pgatour.endpoints import ENDPOINTS
from fantasygolf.sources.snapshots import _availability, capture, load_records, select_as_of

PAST_RESULTS = "pgatour_past_results"
# The fields each kind's parser reads; a stored response keeps these and nothing else. A dict is
# an object's fields, a one-item list a list of that shape, None a scalar.
SHAPES = {
    "entries": {"known_on": None, "players": [{"id": None, "name": None}]},
    "rounds": {
        "event": {"id": None, "name": None, "course": None},
        "players": [{"id": None, "rounds": [{"round": None, "date": None, "score": None}]}],
    },
    "identity": {
        "links": [{"source_player_id": None, "pgatour_id": None, "status": None, "known_on": None}]
    },
    "earnings": {"season": None, "players": [{"pgatour_id": None, "earnings": None}]},
    PAST_RESULTS: {
        "data": {
            "tournamentPastResults": {
                "id": None,
                "players": [{"player": {"id": None}, "rounds": [{"score": None}]}],
            }
        }
    },
}
ROUND_KINDS = ("rounds", PAST_RESULTS)
VIEW_KINDS = ("entries", "identity", *ROUND_KINDS)
VIEW_FIELDS = ("id", "kind", "url", "cohort", "circuit", "tournament_id", "year", "known_on")
LINK_STATUSES = ("confirmed", "candidate")
# A score counts only inside this range; anything else (null, "WD", 0) is missing, never zero.
MIN_SCORE, MAX_SCORE = 45, 110
PARSER_VERSION = "cohorts/3"
SOURCE_KEY_PREFIX = "cohorts/by-id/"


class _Malformed(ValueError):
    """A payload (or manifest) that does not parse for its kind."""


class _NoBodies(RawCache):
    """A raw cache that keeps nothing: the default client stores no full body anywhere, and every
    run asks the server again."""

    def __init__(self) -> None:
        super().__init__(Path(os.devnull))

    def get(self, source, key, request=None):
        return None

    def put(self, source, key, request, status, body):
        return None


@dataclass(frozen=True)
class CoverageReport:
    as_of: str
    retrieved_at: str
    sources: list[dict]
    cohorts: dict[str, dict]


def collect_cohorts(
    source_manifest: Path,
    snapshot_root: Path,
    output_root: Path,
    *,
    client=None,
    retrieved_at: str | None = None,
) -> CoverageReport:
    """Acquire every manifest source, then write the cohort view as of the manifest's `as_of`."""
    manifest = _read_manifest(Path(source_manifest))
    snapshot_root, output_root = Path(snapshot_root), Path(output_root)
    retrieved_at = retrieved_at or datetime.now(UTC).isoformat()
    if datetime.fromisoformat(retrieved_at).tzinfo is None:
        raise ValueError(f"retrieved_at needs an offset: {retrieved_at!r}")
    sources = manifest["sources"]
    as_of = manifest["as_of"]
    view = {
        "as_of": as_of,
        "sources": [
            {k: s[k] for k in VIEW_FIELDS if k in s} for s in sources if s["kind"] in VIEW_KINDS
        ],
    }
    live = [s for s in sources if s["kind"] in SHAPES and "recorded_file" not in s]
    view_source = view["sources"][0]["id"] if view["sources"] else None
    with ExitStack() as stack:
        plain = pgatour = client
        if client is None and live:
            if any(s["kind"] != PAST_RESULTS for s in live):
                plain = stack.enter_context(PoliteClient("cohorts", _NoBodies()))
            if any(s["kind"] == PAST_RESULTS for s in live):
                pgatour = stack.enter_context(
                    PoliteClient("cohorts-pgatour", _NoBodies(), headers=_pgatour_headers())
                )
        fetch = _fetcher(plain, pgatour)
        acquired = [
            _acquire(
                s, fetch, snapshot_root, retrieved_at, view if s["id"] == view_source else None
            )
            for s in sources
        ]
    evidence, observed_sources = _evidence(
        sources, load_records(snapshot_root), retrieved_at, as_of
    )
    for source, entry in zip(sources, acquired, strict=True):
        entry["evidence_hash"] = evidence[entry["id"]][0] if entry["id"] in evidence else None
        if "expected_players" in source:
            parsed = evidence.get(entry["id"], (None, {}))[1]
            count = len({p["id"] for p in parsed.get("players", [])})
            entry.update(expected_players=source["expected_players"], roster_players=count)
            entry["roster_complete"] = count == source["expected_players"]

    members = _members(sources, evidence, as_of)
    rounds = _rounds(sources, evidence, as_of)
    results = _cohort_results(members, rounds)

    old_members, old_rounds = _previous(output_root, members)
    cohorts = {}
    for source in sources:
        if source["kind"] != "entries" or source["cohort"] in cohorts:
            continue
        cohort = source["cohort"]
        rows = [m for m in members if m["cohort"] == cohort]
        listed = results.get(cohort, [])
        observed = [
            (row["player_id"] or row["source_player_id"], *_round_key(row))
            for row in listed
            if row["state"] == "observed"
        ]
        cohorts[cohort] = {
            "members": len(rows),
            "linked": sum(m["link_state"] == "linked" for m in rows),
            "ambiguous": sum(m["link_state"] == "ambiguous" for m in rows),
            "unlinked": sum(m["link_state"] == "unlinked" for m in rows),
            "members_with_rounds": sum(m["observed_rounds"] > 0 for m in rows),
            "observed_rounds": len(observed),
            "missing_rounds": len(listed) - len(observed),
            "conflicting_rounds": sum(row["state"] == "conflict" for row in listed),
            "new_players": sum((cohort, m["source_player_id"]) not in old_members for m in rows),
            "new_rounds": sum(key not in old_rounds for key in observed),
            "new_links": sum(
                m["pgatour_id"] is not None
                and m["pgatour_id"] != old_members.get((cohort, m["source_player_id"]))
                for m in rows
            ),
            "extreme_rookies": sum(
                m["link_state"] == "linked" and m["pgatour_id"] in manifest["extreme_rookies"]
                for m in rows
            ),
            # Entry sources of this cohort never observed at all: its membership is incomplete.
            # One observed only with a roster dated after `as_of` has evidence, not yet known.
            "entry_sources_without_evidence": [
                s["id"]
                for s in sources
                if s["kind"] == "entries"
                and s["cohort"] == cohort
                and s["id"] not in observed_sources
            ],
        }

    report = CoverageReport(as_of, retrieved_at, acquired, cohorts)
    view_hash = next((entry["hash"] for entry in acquired if entry["id"] == view_source), None)
    for row in (*members, *rounds):
        row["view_hash"] = view_hash
    output_root.mkdir(parents=True, exist_ok=True)
    _write_json(output_root / "members.json", members)
    _write_json(output_root / "rounds.json", rounds)
    _write_json(
        output_root / "coverage.json",
        {"as_of": as_of, "retrieved_at": retrieved_at, "sources": acquired, "cohorts": cohorts},
    )
    return report


def cohort_rounds(
    members: list[dict],
    rounds: list[dict],
    *,
    decision_at: str,
    records: list[dict],
    source_manifest: Path | None = None,
) -> pd.DataFrame:
    """Rebuild cohort rounds from available snapshots, for direct use with `fit_transfer`."""
    decision = datetime.fromisoformat(decision_at)
    if decision.tzinfo is None:
        raise ValueError("decision_at needs an offset")
    if source_manifest is not None:
        view = _read_manifest(Path(source_manifest))
    else:
        hashes = {row.get("view_hash") for row in (*members, *rounds)}
        views = [view for r in records if r["hash"] in hashes and (view := _snapshot_view(r))]
        if len(hashes) != 1 or len(views) != 1:
            raise ValueError("cohort view is missing or mixed; supply the original source_manifest")
        view = views[0]
    as_of = min(view["as_of"], decision.astimezone(UTC).date().isoformat())
    sources = [s for s in view["sources"] if s["kind"] in VIEW_KINDS]
    evidence, _ = _evidence(sources, records, decision_at, as_of)
    members = _members(sources, evidence, as_of)
    results = _cohort_results(members, _rounds(sources, evidence, as_of))
    columns = (
        "cohort",
        "source_player_id",
        "player_id",
        "resolved",
        "circuit",
        "event_id",
        "course",
        "round",
        "score",
        "state",
        "round_date",
        "snapshot_hashes",
    )
    rows = [row for listed in results.values() for row in listed]
    frame = pd.DataFrame(rows).rename(columns={"date": "round_date"}).reindex(columns=columns)
    frame["resolved"] = frame["player_id"].notna()
    frame["round_date"] = pd.to_datetime(frame["round_date"])
    return frame


def _pgatour_headers() -> dict:
    """The pgatour.com API headers (docs/data-source.md); the key comes from the environment."""
    key = os.environ.get("PGATOUR_API_KEY", "").strip()
    if not key:
        raise RuntimeError(f"{PAST_RESULTS} sources need PGATOUR_API_KEY (see .env.example)")
    return {"x-api-key": key, "x-pgat-platform": "web"}


def _fetcher(plain, pgatour):
    """Send a source's request: GETs through `plain`, pgatour.com POSTs through `pgatour`."""

    def fetch(request: dict) -> dict:
        if request["method"] == "POST":
            return pgatour.post_json(request["url"], request["body"])
        return plain.get_json(request["url"])

    return fetch


def _acquire(source: dict, fetch, root: Path, retrieved_at: str, view: dict | None) -> dict:
    """Fetch one source and store the retrieval as a snapshot; return its acquisition entry.

    An acquired payload is stored `observed`, minimized to the fields its parser reads; a failed
    fetch and a malformed payload are stored `unavailable` with no body, which never displaces
    earlier evidence. A kind with no adapter is reported `unsupported` and never fetched.
    """
    entry = {
        "id": source["id"],
        "kind": source["kind"],
        "url": source.get("url"),
        "disposition": "unsupported",
        "status": None,
        "hash": None,
        "retrieved_at": retrieved_at,
    }
    if source["kind"] not in SHAPES:
        return entry
    request = _request(source)
    record = {
        "key": _key(source),
        "source_url": request["url"],
        "request": request,
        "response": None,
        "value": {},
        "state": "unavailable",
        "published_at": None,
        "publication_verified": False,
        "retrieved_at": retrieved_at,
        "effective_from": None,
        "effective_to": None,
        "parser_version": PARSER_VERSION,
    }
    if view is not None:
        record["value"]["view"] = view
    if source["kind"] == PAST_RESULTS:
        record["value"]["known_on"] = source["known_on"]
    try:
        if "recorded_file" in source:
            payload = json.loads(source["recorded_file"].read_text(encoding="utf-8"))
        else:
            payload = fetch(request)
        record["value"]["raw_sha256"] = _raw_sha256(payload)
        if _graphql_errors(payload):
            raise FetchError(request["url"], None, "GraphQL errors")
    except (FetchError, OSError, UnicodeError, json.JSONDecodeError) as error:
        entry["disposition"] = "unavailable"
        entry["status"] = error.status if isinstance(error, FetchError) else None
        record["value"].update(disposition="unavailable", status=entry["status"])
    else:
        minimal = _minimal(payload, SHAPES[source["kind"]])
        try:
            _parse(source, minimal)
        except _Malformed as error:
            entry["disposition"] = "malformed"
            record["value"].update(disposition="malformed", detail=str(error))
        else:
            entry["disposition"] = "acquired"
            record["value"]["disposition"] = "acquired"
            record["response"], record["state"] = minimal, "observed"
    entry["url"] = request["url"]
    entry["hash"] = capture(root, record)
    return entry


def _snapshot_view(record: dict) -> dict:
    value = record["value"]
    if record["key"].startswith("cohorts/") and isinstance(value, dict):
        view = value.get("view")
        if isinstance(view, dict):
            return view
    return {}


def _observed_event_id(record: dict) -> str | None:
    """Read only the event identity from a rounds snapshot for legacy ownership."""
    if record["state"] != "observed":
        return None
    try:
        payload = _mapping(record["response"], "payload")
        event = _mapping(payload.get("event"), "event")
        return _id(event.get("id"), "event.id")
    except _Malformed:
        return None


def _evidence(
    sources: list[dict], records: list[dict], retrieved_at: str, as_of: str
) -> tuple[dict[str, tuple[str, dict]], set[str]]:
    """Per source id, the snapshot the view reads as (hash, parsed); and the ids of the sources
    with any observed snapshot known at `retrieved_at`.

    The view reads a source's latest observed snapshot known at `retrieved_at` that parses; for an
    entries source, the latest whose roster is dated on or before `as_of`, so a roster re-dated
    after the cutoff never erases the membership an earlier snapshot showed.
    """
    by_key = defaultdict(list)
    locator_owners = defaultdict(set)
    legacy_view_owners = defaultdict(set)
    round_events = defaultdict(lambda: defaultdict(set))
    for source in sources:
        if source["kind"] in SHAPES:
            locator_owners[_key(source, legacy=True)].add(source["id"])
    cutoff = datetime.fromisoformat(retrieved_at)
    for record in records:
        key = record["key"]
        if not key.startswith("cohorts/"):
            continue
        available = _availability(record, cutoff) is not None
        if key.startswith(SOURCE_KEY_PREFIX):
            encoded_id, locator = key.removeprefix(SOURCE_KEY_PREFIX).split("/", 1)
            source_id, legacy_key = unquote(encoded_id), f"cohorts/{locator}"
            # Stable captures can identify a legacy event even after the evidence cutoff.
            if locator.startswith("rounds/") and (event_id := _observed_event_id(record)):
                round_events[legacy_key][source_id].add(event_id)
            if available:
                locator_owners[legacy_key].add(source_id)
        if not available:
            continue
        by_key[key].append(record)
        for source in _snapshot_view(record).get("sources", ()):
            legacy_key = _key(source, legacy=True)
            locator_owners[legacy_key].add(source["id"])
            if not key.startswith(SOURCE_KEY_PREFIX):
                legacy_view_owners[legacy_key, record["retrieved_at"]].add(source["id"])
    evidence, observed = {}, set()
    for source in sources:
        if source["kind"] not in SHAPES:
            continue
        key, legacy_key = _key(source), _key(source, legacy=True)
        # Only borrow an old URL-keyed snapshot if one source can claim it. Rekey it in
        # memory so the same availability comparison applies across both formats.
        legacy = []
        events_by_source = round_events.get(legacy_key, {})
        for record in by_key[legacy_key]:
            owners = legacy_view_owners.get((legacy_key, record["retrieved_at"]))
            if owners is None:
                owners = locator_owners[legacy_key]
                if events_by_source and (event_id := _observed_event_id(record)):
                    matching = {
                        sid for sid, events in events_by_source.items() if event_id in events
                    }
                    owners = matching or (owners - events_by_source.keys())
            if owners == {source["id"]}:
                legacy.append({**record, "key": key})
        parsed, candidates = {}, []
        for record in (*by_key[key], *legacy):
            if record["state"] != "observed":
                continue
            try:
                version = source
                metadata = record["value"]
                if (
                    source["kind"] == PAST_RESULTS
                    and isinstance(metadata, dict)
                    and "known_on" in metadata
                ):
                    day = _iso_date(metadata["known_on"], "known_on")
                    version = {**source, "known_on": day}
                parsed[record["hash"]] = _parse(version, record["response"])
            except _Malformed:
                continue  # stored under an earlier parser that read it differently: no evidence
            candidates.append(record)
        if _latest(candidates, retrieved_at) is None:
            continue
        observed.add(source["id"])
        if source["kind"] == "entries":
            candidates = [r for r in candidates if parsed[r["hash"]]["known_on"] <= as_of]
        digest = _latest(candidates, retrieved_at)
        if digest is not None:
            evidence[source["id"]] = (digest, parsed[digest])
    return evidence, observed


def _latest(records: list[dict], retrieved_at: str) -> str | None:
    """The hash of the snapshot `select_as_of` picks among observed records of one key."""
    rows = select_as_of(records, retrieved_at).to_dict("records")
    return rows[0]["hash"] if rows and rows[0]["state"] == "observed" else None


def _members(sources: list[dict], evidence: dict, as_of: str) -> list[dict]:
    """One row per cohort member the entries evidence lists, with its identity link state."""
    members: dict[tuple[str, str], dict] = {}
    for source in sources:
        if source["kind"] != "entries" or source["id"] not in evidence:
            continue
        digest, parsed = evidence[source["id"]]
        for player in parsed["players"]:
            key = (source["cohort"], player["id"])
            if key in members and members[key]["known_on"] <= parsed["known_on"]:
                continue
            members[key] = {
                "cohort": source["cohort"],
                "source_player_id": player["id"],
                "name": player["name"],
                "circuit": source.get("circuit"),
                "known_on": parsed["known_on"],
                "roster_hash": digest,
            }
    confirmed: dict[str, dict[str, set[str]]] = {}
    candidates = set()
    for source in sources:
        if source["kind"] != "identity" or source["id"] not in evidence:
            continue
        digest, parsed = evidence[source["id"]]
        for link in parsed["links"]:
            if link["known_on"] > as_of:
                continue
            player = link["source_player_id"]
            if link["status"] == "confirmed":
                confirmed.setdefault(player, {}).setdefault(link["pgatour_id"], set()).add(digest)
            else:
                candidates.add(player)
    rows = []
    for key in sorted(members):
        member = members[key]
        player_id = member["source_player_id"]
        links = confirmed.get(player_id, {})
        if len(links) == 1:
            state, pgatour_id = "linked", next(iter(links))
        elif links or player_id in candidates:
            state, pgatour_id = "ambiguous", None
        elif player_id.startswith("pgatour:"):
            # Listed by its PGA TOUR ID: the source is pgatour.com itself.
            state, pgatour_id = "linked", player_id
        else:
            state, pgatour_id = "unlinked", None
        hashes = sorted({member.pop("roster_hash"), *links.get(pgatour_id, ())})
        rows.append(
            {**member, "link_state": state, "pgatour_id": pgatour_id, "snapshot_hashes": hashes}
        )
    return rows


def _rounds(sources: list[dict], evidence: dict, as_of: str) -> list[dict]:
    """One row per player, event and round dated on or before `as_of`, members or not."""
    groups = defaultdict(list)
    for source in sources:
        if source["kind"] not in ROUND_KINDS or source["id"] not in evidence:
            continue
        digest, parsed = evidence[source["id"]]
        event = parsed["event"]
        for item in parsed["rounds"]:
            if item["date"] > as_of:
                continue
            groups[item["player"], event["id"], item["round"]].append(
                {
                    "source_player_id": item["player"],
                    "circuit": source.get("circuit"),
                    "event_id": event["id"],
                    "round": item["round"],
                    "course": event["course"],
                    "date": item["date"],
                    "score": item["score"],
                    "state": item["state"],
                    "source_hash": digest,
                    "snapshot_hashes": (digest,),
                }
            )
    return sorted(
        (_merge_rounds(rows) for rows in groups.values()),
        key=lambda row: (row["date"], row["source_player_id"], *_round_key(row)),
    )


def _round_key(row: dict) -> tuple:
    return row["event_id"], row["round"]


def _conflicting_scores(rows: list[dict]) -> bool:
    scores = {row["score"] for row in rows if row["state"] == "observed"}
    return len(scores) > 1 or any(row["state"] == "conflict" for row in rows)


def _merge_rounds(rows: list[dict]) -> dict:
    """Prefer a scored listing and preserve discordant scores through their snapshot hashes."""
    observed = [row for row in rows if row["state"] == "observed"]
    # A scored copy with a circuit and an earlier date preserves eligibility when copies agree.
    representative = min(observed or rows, key=lambda row: (row["circuit"] is None, row["date"]))
    hashes = tuple(sorted({digest for row in rows for digest in row["snapshot_hashes"]}))
    merged = {**representative, "snapshot_hashes": hashes}
    if _conflicting_scores(rows):
        merged.update(score=None, state="conflict")
    return merged


def _cohort_results(members: list[dict], rounds: list[dict]) -> dict[str, list[dict]]:
    """Join roster rows to results, keeping one physical round per cohort for the transfer."""
    by_player = defaultdict(list)
    for row in rounds:
        by_player[row["source_player_id"]].append(row)

    by_member = {(m["cohort"], m["source_player_id"]): m for m in members}
    groups = defaultdict(lambda: defaultdict(list))
    for member in members:
        cohort = member["cohort"]
        player, canonical = member["source_player_id"], member["pgatour_id"]
        joined = defaultdict(list)
        for pid in dict.fromkeys((canonical, player)):
            for row in by_player.get(pid, ()):
                joined[_round_key(row)].append(row)

        member.update(observed_rounds=0, missing_rounds=0)
        for key, copies in joined.items():
            row = _merge_rounds(copies)
            hashes = tuple(sorted(set(member["snapshot_hashes"]).union(row["snapshot_hashes"])))
            # An unresolved ID stays separate from a confirmed identity with the same spelling.
            groups[canonical, None if canonical else player, *key][cohort].append(
                {
                    **row,
                    "source_player_id": player,
                    "player_id": canonical,
                    "cohort": cohort,
                    "snapshot_hashes": hashes,
                }
            )

    results = defaultdict(list)
    for cohorts in groups.values():
        per_cohort = [_merge_rounds(rows) for rows in cohorts.values()]
        combined = _merge_rounds(per_cohort)
        for copies, row in zip(cohorts.values(), per_cohort, strict=True):
            if combined["state"] == "conflict":
                row.update(
                    score=None, state="conflict", snapshot_hashes=combined["snapshot_hashes"]
                )
            cohort = row["cohort"]
            count = "observed_rounds" if row["state"] == "observed" else "missing_rounds"
            for copy in copies:
                by_member[cohort, copy["source_player_id"]][count] += 1
            results[cohort].append(row)
    return results


def _previous(root: Path, members: list[dict]) -> tuple[dict[tuple, str | None], set[tuple]]:
    """Reconcile earlier observations before mapping usable rounds to current identities."""
    previous = {
        (row["cohort"], row["source_player_id"]): row.get("pgatour_id")
        for row in _load(root / "members.json")
    }
    prior_aliases = {player: canonical for (_, player), canonical in previous.items()}
    aliases = prior_aliases | {row["source_player_id"]: row["pgatour_id"] for row in members}
    grouped = defaultdict(list)
    for row in _load(root / "rounds.json"):
        player = row["source_player_id"]
        grouped[prior_aliases.get(player) or player, _round_key(row)].append(row)
    rounds = {
        (aliases.get(row["source_player_id"]) or row["source_player_id"], *_round_key(row))
        for copies in grouped.values()
        if not _conflicting_scores(copies)
        for row in copies
        if row["state"] == "observed"
    }
    return previous, rounds


def _request(source: dict) -> dict:
    """The one request that fetches a source of a supported kind."""
    if source["kind"] == PAST_RESULTS:
        endpoint = ENDPOINTS["event_results"]
        variables = {"tournamentPastResultsId": source["tournament_id"], "year": source["year"]}
        body = {
            "operationName": "TournamentPastResults",
            "query": endpoint.query,
            "variables": variables,
        }
        return {"method": endpoint.method, "url": endpoint.url, "body": body}
    return {"method": "GET", "url": source["url"]}


def _minimal(value, shape):
    """`value` cut down to `shape` (see SHAPES): an object keeps only the shape's fields, a list
    maps its items, and anything else survives only as a scalar, so nothing unnamed is stored."""
    if isinstance(shape, dict) and isinstance(value, dict):
        return {
            name: _score(value[name]) if name == "score" else _minimal(value[name], inner)
            for name, inner in shape.items()
            if name in value
        }
    if isinstance(shape, list) and isinstance(value, list):
        return [_minimal(item, shape[0]) for item in value]
    return value if value is None or isinstance(value, str | int | float) else None


def _raw_sha256(payload) -> str:
    """sha256 of the payload as served, in canonical JSON (sorted keys, no spaces, UTF-8)."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse(source: dict, payload) -> dict:
    """The minimal fields a payload of the source's kind holds; raises _Malformed when it does
    not parse. Rounds and past results parse to the same `{"event", "rounds"}` form."""
    kind = source["kind"]
    data = _mapping(payload, "payload")
    if kind == "entries":
        return {
            "known_on": _iso_date(data.get("known_on"), "known_on"),
            "players": [
                {"id": _id(p.get("id"), f"players[{i}].id"), "name": _text(p.get("name"))}
                for i, p in enumerate(_mappings(data.get("players"), "players"))
            ],
        }
    if kind == "rounds":
        event = _mapping(data.get("event"), "event")
        rounds = []
        for i, player in enumerate(_mappings(data.get("players"), "players")):
            player_id = _id(player.get("id"), f"players[{i}].id")
            for j, item in enumerate(_mappings(player.get("rounds"), f"players[{i}].rounds")):
                where = f"players[{i}].rounds[{j}]"
                number = item.get("round")
                if type(number) is not int or number < 1:
                    raise _Malformed(f"{where}.round: not a positive integer")
                date_text = _iso_date(item.get("date"), f"{where}.date")
                rounds.append(_round(player_id, number, date_text, item.get("score")))
        return {
            "event": {
                "id": _id(event.get("id"), "event.id"),
                "name": _text(event.get("name")),
                "course": _text(event.get("course")),
            },
            "rounds": rounds,
        }
    if kind == PAST_RESULTS:
        where = "data.tournamentPastResults"
        results = _mapping(_mapping(data.get("data"), "data").get("tournamentPastResults"), where)
        rounds = []
        # Team events list `teams` and leave `players` empty: no individual rounds.
        for i, entry in enumerate(_mappings(results.get("players"), f"{where}.players")):
            player = _mapping(entry.get("player"), f"{where}.players[{i}].player")
            player_id = "pgatour:" + _id(player.get("id"), f"{where}.players[{i}].player.id")
            listed = _mappings(entry.get("rounds"), f"{where}.players[{i}].rounds")
            for number, item in enumerate(listed, start=1):
                rounds.append(_round(player_id, number, source["known_on"], item.get("score")))
        return {
            "event": {"id": _id(results.get("id"), f"{where}.id"), "name": None, "course": None},
            "rounds": rounds,
        }
    if kind == "identity":
        links = []
        for i, link in enumerate(_mappings(data.get("links"), "links")):
            if link.get("status") not in LINK_STATUSES:
                raise _Malformed(f"links[{i}].status: not one of {list(LINK_STATUSES)}")
            links.append(
                {
                    "source_player_id": _id(link.get("source_player_id"), f"links[{i}].source"),
                    "pgatour_id": _id(link.get("pgatour_id"), f"links[{i}].pgatour_id"),
                    "status": link["status"],
                    "known_on": _iso_date(link.get("known_on"), f"links[{i}].known_on"),
                }
            )
        return {"links": links}
    if kind == "earnings":
        return {
            "season": data.get("season"),
            "players": [
                {
                    "pgatour_id": _id(p.get("pgatour_id"), f"players[{i}].pgatour_id"),
                    "earnings": p.get("earnings"),
                }
                for i, p in enumerate(_mappings(data.get("players"), "players"))
            ],
        }
    raise _Malformed(f"unknown kind {kind!r}")


def _round(player_id: str, number: int, day: str, score) -> dict:
    """One parsed round; a score outside the valid range is missing, `unavailable`."""
    value = _score(score)
    state = "unavailable" if value is None else "observed"
    return {"player": player_id, "round": number, "date": day, "score": value, "state": state}


def _score(value) -> int | None:
    """An integer score from 45 to 110 (a numeric string counts), or None: missing."""
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if not MIN_SCORE <= value <= MAX_SCORE or value != int(value):  # NaN fails the range
        return None
    return int(value)


def _read_manifest(path: Path) -> dict:
    manifest = _mapping(json.loads(path.read_text(encoding="utf-8")), "manifest")
    rookies = manifest.get("extreme_rookies", [])
    if not isinstance(rookies, list) or not all(isinstance(r, str) for r in rookies):
        raise ValueError(f"{path}: extreme_rookies must be a list of IDs")
    sources = []
    for i, source in enumerate(_mappings(manifest.get("sources"), "sources")):
        where = f"{path}: sources[{i}]"
        kind = source.get("kind")
        if not isinstance(kind, str) or not kind:
            raise ValueError(f"{where}: needs a kind")
        if kind == PAST_RESULTS:
            required = ("id", "tournament_id")
        elif kind in SHAPES:
            required = ("id", "url") + (("cohort",) if kind == "entries" else ())
        else:
            required = ("id",)  # no adapter: reported `unsupported`, never fetched
        for name in required:
            if not isinstance(source.get(name), str) or not source[name]:
                raise ValueError(f"{where}: needs a {name}")
        if "recorded_file" in source and kind in SHAPES:
            file = source["recorded_file"]
            if not isinstance(file, str) or not file:
                raise ValueError(f"{where}: recorded_file must be a path")
            source = {**source, "recorded_file": path.parent / file}
        if "expected_players" in source and (
            kind != "entries"
            or type(source["expected_players"]) is not int
            or source["expected_players"] < 1
        ):
            raise ValueError(f"{where}: expected_players needs a positive integer on entries")
        if kind == PAST_RESULTS:
            if type(source.get("year")) is not int:
                raise ValueError(f"{where}: year must be the API's integer season, e.g. 20240")
            try:
                source = {**source, "known_on": _iso_date(source.get("known_on"), "known_on")}
            except _Malformed as error:
                raise ValueError(f"{where}: known_on must be an ISO date") from error
        sources.append(source)
    ids = [source["id"] for source in sources]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: source ids must be unique")
    return {
        "as_of": _iso_date(manifest.get("as_of"), "as_of"),
        "extreme_rookies": frozenset(rookies),
        "sources": sources,
    }


def _key(source: dict, *, legacy: bool = False) -> str:
    prefix = "cohorts" if legacy else f"{SOURCE_KEY_PREFIX}{quote(source['id'], safe='')}"
    if source["kind"] == PAST_RESULTS:
        return f"{prefix}/{PAST_RESULTS}/{source['tournament_id']}/{source['year']}"
    return f"{prefix}/{source['kind']}/{source['url']}"


def _mapping(value, where: str) -> dict:
    if not isinstance(value, dict):
        raise _Malformed(f"{where}: not an object")
    return value


def _mappings(value, where: str) -> list[dict]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise _Malformed(f"{where}: not a list of objects")
    return value


def _id(value, where: str) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if not isinstance(value, str) or not value.strip():
        raise _Malformed(f"{where}: not an ID")
    return value.strip()


def _text(value) -> str | None:
    return value if isinstance(value, str) else None


def _iso_date(value, where: str) -> str:
    try:
        return date.fromisoformat(value).isoformat()
    except (TypeError, ValueError) as error:
        raise _Malformed(f"{where}: not an ISO date") from error


def _load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def _write_json(path: Path, value) -> None:
    """Replace `path` atomically: a temp file in the same directory, then a rename."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
