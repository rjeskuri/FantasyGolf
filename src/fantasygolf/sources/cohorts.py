"""Complete amateur, college and feeder cohorts: acquisition, identity and player coverage.

`collect_cohorts` fetches every source a manifest lists, stores each retrieval in the snapshot
store (`snapshots.capture`) and writes the cohort view as of the manifest's `as_of` cutoff to
`members.json`, `rounds.json` and `coverage.json`. docs/data-source.md describes the manifest and
payloads, docs/design.md the view.

Membership comes only from dated entry lists, never from later professional outcomes; a missing
score stays missing, never zero; a failed or malformed fetch never erases evidence an earlier run
stored. Only minimal identity fields (IDs, name, link) reach the outputs.
"""

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path

from fantasygolf.fetch import FetchError, PoliteClient, RawCache
from fantasygolf.sources.snapshots import capture, load_records, select_as_of

KINDS = ("entries", "rounds", "identity", "earnings")
LINK_STATUSES = ("confirmed", "candidate")
# A score counts only inside this range; anything else (null, "WD", 0) is missing, never zero.
MIN_SCORE, MAX_SCORE = 45, 110
PARSER_VERSION = "cohorts/1"


class _Malformed(ValueError):
    """A payload (or manifest) that does not parse for its kind."""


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
    if client is None:
        # Every run asks the server again, so each snapshot is a retrieval made at retrieved_at.
        with PoliteClient("cohorts", RawCache(snapshot_root / "raw")) as own:
            fetch = partial(own.get_json, refresh=True)
            acquired = [_acquire(s, fetch, snapshot_root, retrieved_at) for s in sources]
    else:
        acquired = [_acquire(s, client.get_json, snapshot_root, retrieved_at) for s in sources]
    evidence = _evidence(sources, snapshot_root, retrieved_at)
    for entry in acquired:
        entry["evidence_hash"] = evidence[entry["id"]][0] if entry["id"] in evidence else None

    as_of = manifest["as_of"]
    members = _members(sources, evidence, as_of)
    rounds = _rounds(sources, evidence, as_of)
    by_player: dict[str, list[dict]] = {}
    for row in rounds:
        by_player.setdefault(row["source_player_id"], []).append(row)
    for member in members:
        mine = by_player.get(member["source_player_id"], [])
        member["observed_rounds"] = sum(row["state"] == "observed" for row in mine)
        member["missing_rounds"] = len(mine) - member["observed_rounds"]

    old_members, old_rounds = _previous(output_root)
    cohorts = {}
    for source in sources:
        if source["kind"] != "entries" or source["cohort"] in cohorts:
            continue
        cohort = source["cohort"]
        rows = [m for m in members if m["cohort"] == cohort]
        observed = [
            (row["source_player_id"], row["event_id"], row["round"])
            for m in rows
            for row in by_player.get(m["source_player_id"], [])
            if row["state"] == "observed"
        ]
        cohorts[cohort] = {
            "members": len(rows),
            "linked": sum(m["link_state"] == "linked" for m in rows),
            "ambiguous": sum(m["link_state"] == "ambiguous" for m in rows),
            "unlinked": sum(m["link_state"] == "unlinked" for m in rows),
            "members_with_rounds": sum(m["observed_rounds"] > 0 for m in rows),
            "observed_rounds": len(observed),
            "missing_rounds": sum(m["missing_rounds"] for m in rows),
            "new_players": sum((cohort, m["source_player_id"]) not in old_members for m in rows),
            "new_rounds": sum(key not in old_rounds for key in observed),
            "extreme_rookies": sum(
                m["link_state"] == "linked" and m["pgatour_id"] in manifest["extreme_rookies"]
                for m in rows
            ),
            # Entry sources of this cohort with no evidence at all: its membership is incomplete.
            "entry_sources_without_evidence": [
                s["id"]
                for s in sources
                if s["kind"] == "entries" and s["cohort"] == cohort and s["id"] not in evidence
            ],
        }

    report = CoverageReport(as_of, retrieved_at, acquired, cohorts)
    output_root.mkdir(parents=True, exist_ok=True)
    _write_json(output_root / "members.json", members)
    _write_json(output_root / "rounds.json", rounds)
    _write_json(
        output_root / "coverage.json",
        {"as_of": as_of, "retrieved_at": retrieved_at, "sources": acquired, "cohorts": cohorts},
    )
    return report


def _acquire(source: dict, fetch, root: Path, retrieved_at: str) -> dict:
    """Fetch one source and store the retrieval as a snapshot; return its acquisition entry.

    An acquired payload is stored `observed`; a failed fetch (no body) and a malformed payload
    (stored as received) are stored `unavailable`, which never displaces earlier evidence.
    """
    record = {
        "key": _key(source),
        "source_url": source["url"],
        "request": {"method": "GET", "url": source["url"]},
        "response": None,
        "value": None,
        "state": "unavailable",
        "published_at": None,
        "publication_verified": False,
        "retrieved_at": retrieved_at,
        "effective_from": None,
        "effective_to": None,
        "parser_version": PARSER_VERSION,
    }
    status = None
    try:
        payload = fetch(source["url"])
    except FetchError as error:
        disposition, status = "unavailable", error.status
        record["value"] = {"disposition": disposition, "status": status, "detail": str(error)}
    else:
        record["response"] = payload
        try:
            record["value"] = _parse(source["kind"], payload)
        except _Malformed as error:
            disposition = "malformed"
            record["value"] = {"disposition": disposition, "detail": str(error)}
        else:
            disposition = "acquired"
            record["state"] = "observed"
    return {
        "id": source["id"],
        "kind": source["kind"],
        "url": source["url"],
        "disposition": disposition,
        "status": status,
        "hash": capture(root, record),
        "retrieved_at": retrieved_at,
    }


def _evidence(sources: list[dict], root: Path, retrieved_at: str) -> dict[str, tuple[str, dict]]:
    """Per source id, the latest observed snapshot known at `retrieved_at`: (hash, parsed)."""
    keys = {_key(source) for source in sources}
    records = [record for record in load_records(root) if record["key"] in keys]
    by_hash = {record["hash"]: record for record in records}
    selected = select_as_of(records, retrieved_at)
    chosen = {
        row["key"]: row["hash"] for row in selected.to_dict("records") if row["state"] == "observed"
    }
    evidence = {}
    for source in sources:
        digest = chosen.get(_key(source))
        if digest is None:
            continue
        try:
            evidence[source["id"]] = (
                digest,
                _parse(source["kind"], by_hash[digest]["response"]),
            )
        except _Malformed:
            continue  # stored under an earlier parser that read it differently: no evidence
    return evidence


def _members(sources: list[dict], evidence: dict, as_of: str) -> list[dict]:
    """One row per cohort member known on or before `as_of`, with its identity link state."""
    members: dict[tuple[str, str], dict] = {}
    for source in sources:
        if source["kind"] != "entries" or source["id"] not in evidence:
            continue
        parsed = evidence[source["id"]][1]
        if parsed["known_on"] > as_of:
            continue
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
            }
    confirmed: dict[str, set[str]] = {}
    candidates: dict[str, set[str]] = {}
    for source in sources:
        if source["kind"] != "identity" or source["id"] not in evidence:
            continue
        for link in evidence[source["id"]][1]["links"]:
            if link["known_on"] <= as_of:
                found = confirmed if link["status"] == "confirmed" else candidates
                found.setdefault(link["source_player_id"], set()).add(link["pgatour_id"])
    rows = []
    for key in sorted(members):
        member = members[key]
        links = confirmed.get(member["source_player_id"], set())
        if len(links) == 1:
            state, pgatour_id = "linked", next(iter(links))
        elif links or member["source_player_id"] in candidates:
            state, pgatour_id = "ambiguous", None
        else:
            state, pgatour_id = "unlinked", None
        rows.append({**member, "link_state": state, "pgatour_id": pgatour_id})
    return rows


def _rounds(sources: list[dict], evidence: dict, as_of: str) -> list[dict]:
    """One row per player, event and round dated on or before `as_of`, members or not."""
    rows: dict[tuple, dict] = {}
    for source in sources:
        if source["kind"] != "rounds" or source["id"] not in evidence:
            continue
        digest, parsed = evidence[source["id"]]
        event = parsed["event"]
        for item in parsed["rounds"]:
            key = (item["player"], event["id"], item["round"])
            held = rows.get(key)
            # A round listed twice keeps its first observed score, else its first listing.
            if item["date"] > as_of or (
                held is not None and (held["state"] == "observed" or item["state"] != "observed")
            ):
                continue
            rows[key] = {
                "source_player_id": item["player"],
                "circuit": source.get("circuit"),
                "event_id": event["id"],
                "round": item["round"],
                "course": event["course"],
                "date": item["date"],
                "score": item["score"],
                "state": item["state"],
                "source_hash": digest,
            }
    return [rows[key] for key in sorted(rows, key=lambda k: (rows[k]["date"], *k))]


def _previous(root: Path) -> tuple[set[tuple], set[tuple]]:
    """The members and observed rounds the previous outputs in `root` hold."""
    members = {(row["cohort"], row["source_player_id"]) for row in _load(root / "members.json")}
    rounds = {
        (row["source_player_id"], row["event_id"], row["round"])
        for row in _load(root / "rounds.json")
        if row["state"] == "observed"
    }
    return members, rounds


def _parse(kind: str, payload) -> dict:
    """The minimal fields a payload of `kind` holds; raises _Malformed when it does not parse."""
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
                score = _score(item.get("score"))
                rounds.append(
                    {
                        "player": player_id,
                        "round": number,
                        "date": _iso_date(item.get("date"), f"{where}.date"),
                        "score": score,
                        "state": "unavailable" if score is None else "observed",
                    }
                )
        return {
            "event": {
                "id": _id(event.get("id"), "event.id"),
                "name": _text(event.get("name")),
                "course": _text(event.get("course")),
            },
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
        if source.get("kind") not in KINDS:
            raise ValueError(f"{where}: kind must be one of {list(KINDS)}")
        for name in ("id", "url") + (("cohort",) if source["kind"] == "entries" else ()):
            if not isinstance(source.get(name), str) or not source[name]:
                raise ValueError(f"{where}: needs a {name}")
        sources.append(source)
    ids = [source["id"] for source in sources]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: source ids must be unique")
    return {
        "as_of": _iso_date(manifest.get("as_of"), "as_of"),
        "extreme_rookies": frozenset(rookies),
        "sources": sources,
    }


def _key(source: dict) -> str:
    return f"cohorts/{source['kind']}/{source['url']}"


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
