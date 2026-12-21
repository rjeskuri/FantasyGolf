"""International and DP World Tour rounds with dated player links.

`collect_international` reads a source manifest, captures every acquired public source into the
snapshot store and writes a coverage report. `normalize_rounds` turns the archived records into
one row per (player, event, round) observation at a decision cutoff, resolving circuit-local
player ids only through identity links available at that cutoff. docs/design.md describes the
round schema and the deduplication contract; docs/data-source.md the manifest and the sources.

This module imports no local analytics code beyond the snapshot store.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from fantasygolf.sources.snapshots import capture, load_records, select_as_of

KEY_PREFIX = "international/"
PARSER_VERSION = "international-rounds-v1"
REPORT_NAME = "international_coverage.json"
USABLE_REPORT_NAME = "international_usable_rounds.json"
# Every link, whatever its date: the coverage report's view of the evidence, never a decision's.
ALL_EVIDENCE = "9999-12-31T23:59:59+00:00"
ROUND_FIELDS = ("player_id", "player_name", "round", "date", "score")
# Fields required for a round to appear in the normalized frame.
REQUIRED = ("player_id", "round", "score")
COLUMNS = [
    "player_id",
    "resolved",
    "player_name",
    "source_player_ids",
    "circuits",
    "event_id",
    "event_name",
    "round",
    "round_date",
    "score",
    "source_urls",
    "snapshot_hashes",
]


@dataclass(frozen=True)
class CoverageReport:
    """What a collection acquired and what it could not; every list holds plain mappings."""

    min_shared_players: int
    acquired_sources: list[dict]
    unavailable_sources: list[dict]
    incomplete_records: list[dict]
    weak_overlap: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)


def collect_international(
    source_manifest: Path, snapshot_root: Path, output_root: Path, *, decision_at: str | None = None
) -> CoverageReport:
    """Capture each acquired public source as an observed snapshot, then write the report.

    Rerunning the same manifest captures the same records, so the store gains nothing new.
    With a cutoff, also write coverage and transfer-ready rows from the archive at that instant.
    """
    manifest_path = Path(source_manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    links = _read_links(base, manifest.get("identity_links"))
    threshold = int(manifest["min_shared_players"])
    acquired, unavailable, incomplete = [], [], []
    players: dict[str, set[str]] = {}
    for source in sorted(manifest["sources"], key=lambda source: source["id"]):
        reason = _unavailable_reason(base, source)
        if reason is not None:
            unavailable.append(
                {
                    "source": source["id"],
                    "circuit": source["circuit"],
                    "url": source["url"],
                    "disposition": reason,
                }
            )
            continue
        path = base / source["file"]
        body = json.loads(path.read_text(encoding="utf-8"))
        value = _parse(source["circuit"], body, path)
        digest = capture(Path(snapshot_root), _record(source, body, value))
        acquired.append(
            {
                "source": source["id"],
                "circuit": source["circuit"],
                "url": source["url"],
                "event_id": value["event"]["id"],
                "rounds": len(value["rounds"]),
                "snapshot_hash": digest,
            }
        )
        incomplete.extend(_incomplete(source["id"], value))
        players.setdefault(source["circuit"], set()).update(
            r["player_id"] for r in value["rounds"] if not _blank(r["player_id"])
        )
    linked = _resolve_links(links, ALL_EVIDENCE)
    weak = []
    for circuit in sorted(players):
        shared = {linked[(circuit, p)] for p in players[circuit] if (circuit, p) in linked}
        if len(shared) < threshold:
            weak.append(
                {
                    "circuit": circuit,
                    "shared_players": len(shared),
                    "players": len(players[circuit]),
                }
            )
    report = CoverageReport(threshold, acquired, unavailable, incomplete, weak)
    out = Path(output_root)
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    (out / REPORT_NAME).write_text(text, encoding="utf-8")
    if decision_at is not None:
        rounds, coverage = usable_rounds(load_records(snapshot_root), links, decision_at)
        cutoff_report = {
            "decision_at": decision_at,
            "by_circuit": coverage,
            "min_shared_players": threshold,
            "weak_overlap": [
                {"circuit": circuit, "shared_players": counts["shared_players"]}
                for circuit, counts in coverage.items()
                if counts["shared_players"] < threshold
            ],
            "rounds": json.loads(rounds.to_json(orient="table", index=False)),
        }
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out, delete=False) as temp:
            pending = Path(temp.name)
            try:
                json.dump(cutoff_report, temp, indent=2, ensure_ascii=False)
                temp.write("\n")
                temp.close()
                pending.replace(out / USABLE_REPORT_NAME)
            finally:
                pending.unlink(missing_ok=True)
    return report


def normalize_rounds(
    records: list[dict], identity_links: list[dict], decision_at: str
) -> pd.DataFrame:
    """One row per (player, event, round) observation from the evidence available at the cutoff.

    Round documents are selected with the snapshot store's `select_as_of`; co-sanctioned sources
    of one event share an `event_id`, and their rounds merge into one row when both resolve to
    the same canonical player. The result does not depend on input order.
    """
    linked = _resolve_links(identity_links, decision_at)
    rows, _, _ = _cutoff_rounds(records, linked, decision_at)
    return _round_frame(rows)


def usable_rounds(
    records: list[dict], identity_links: list[dict], decision_at: str
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Linked, dated transfer observations and coverage by publishing circuit at the cutoff."""
    linked = _resolve_links(identity_links, decision_at)
    rows, conflicts, publications = _cutoff_rounds(records, linked, decision_at)

    coverage = {
        circuit: dict.fromkeys(
            (
                "acquired_rows",
                "usable_observations",
                "unknown_dates",
                "conflicting_results",
                "unresolved_links",
                "shared_players",
            ),
            0,
        )
        for circuit in sorted({d["value"]["circuit"] for d in publications})
    }
    for document in publications:
        circuit = document["value"]["circuit"]
        counts = coverage[circuit]
        for entry in document["value"]["rounds"]:
            counts["acquired_rows"] += 1
            counts["unknown_dates"] += _played_date(entry["date"]) is None
            counts["unresolved_links"] += (circuit, entry["player_id"]) not in linked
    for circuits in conflicts.values():
        for circuit in circuits:
            coverage[circuit]["conflicting_results"] += 1

    frame = _round_frame(rows)
    cutoff_day = pd.Timestamp(datetime.fromisoformat(decision_at).astimezone(UTC).date())
    usable = frame.loc[frame["resolved"].eq(True) & frame["round_date"].le(cutoff_day)].copy()
    publishers = {document["hash"]: document["value"]["circuit"] for document in publications}
    circuit_counts = usable.groupby("player_id")["circuits"].nunique()
    shared = {circuit: set() for circuit in coverage}
    for row in usable.itertuples(index=False):
        for circuit in {publishers[digest] for digest in row.snapshot_hashes}:
            coverage[circuit]["usable_observations"] += 1
            if circuit_counts[row.player_id] > 1:
                shared[circuit].add(row.player_id)
    for circuit, players in shared.items():
        coverage[circuit]["shared_players"] = len(players)
    return usable.assign(
        circuit=usable["circuits"].str.join("+"), state="observed", cohort=None, course=None
    ), coverage


def _cutoff_rounds(records: list[dict], linked: dict, decision_at: str) -> tuple[list, dict, list]:
    ours = [record for record in records if str(record["key"]).startswith(KEY_PREFIX)]
    documents = _observed_documents(ours, decision_at)
    publications = documents
    if len({(r["key"], r["source_url"]) for r in ours}) > len({r["key"] for r in ours}):
        # Keep every latest observed publication, but admit rows only for keys where the
        # snapshot selector found agreement across sources.
        publications = _observed_documents(ours, decision_at, per_url=True)
        admitted = {document["key"] for document in documents}
        documents = [document for document in publications if document["key"] in admitted]

    # Use the same event identity for admitted rows and conflicts. A withheld publication can
    # carry the only declaration linking its event to a co-sanctioning circuit.
    events = _events([document["value"] for document in publications])
    rows, conflicts = _merge_rounds(documents, linked, events)
    if len(publications) > len(documents):
        _, conflicts = _merge_rounds(publications, linked, events)
    return [row for key, row in rows.items() if key not in conflicts], conflicts, publications


def _observed_documents(
    records: list[dict], decision_at: str, *, per_url: bool = False
) -> list[dict]:
    by_hash = {record["hash"]: record for record in records}
    if per_url:
        records = [{**r, "key": json.dumps((r["key"], r["source_url"]))} for r in records]
    selected = select_as_of(records, decision_at)
    return [
        by_hash[digest]
        for digest, state in zip(selected["hash"], selected["state"], strict=True)
        if state == "observed"
    ]


def _merge_rounds(documents: list[dict], linked: dict, events: dict) -> tuple[dict, dict]:
    groups: dict[tuple, list[tuple[dict, dict]]] = {}
    for document in documents:
        value = document["value"]
        circuit = value["circuit"]
        event_id = events[(circuit, value["event"]["id"])][0]
        for entry in value["rounds"]:
            number = _positive_integer(entry["round"])
            score = _positive_integer(entry["score"])
            if _blank(entry["player_id"]) or number is None or score is None:
                continue
            player_id = linked.get((circuit, entry["player_id"]))
            # Unlinked rounds keep their circuit-local identity: never merged by name.
            who = (player_id,) if player_id else (None, circuit, entry["player_id"])
            evidence = {**entry, "date": _played_date(entry["date"]), "score": score}
            groups.setdefault((who, event_id, number), []).append((document, evidence))
    rows, conflicts = {}, {}
    for key, members in groups.items():
        who, event_id, number = key
        row = _row(who[0], event_id, number, members, events)
        if row is None:
            conflicts[key] = {document["value"]["circuit"] for document, _ in members}
        else:
            rows[key] = row
    return rows, conflicts


def _round_frame(rows) -> pd.DataFrame:
    ordered = sorted(
        rows,
        key=lambda r: (r["event_id"], r["round"], r["player_id"] or "", r["source_player_ids"]),
    )
    frame = pd.DataFrame(ordered, columns=COLUMNS)
    frame["round_date"] = pd.array(frame["round_date"], dtype="datetime64[s]")
    return frame


def _row(player_id, event_id: str, number: int, members: list, events: dict) -> dict | None:
    """The observation for one group, or None when its sources disagree on the score or date."""
    scores = {entry["score"] for _, entry in members}
    dates = {entry["date"] for _, entry in members if entry["date"] is not None}
    if len(scores) > 1 or len(dates) > 1:
        return None
    names = {entry["player_name"] for _, entry in members if not _blank(entry["player_name"])}
    titles = {d["value"]["event"]["name"] for d, _ in members if d["value"]["event"]["name"]}
    first = members[0][0]["value"]
    return {
        "player_id": player_id,
        "resolved": player_id is not None,
        "player_name": min(names) if names else None,
        "source_player_ids": tuple(
            sorted({f"{d['value']['circuit']}:{entry['player_id']}" for d, entry in members})
        ),
        "circuits": events[(first["circuit"], first["event"]["id"])][1],
        "event_id": event_id,
        "event_name": min(titles) if titles else None,
        "round": number,
        "round_date": dates.pop() if dates else None,
        "score": scores.pop(),
        "source_urls": tuple(sorted({d["source_url"] for d, _ in members})),
        "snapshot_hashes": tuple(sorted({d["hash"] for d, _ in members})),
    }


def _events(values: list[dict]) -> dict[tuple[str, str], tuple[str, tuple[str, ...]]]:
    """(circuit, circuit event id) -> (event id, sanctioning circuits) for every known event.

    Co-sanctioning declarations join circuit events into one real event, named by its members.
    """
    graph: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for value in values:
        own = (value["circuit"], value["event"]["id"])
        graph.setdefault(own, set())
        for partner in value["event"]["co_sanctioned_with"]:
            other = (partner["circuit"], partner["event_id"])
            graph[own].add(other)
            graph.setdefault(other, set()).add(own)
    events = {}
    for start in sorted(graph):
        if start in events:
            continue
        component, stack = set(), [start]
        while stack:
            node = stack.pop()
            if node not in component:
                component.add(node)
                stack.extend(graph[node] - component)
        members = sorted(component)
        identity = (
            "+".join(f"{circuit}:{event}" for circuit, event in members),
            tuple(sorted({circuit for circuit, _ in members})),
        )
        events.update(dict.fromkeys(members, identity))
    return events


def _resolve_links(links: list[dict], decision_at: str) -> dict[tuple[str, str], str]:
    """(circuit, source player id) -> canonical id, from the links available at `decision_at`.

    Links are evidence like any snapshot, so the store's `select_as_of` chooses them: the latest
    available link per evidence URL wins, and evidence that disagrees leaves the player unlinked.
    """
    identities, evidence = {}, []
    for link in links:
        identity = (link["circuit"], str(link["source_player_id"]))
        key = json.dumps(identity)
        identities[key] = identity
        evidence.append(
            {
                "key": key,
                "source_url": link["evidence_url"],
                "state": "observed",
                "value": link["player_id"],
                "retrieved_at": link["retrieved_at"],
                "published_at": link.get("published_at"),
                "publication_verified": bool(link.get("publication_verified")),
                "hash": hashlib.sha256(
                    json.dumps(link, sort_keys=True, default=str).encode("utf-8")
                ).hexdigest(),
            }
        )
    selected = select_as_of(evidence, decision_at)
    return {
        identities[key]: value
        for key, state, value in zip(
            selected["key"], selected["state"], selected["value"], strict=True
        )
        if state == "observed" and value
    }


def _read_links(base: Path, name: str | None) -> list[dict]:
    if not name:
        return []
    return json.loads((base / name).read_text(encoding="utf-8"))["links"]


def _unavailable_reason(base: Path, source: dict) -> str | None:
    """Why a source is not acquired, or None when it is: public with a recorded response."""
    access = source.get("access") or "unknown"
    if access != "public":
        return source.get("disposition") or (
            f"{access} access: never acquired; only public sources are collected"
        )
    file = source.get("file")
    if not file or not (base / file).is_file():
        where = f" at {file}" if file else ""
        return source.get("disposition") or f"no recorded response{where}: not acquired"
    return None


def _parse(circuit: str, body: dict, path: Path) -> dict:
    """The recorded response as rounds with circuit-local ids; another shape raises ValueError."""
    try:
        event = body["event"]
        return {
            "circuit": circuit,
            "event": {
                "id": str(event["id"]),
                "name": event.get("name"),
                "start_date": event.get("start_date"),
                "co_sanctioned_with": [
                    {"circuit": partner["circuit"], "event_id": str(partner["event_id"])}
                    for partner in event.get("co_sanctioned_with") or []
                ],
            },
            "rounds": [
                {
                    "player_id": _text(entry["player"].get("id")),
                    "player_name": entry["player"].get("name"),
                    "round": entry.get("round"),
                    "date": entry.get("date"),
                    "score": entry.get("score"),
                }
                for entry in body["rounds"]
            ],
        }
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{path}: not a recorded round file ({error!r})") from error


def _record(source: dict, body: dict, value: dict) -> dict:
    return {
        "key": f"{KEY_PREFIX}{value['circuit']}/{value['event']['id']}",
        "source_url": source["url"],
        "request": {"method": "GET", "url": source["url"]},
        "response": body,
        "value": value,
        "state": "observed",
        "published_at": source.get("published_at"),
        "publication_verified": bool(source.get("publication_verified")),
        "retrieved_at": source["retrieved_at"],
        "effective_from": None,
        "effective_to": None,
        "parser_version": PARSER_VERSION,
    }


def _incomplete(source_id: str, value: dict) -> list[dict]:
    """One disposition per missing or invalid field of an acquired round."""
    entries = []
    for entry in value["rounds"]:
        for name in ROUND_FIELDS:
            if _blank(entry[name]):
                if name in REQUIRED:
                    disposition = (
                        f"round excluded: no {name} published, so it is not an observation"
                    )
                else:
                    disposition = f"round kept with an empty {name}"
            elif name in ("round", "score") and _positive_integer(entry[name]) is None:
                disposition = f"round excluded: invalid {name}, expected a positive integer"
            elif name == "date" and _played_date(entry[name]) is None:
                disposition = "round kept with an unknown date: expected a valid YYYY-MM-DD date"
            else:
                continue
            entries.append(
                {
                    "source": source_id,
                    "event_id": value["event"]["id"],
                    "source_player_id": entry["player_id"],
                    "round": entry["round"],
                    "field": name,
                    "disposition": disposition,
                }
            )
    return entries


def _positive_integer(value) -> int | None:
    """Parse integral JSON numbers and numeric strings that fit in an int64 column."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        number = Decimal(value)
    except InvalidOperation:
        return None
    if number.is_finite() and 0 < number <= 2**63 - 1 and number == number.to_integral_value():
        return int(number)
    return None


def _played_date(value) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        played = date.fromisoformat(value)
    except ValueError:
        return None
    return played if played.isoformat() == value else None


def _text(value) -> str | None:
    return None if value is None else str(value)


def _blank(value) -> bool:
    return value is None or value == ""
