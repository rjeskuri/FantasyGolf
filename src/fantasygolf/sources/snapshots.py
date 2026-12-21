"""Immutable decision-time evidence: append-only snapshots, selection at a cutoff, frozen manifests.

`RawCache` (fetch.py) keeps the current response for a request and overwrites it; this store keeps
every version. Each snapshot is content-addressed under `<root>/records/<hash[:2]>/<hash>.json`
and created exclusively, so a file once written never changes. A decision's selection is frozen
under `<root>/manifests/<decision UTC>.json`, also created exclusively; only a cutoff still ahead
of the wall clock has a provisional manifest that `freeze_provisional_selection` may replace.
docs/design.md describes the timestamp precedence and the record schema.

This module imports no local analytics code: only the standard library and pandas.
"""

import hashlib
import json
import math
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

STATES = frozenset({"observed", "absent", "unavailable"})
# Every field a record carries; anything else is refused so nothing unexpected reaches disk.
RECORD_FIELDS = (
    "key",
    "source_url",
    "request",
    "response",
    "value",
    "state",
    "published_at",
    "publication_verified",
    "retrieved_at",
    "effective_from",
    "effective_to",
    "parser_version",
)
# The request fields a snapshot stores; headers (and so every authentication value) never do.
REQUEST_FIELDS = ("method", "url", "params", "body")
OPTIONAL_TIMES = ("published_at", "effective_from", "effective_to")
COLUMNS = ["key", "state", "value", "hash", "availability"]
DERIVED = ("hash", "request_sha256", "response_sha256")


def capture(root: Path, record: dict) -> str:
    """Store one snapshot and return its content hash; an identical capture writes nothing."""
    stored = _sanitize(record)
    digest = _sha256(stored)
    path = _record_path(Path(root), digest)
    if not path.exists():
        payload = {
            **stored,
            "request_sha256": _sha256(stored["request"]),
            "response_sha256": _sha256(stored["response"]),
        }
        _write_exclusive(path, _dumps(payload))
    return digest


def load_records(root: Path) -> list[dict]:
    """Every stored snapshot with its `hash`; a file whose content no longer matches its name
    raises ValueError, so a tampered archive is never read silently."""
    base = Path(root) / "records"
    if not base.is_dir():
        return []
    records = []
    for path in sorted(base.glob("*/*.json")):
        records.append(_read_record(path))
    return records


def _read_record(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    digest = _sha256({name: payload[name] for name in RECORD_FIELDS})
    if digest != path.stem or any(
        payload.get(f"{key}_sha256") != _sha256(payload[key]) for key in ("request", "response")
    ):
        raise ValueError(f"{path}: snapshot content hash mismatch")
    return {**payload, "hash": digest}


def read_selection(path: Path, decision_at: str) -> tuple[bytes, list[dict], dict]:
    """Verify the frozen rows against their referenced records and return usable observations."""
    raw = path.read_bytes()
    cutoff = _instant(decision_at, "decision_at")
    try:
        manifest = json.loads(raw)
        if _instant(manifest["decision_at"], "decision_at") != cutoff:
            raise ValueError("draft evidence decision_at differs from the run cutoff")
        rows, seen, observed = manifest["selected"], set(), {}
        if not isinstance(rows, list):
            raise ValueError("draft evidence selected must be a list")
        for row in rows:
            key, digest = row["key"], row["hash"]
            if not isinstance(key, str) or not key or key in seen or set(row) != set(COLUMNS):
                raise ValueError("draft evidence has an invalid or repeated selection key")
            seen.add(key)
            if digest is None:
                if row["state"] not in ("unobserved", "unresolved") or any(
                    row[name] is not None for name in ("value", "availability")
                ):
                    raise ValueError(f"{key}: invalid selection row without a reference")
                continue
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"{key}: invalid snapshot hash")
            record = _read_record(_record_path(path.parent.parent, digest))
            selected = select_as_of([record], decision_at).iloc[0].to_dict()
            if _canonical(selected) != _canonical(row):
                raise ValueError(f"{key}: selection row differs from its eligible snapshot")
            start, end = (record[name] for name in ("effective_from", "effective_to"))
            effective = (not start or _instant(start, "effective_from") <= cutoff) and (
                not end or cutoff < _instant(end, "effective_to")
            )
            if row["state"] == "observed" and effective:
                observed[key] = row["value"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path}: malformed draft evidence") from exc
    return raw, rows, observed


def select_as_of(records: list[dict], decision_at: str) -> pd.DataFrame:
    """One row per key with the evidence available at `decision_at` (inclusive), ordered by key."""
    cutoff = _instant(decision_at, "decision_at")
    keys: dict[str, dict[str, list]] = {}
    for record in records:
        sources = keys.setdefault(record["key"], {})
        available = _availability(record, cutoff)
        if available is not None:
            sources.setdefault(record["source_url"], []).append((*available, record))
    rows = [_select_key(key, keys[key]) for key in sorted(keys)]
    return pd.DataFrame(rows, columns=COLUMNS, dtype=object)


def freeze_selection(root: Path, decision_at: str, selected) -> Path:
    """Write the selection's manifest once; a different selection for the same decision raises
    FileExistsError, and the same selection again returns the existing manifest."""
    path, content = _manifest(Path(root), decision_at, selected)
    try:
        _write_exclusive(path, content)
    except FileExistsError:
        if not _same_manifest(path, content):
            raise
    return path


def freeze_provisional_selection(root: Path, decision_at: str, selected) -> Path:
    """`freeze_selection`, except that while `decision_at` is still later than the wall clock the
    manifest is provisional: a different selection replaces it atomically. Once the cutoff has
    passed it is write-once, and a different selection raises FileExistsError."""
    if _instant(decision_at, "decision_at") <= datetime.now(UTC):
        return freeze_selection(root, decision_at, selected)
    path, content = _manifest(Path(root), decision_at, selected)
    if not _same_manifest(path, content):
        _write_replace(path, content)
    return path


def _same_manifest(path: Path, content: str) -> bool:
    """The same cutoff can be supplied in another offset without rewriting the manifest."""
    if not path.is_file():
        return False
    current = path.read_text(encoding="utf-8")
    if current == content:
        return True
    previous, proposed = json.loads(current), json.loads(content)
    return _stamp(previous["decision_at"]) == _stamp(proposed["decision_at"]) and _canonical(
        previous["selected"]
    ) == _canonical(proposed["selected"])


def _manifest(root: Path, decision_at: str, selected) -> tuple[Path, str]:
    """A selection's manifest path and content; every non-null hash must be in the archive."""
    _instant(decision_at, "decision_at")
    rows = selected.to_dict("records") if isinstance(selected, pd.DataFrame) else list(selected)
    entries = []
    for row in sorted(rows, key=lambda row: row["key"]):
        entry = {name: _missing_to_none(row.get(name)) for name in COLUMNS}
        if entry["hash"] is not None and not _record_path(root, entry["hash"]).is_file():
            raise ValueError(f"{entry['key']}: snapshot {entry['hash']} is not in the archive")
        entries.append(entry)
    content = _dumps({"decision_at": decision_at, "selected": entries})
    return root / "manifests" / f"{_stamp(decision_at)}.json", content


def _sanitize(record: dict) -> dict:
    """The record as stored: known fields only, request without headers, timestamps checked."""
    unknown = set(record) - set(RECORD_FIELDS)
    if unknown:
        raise ValueError(f"unknown record fields: {sorted(unknown)}")
    absent = [name for name in RECORD_FIELDS if name not in record]
    if absent:
        raise ValueError(f"record is missing fields: {absent}")
    if record["state"] not in STATES:
        raise ValueError(f"state must be one of {sorted(STATES)}, not {record['state']!r}")
    _instant(record["retrieved_at"], "retrieved_at")
    for name in OPTIONAL_TIMES:
        if record[name] is not None:
            _instant(record[name], name)
    if record["publication_verified"] and record["published_at"] is None:
        raise ValueError("publication_verified needs a published_at")
    request = record["request"]
    stored = {name: record[name] for name in RECORD_FIELDS}
    stored["publication_verified"] = bool(record["publication_verified"])
    stored["request"] = {name: request[name] for name in REQUEST_FIELDS if name in request}
    return stored


def _availability(record: dict, cutoff: datetime) -> tuple[datetime, str] | None:
    """When and how the record was knowable at the cutoff, or None when it is retrospective.

    Retrieval comes first; a verified publication can make it knowable earlier; `effective_from`
    never does.
    """
    retrieved = _instant(record["retrieved_at"], "retrieved_at")
    if retrieved <= cutoff:
        return retrieved, "captured"
    if record.get("publication_verified") and record.get("published_at"):
        published = _instant(record["published_at"], "published_at")
        if published <= cutoff:
            return published, "reconstructed"
    return None


def _select_key(key: str, sources: dict[str, list]) -> dict:
    """The row for one key from each source's latest available record."""
    winners = []
    for candidates in sources.values():
        # A failed retrieval says nothing about the fact, so it never displaces evidence.
        informative = [c for c in candidates if c[2]["state"] != "unavailable"] or candidates
        winners.append(max(informative, key=_recency))
    if not winners:
        return {
            "key": key,
            "state": "unobserved",
            "value": None,
            "hash": None,
            "availability": None,
        }
    informative = [w for w in winners if w[2]["state"] != "unavailable"] or winners
    answers = {_canonical((w[2]["state"], w[2]["value"])) for w in informative}
    if len(answers) > 1:
        return {
            "key": key,
            "state": "unresolved",
            "value": None,
            "hash": None,
            "availability": None,
        }
    _, availability, record = max(informative, key=_recency)
    value = record["value"] if record["state"] == "observed" else None
    return {
        "key": key,
        "state": record["state"],
        "value": value,
        "hash": record["hash"],
        "availability": availability,
    }


def _recency(candidate: tuple) -> tuple:
    """Latest availability first, then latest retrieval, then the hash as a stable tie-break."""
    at, _, record = candidate
    return at, _instant(record["retrieved_at"], "retrieved_at"), record["hash"]


def _instant(text: str, name: str) -> datetime:
    """An ISO 8601 timestamp with an offset, as an aware datetime."""
    try:
        moment = datetime.fromisoformat(text)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name}: not an ISO 8601 timestamp: {text!r}") from error
    if moment.tzinfo is None:
        raise ValueError(f"{name}: timestamp needs an offset: {text!r}")
    return moment


def _stamp(decision_at: str) -> str:
    return _instant(decision_at, "decision_at").astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def _missing_to_none(value):
    return None if isinstance(value, float) and math.isnan(value) else value


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(value) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _dumps(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n"


def _record_path(root: Path, digest: str) -> Path:
    return root / "records" / digest[:2] / f"{digest}.json"


def _write_exclusive(path: Path, content: str) -> None:
    """Write a complete file at `path`, or raise FileExistsError if one is already there.

    The content goes to a temp file first and is hard-linked into place, so no reader ever sees a
    partial file and an existing file is never replaced.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.link(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _write_replace(path: Path, content: str) -> None:
    """Write a complete file at `path`, replacing any there: a temp file, then an atomic rename,
    so no reader ever sees a partial file. Only a provisional manifest is ever replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
