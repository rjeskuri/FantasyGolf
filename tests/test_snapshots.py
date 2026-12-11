"""Immutable decision-time evidence: `fantasygolf.sources.snapshots`.

The contract these tests pin (see docs/design.md):

`capture(root, record) -> str` stores one evidence snapshot under `root` and returns its content
hash (64 hex characters). A record is a dict with:

- `key`: what the evidence is about, e.g. `"R2026010/player:46046/status"`.
- `source_url`: where it came from.
- `request`: `{"method", "url", "params", "headers"}`; headers (and so every authentication
  value) never reach disk and never change a hash.
- `response`: the raw JSON body; `value`: what the evidence parser read from it.
- `state`: `"observed"`, `"absent"` (the source says explicitly there is none) or
  `"unavailable"` (the retrieval failed).
- `published_at`, `publication_verified`: when the source says it was published, and whether
  independent evidence (a verified archive) attests that time.
- `retrieved_at`: when we captured it. `effective_from`, `effective_to`: the interval the fact
  applies to; it never makes evidence available earlier.
- `parser_version`.

Timestamps are ISO 8601 with an offset and compare as instants. The same record captured again
returns the same hash and stores nothing new; any change of content (value, response, retrieval
time) is a new version beside the old one, which stays byte for byte.

`load_records(root) -> list[dict]` returns every stored snapshot: the sanitized record plus
`hash`, `request_sha256` and `response_sha256`.

`select_as_of(records, decision_at) -> DataFrame` has one row per key, in an order that does not
depend on the input order, with columns `key`, `state`, `value`, `hash`, `availability`. A
record is available at `decision_at` when `retrieved_at <= decision_at` (availability
`"captured"`), or else when `publication_verified` and `published_at <= decision_at`
(`"reconstructed"`); otherwise it is retrospective and ignored. Per source the latest available
record wins; sources that disagree make the key `"unresolved"`; a key with no available record is
`"unobserved"` with no hash or value.

`freeze_selection(root, decision_at, selected) -> Path` writes a JSON manifest under `root`:
`{"decision_at": ..., "selected": [{"key", "hash", "state", "value", "availability"}, ...]}`. A
manifest, once written, never changes.
"""

# noqa: I001 until fantasygolf.sources.snapshots exists, ruff files it under third-party imports.
from __future__ import annotations  # noqa: I001

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fantasygolf.sources.snapshots import capture, freeze_selection, load_records, select_as_of

ROOT = Path(__file__).resolve().parents[1]
PGATOUR = "https://orchestrator.pgatour.com/graphql"
OTHER = "https://www.example.test/field-list"
DECISION = "2026-01-17T12:00:00+00:00"
JAN10 = "2026-01-10T09:00:00+00:00"
JAN12 = "2026-01-12T09:00:00+00:00"
JAN15 = "2026-01-15T09:00:00+00:00"
JAN16 = "2026-01-16T00:00:00+00:00"
JAN18 = "2026-01-18T09:00:00+00:00"
JAN19 = "2026-01-19T09:00:00+00:00"
SCHEFFLER = "R2026010/player:46046/status"
MCILROY = "R2026010/player:28237/status"


def rec(
    key: str,
    value,
    *,
    retrieved_at: str,
    source_url: str = PGATOUR,
    state: str = "observed",
    published_at: str | None = None,
    publication_verified: bool = False,
    effective_from: str | None = None,
    effective_to: str | None = None,
    headers: dict | None = None,
    params: dict | None = None,
    response: dict | None = None,
) -> dict:
    return {
        "key": key,
        "source_url": source_url,
        "request": {
            "method": "GET",
            "url": source_url,
            "params": params if params is not None else {"tournament": "R2026010"},
            "headers": headers if headers is not None else {},
        },
        "response": response if response is not None else {"status": value, "key": key},
        "value": value,
        "state": state,
        "published_at": published_at,
        "publication_verified": publication_verified,
        "retrieved_at": retrieved_at,
        "effective_from": effective_from,
        "effective_to": effective_to,
        "parser_version": "status-v1",
    }


def missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def by_key(frame) -> dict[str, dict]:
    rows = frame.to_dict("records")
    assert len(rows) == len({row["key"] for row in rows}), "one row per key"
    return {row["key"]: row for row in rows}


def snapshot_bytes(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def manifest_rows(path: Path) -> tuple[str, dict[str, tuple]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = {
        row["key"]: (row["hash"], row["value"], row["state"], row["availability"])
        for row in data["selected"]
    }
    return data["decision_at"], rows


def test_select_as_of_preserves_frozen_decision(tmp_path):
    root = tmp_path / "snapshots"
    first = capture(root, rec(SCHEFFLER, "entered", retrieved_at=JAN10))
    second = capture(root, rec(MCILROY, "entered", retrieved_at=JAN12))

    selected = select_as_of(load_records(root), DECISION)
    manifest = freeze_selection(root, DECISION, selected)

    assert manifest.is_file() and manifest.resolve().is_relative_to(root.resolve())
    expected = {
        SCHEFFLER: (first, "entered", "observed", "captured"),
        MCILROY: (second, "entered", "observed", "captured"),
    }
    assert manifest_rows(manifest) == (DECISION, expected)
    frozen = manifest.read_bytes()

    # A withdrawal published and retrieved after the decision, backdated to take effect before it.
    later = capture(
        root,
        rec(
            SCHEFFLER,
            "withdrawn",
            retrieved_at=JAN18,
            published_at=JAN18,
            publication_verified=True,
            effective_from=JAN16,
        ),
    )
    # A correction whose earlier publication is verified: legitimately knowable at the decision.
    reconstructed = capture(
        root,
        rec(
            MCILROY,
            "withdrawn",
            retrieved_at=JAN19,
            published_at=JAN15,
            publication_verified=True,
            effective_from=JAN15,
        ),
    )
    assert len({first, second, later, reconstructed}) == 4

    assert manifest.read_bytes() == frozen
    assert manifest_rows(manifest) == (DECISION, expected)

    reselected = by_key(select_as_of(load_records(root), DECISION))
    assert (reselected[SCHEFFLER]["hash"], reselected[SCHEFFLER]["value"]) == (first, "entered")
    assert (reselected[MCILROY]["hash"], reselected[MCILROY]["availability"]) == (
        reconstructed,
        "reconstructed",
    )

    # Freezing the new selection for the same decision never rewrites the earlier manifest.
    try:
        again = freeze_selection(root, DECISION, select_as_of(load_records(root), DECISION))
    except (FileExistsError, ValueError):
        again = None
    assert again != manifest
    assert manifest.read_bytes() == frozen

    stored = {row["hash"]: row["value"] for row in load_records(root)}
    assert stored[first] == "entered" and stored[later] == "withdrawn"


@pytest.mark.parametrize(
    ("decision_at", "published_at", "verified", "want_value", "want_availability"),
    [
        pytest.param(DECISION, JAN18, True, "entered", "captured", id="published-after"),
        pytest.param(DECISION, JAN15, False, "entered", "captured", id="claimed-unverified"),
        pytest.param(DECISION, None, False, "entered", "captured", id="no-publication-time"),
        pytest.param(DECISION, JAN15, True, "withdrawn", "reconstructed", id="verified-before"),
        pytest.param(JAN19, None, False, "withdrawn", "captured", id="retrieved-before-later-cut"),
    ],
)
def test_backdated_correction_requires_predecision_availability(
    tmp_path, decision_at, published_at, verified, want_value, want_availability
):
    root = tmp_path / "snapshots"
    original = capture(root, rec(SCHEFFLER, "entered", retrieved_at=JAN10))
    correction = capture(
        root,
        rec(
            SCHEFFLER,
            "withdrawn",
            retrieved_at=JAN18,
            published_at=published_at,
            publication_verified=verified,
            effective_from=JAN16,
        ),
    )

    row = by_key(select_as_of(load_records(root), decision_at))[SCHEFFLER]

    want_hash = correction if want_value == "withdrawn" else original
    assert (row["state"], row["value"], row["hash"], row["availability"]) == (
        "observed",
        want_value,
        want_hash,
        want_availability,
    )


def missing_states_records() -> list[dict]:
    return [
        rec("absent", None, retrieved_at=JAN10, state="absent", response={"players": []}),
        rec("failed", None, retrieved_at=JAN10, state="unavailable", response={"error": 503}),
        # Only retrieved after the decision, without verified earlier publication.
        rec("unobserved", "entered", retrieved_at=JAN18, published_at=JAN15),
        rec("conflict", "entered", retrieved_at=JAN10),
        rec("conflict", "withdrawn", retrieved_at=JAN12, source_url=OTHER),
        rec("agree", "entered", retrieved_at=JAN10),
        rec("agree", "entered", retrieved_at=JAN12, source_url=OTHER),
        rec("revised", "entered", retrieved_at=JAN10),
        rec("revised", "withdrawn", retrieved_at=JAN12),
    ]


def test_missing_states_and_conflicts_remain_distinct(tmp_path):
    root = tmp_path / "snapshots"
    hashes = [capture(root, record) for record in missing_states_records()]

    rows = by_key(select_as_of(load_records(root), DECISION))

    assert {key: row["state"] for key, row in rows.items()} == {
        "absent": "absent",
        "failed": "unavailable",
        "unobserved": "unobserved",
        "conflict": "unresolved",
        "agree": "observed",
        "revised": "observed",
    }
    assert rows["absent"]["hash"] == hashes[0] and missing(rows["absent"]["value"])
    assert rows["failed"]["hash"] == hashes[1] and missing(rows["failed"]["value"])
    assert missing(rows["unobserved"]["hash"]) and missing(rows["unobserved"]["value"])
    assert rows["agree"]["value"] == "entered"
    # The same source revising its answer is a newer version, not a conflict.
    assert (rows["revised"]["value"], rows["revised"]["hash"]) == ("withdrawn", hashes[8])


def test_selection_is_deterministic_across_record_order(tmp_path):
    root = tmp_path / "snapshots"
    for record in missing_states_records():
        capture(root, record)
    records = load_records(root)

    forward = select_as_of(records, DECISION).reset_index(drop=True)
    backward = select_as_of(list(reversed(records)), DECISION).reset_index(drop=True)

    assert forward.to_dict("records") == backward.to_dict("records")


@pytest.mark.parametrize(
    ("retrieved_at", "want_state"),
    [
        # Sorts before the cutoff as text, but 13:00 UTC is after it.
        pytest.param("2026-01-17T08:00:00-05:00", "unobserved", id="behind-utc-after"),
        # Sorts after the cutoff as text, but 11:00 UTC is before it.
        pytest.param("2026-01-17T13:00:00+02:00", "observed", id="ahead-of-utc-before"),
        pytest.param("2026-01-17T12:00:00Z", "observed", id="exactly-at-cutoff"),
    ],
)
def test_cutoff_compares_instants_not_strings(tmp_path, retrieved_at, want_state):
    root = tmp_path / "snapshots"
    capture(root, rec(SCHEFFLER, "entered", retrieved_at=retrieved_at))

    row = by_key(select_as_of(load_records(root), DECISION))[SCHEFFLER]

    assert row["state"] == want_state


def test_snapshot_round_trip_is_immutable_and_sanitized(tmp_path):
    root = tmp_path / "snapshots"
    secrets = {
        "Authorization": "Bearer fake-SECRET-TOKEN-123",
        "x-api-key": "SECRET-API-KEY-456",
        "Cookie": "session=SECRET-COOKIE-789",
    }
    record = rec(
        SCHEFFLER,
        "entered",
        retrieved_at=JAN10,
        published_at=JAN10,
        effective_from=JAN10,
        effective_to=JAN19,
        headers=secrets,
    )

    first = capture(root, record)
    assert isinstance(first, str) and len(first) == 64 and int(first, 16) >= 0
    before = snapshot_bytes(root)
    assert before, "capture wrote nothing"

    assert capture(root, dict(record)) == first
    assert capture(root, {**record, "request": {**record["request"], "headers": {}}}) == first
    assert len(load_records(root)) == 1

    changed = capture(root, {**record, "value": "withdrawn", "response": {"status": "withdrawn"}})
    other_params = capture(root, {**record, "request": {**record["request"], "params": {"t": 2}}})
    assert len({first, changed, other_params}) == 3

    after = snapshot_bytes(root)
    for path, content in before.items():
        assert path in after, f"{path} was removed"
        assert after[path].startswith(content), f"{path} was overwritten"

    stored = {row["hash"]: row for row in load_records(root)}
    assert set(stored) == {first, changed, other_params}
    original = stored[first]
    for field in (
        "key",
        "source_url",
        "value",
        "state",
        "published_at",
        "retrieved_at",
        "effective_from",
        "effective_to",
        "parser_version",
    ):
        assert original[field] == record[field], field
    assert "headers" not in original.get("request", {})
    for name in ("request_sha256", "response_sha256"):
        assert len(original[name]) == 64 and int(original[name], 16) >= 0, name
    assert stored[changed]["request_sha256"] == original["request_sha256"]
    assert stored[changed]["response_sha256"] != original["response_sha256"]
    assert stored[other_params]["request_sha256"] != original["request_sha256"]
    assert stored[other_params]["response_sha256"] == original["response_sha256"]

    every_byte = b"".join(snapshot_bytes(root).values())
    for value in secrets.values():
        assert value.encode() not in every_byte
    assert b"SECRET" not in every_byte


def test_snapshots_module_does_not_import_analytics():
    code = (
        "import sys, fantasygolf.sources.snapshots\n"
        "print('\\n'.join(sorted(m for m in sys.modules if m.startswith('fantasygolf'))))"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60
    )
    assert done.returncode == 0, done.stderr[-2000:]
    allowed = {"fantasygolf", "fantasygolf.fetch", "fantasygolf.config", "fantasygolf.sources"}
    loaded = set(done.stdout.split())
    extra = {m for m in loaded if m not in allowed and not m.startswith("fantasygolf.sources.")}
    assert extra == set()


def test_design_doc_documents_the_snapshot_interface():
    design = ROOT / "docs" / "design.md"
    assert design.is_file()
    text = design.read_text(encoding="utf-8")
    for name in (
        "capture",
        "load_records",
        "select_as_of",
        "freeze_selection",
        "retrieved_at",
        "published_at",
        "reconstructed",
        "retrospective",
    ):
        assert name in text, name
