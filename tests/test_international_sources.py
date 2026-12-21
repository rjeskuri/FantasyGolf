"""International and DP World Tour rounds, dated player links: `fantasygolf.sources.international`.

The contract these tests pin (docs/design.md and docs/data-source.md describe it):

`collect_international(source_manifest, snapshot_root, output_root) -> CoverageReport` reads a
source manifest (JSON, see `tests/fixtures/international/manifest.json`):

- `sources`: entries `{id, circuit, access, url, file, retrieved_at}`. `file` is the recorded
  response, relative to the manifest. A public source whose file exists is acquired: what it read
  is captured into the snapshot store under `snapshot_root` (`fantasygolf.sources.snapshots`),
  as `observed` records whose `source_url` is the entry's `url`. A source whose file is missing
  could not be acquired; a source with `access: "paid"` is never acquired, even when a file is
  there. Recorded files carry `{"event": {id, name, start_date, co_sanctioned_with}, "rounds":
  [{"player": {id, name}, round, date, score}]}`, with circuit-local event and player ids.
- `identity_links`: a JSON file `{"links": [...]}` of dated identity links (shape below).
- `min_shared_players`: a circuit sharing fewer players than this is weakly connected.

Collecting the same manifest again changes no stored snapshot and stores the same observed
records. A coverage report is written as JSON under `output_root`, with the same three fields as
the returned `CoverageReport` (each a list of mappings, or a DataFrame):

- `unavailable_sources`: one entry per source not acquired, `{source: <manifest id>,
  disposition: <non-empty reason>}`; a missing file and a paid source have different reasons.
- `incomplete_records`: one entry per acquired round with a missing field, `{source, field,
  disposition}`.
- `weak_overlap`: one entry per acquired circuit whose shared players (players linked to a
  canonical identity, and so shared with the PGA Tour and the other circuits) number fewer than
  `min_shared_players`, `{circuit, shared_players: int}`. A circuit with nothing acquired is an
  acquisition gap, never a weak-overlap entry.

`normalize_rounds(records, identity_links, decision_at) -> DataFrame` takes the snapshot records
(`load_records(snapshot_root)`), identity links and an ISO 8601 cutoff with an offset. One row
per (player, event, round) observation, in an order that does not depend on input order. The
round schema (columns these tests use; more are allowed):

- `player_id`: the canonical id from the identity link available at `decision_at`, or missing.
- `resolved`: False exactly when `player_id` is missing. Unresolved rows stay in the frame,
  flagged, with no canonical id: never attributed to a player by name.
- `player_name`: the name as the source published it.
- `circuits`: the circuits sanctioning the event (a collection: two for a co-sanctioned event).
- `event_id`: one id per real event; co-sanctioned sources of one event share it.
- `round`, `round_date`, `score`: round number, the date it was played, strokes.
- `source_urls`, `snapshot_hashes`: provenance, collections of every source URL and archived
  snapshot hash the observation came from. A co-sanctioned round is one row with both.

A round with a missing score is not an observation (it is reported in `incomplete_records`).

An identity link is `{circuit, source_player_id, player_id, evidence_url, retrieved_at,
published_at, publication_verified}`. It is available at `decision_at` with the snapshot store's
precedence: `retrieved_at <= decision_at`, else a verified `published_at <= decision_at`;
instants, not strings. A later link never resolves an earlier decision, and available links
from different evidence that disagree leave the player unresolved.

The fixture players are fictional. Arlo Fennimore (`pga:52001`) entered majors only: no PGA
Tour starts or earnings. There are two players named Sam Lee: `pga:50001` (DP World Tour
`dp-1002`, linked only from 2025-06-01) and `pga:50002` (Asian Tour `asia-9001`, linked early).
"""

# noqa: I001 until fantasygolf.sources.international exists, ruff files it under third-party.
from __future__ import annotations  # noqa: I001

import json
import shutil
from collections.abc import Iterable
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest

from fantasygolf.circuit_transfer import audit_added_inputs, fit_transfer
from fantasygolf.sources import international
from fantasygolf.sources.international import (
    CoverageReport,
    collect_international,
    normalize_rounds,
)
from fantasygolf.sources.snapshots import load_records

FIXTURES = Path(__file__).parent / "fixtures" / "international"
MANIFEST = FIXTURES / "manifest.json"
LINKS = FIXTURES / "links.json"

DECISION = "2025-03-01T12:00:00+00:00"
LATE = "2025-07-01T00:00:00+00:00"

DESERT = "https://dpwt.example.test/results/2024/desert-classic"
DPWT_HIGHVELD = "https://dpwt.example.test/results/2024/highveld-open"
SUN_HIGHVELD = "https://sunshine.example.test/tournaments/2024/highveld-open/results"
STRAITS = "https://asia.example.test/results/2024/straits-open"
CORAL = "https://australasia.example.test/results/2024/coral-coast-classic"
LAKES = "https://alps.example.test/results/2024/lakes-trophy"
SPRING = "https://jgto.example.test/results/2024/spring-open"
GULF_PAID = "https://premium-stats.example.test/feeds/2024/gulf-masters"
ACQUIRED = {DESERT, DPWT_HIGHVELD, SUN_HIGHVELD, STRAITS, CORAL, LAKES}
HIGHVELD = frozenset({DPWT_HIGHVELD, SUN_HIGHVELD})
HIGHVELD_MIRROR = "https://mirror.example.test/dpwt/2024/highveld-open"

STRAITS_ID = "asia-2024-straits-open"
SPRING_ID = "jgto-2024-spring-open"
PAID_ID = "statsfeed-2024-gulf-masters"

FENNIMORE = "pga:52001"
SAM_LEE_DP = "pga:50001"
SAM_LEE_ASIA = "pga:50002"
OKAFOR = "pga:40001"
WENDT = "pga:40002"

ROUND_COLUMNS = {
    "player_id",
    "resolved",
    "player_name",
    "circuits",
    "event_id",
    "round",
    "round_date",
    "score",
    "source_urls",
    "snapshot_hashes",
}
REPORT_FIELDS = {"unavailable_sources", "incomplete_records", "weak_overlap"}

# (source URLs, round, date, score) from the recorded files.
FENNIMORE_ROUNDS = [
    (frozenset({DESERT}), 1, "2024-01-18", 69),
    (frozenset({DESERT}), 2, "2024-01-19", 71),
    (frozenset({DESERT}), 3, "2024-01-20", 68),
    (frozenset({DESERT}), 4, "2024-01-21", 70),
    (HIGHVELD, 1, "2024-03-07", 72),
    (HIGHVELD, 2, "2024-03-08", 67),
    (HIGHVELD, 3, "2024-03-09", 70),
    (HIGHVELD, 4, "2024-03-10", 69),
]
STRAITS_SAM_LEE = [
    (frozenset({STRAITS}), 1, "2024-04-11", 70),
    (frozenset({STRAITS}), 2, "2024-04-12", 70),
    (frozenset({STRAITS}), 3, "2024-04-13", 71),
    (frozenset({STRAITS}), 4, "2024-04-14", 68),
]
DESERT_SAM_LEE = [
    (frozenset({DESERT}), 1, "2024-01-18", 74),
    (frozenset({DESERT}), 2, "2024-01-19", 75),
]
# (player, round, date, score): the co-sanctioned Highveld Open, published by both tours.
HIGHVELD_ROUNDS = [
    (FENNIMORE, 1, "2024-03-07", 72),
    (FENNIMORE, 2, "2024-03-08", 67),
    (FENNIMORE, 3, "2024-03-09", 70),
    (FENNIMORE, 4, "2024-03-10", 69),
    (OKAFOR, 1, "2024-03-07", 68),
    (OKAFOR, 2, "2024-03-08", 68),
    (OKAFOR, 3, "2024-03-09", 71),
    (OKAFOR, 4, "2024-03-10", 70),
    (WENDT, 1, "2024-03-07", 73),
    (WENDT, 2, "2024-03-08", 74),
]
UNLINKED_NAMES = {"Lachlan Pryce", "Toby Marsh", "Enzo Ravel", "Matteo Brun"}


def collect(tmp_path: Path, manifest: Path = MANIFEST):
    snapshots = tmp_path / "snapshots"
    report = collect_international(manifest, snapshots, tmp_path / "out")
    return report, load_records(snapshots)


def links() -> list[dict]:
    return json.loads(LINKS.read_text(encoding="utf-8"))["links"]


def with_link(base: list[dict], source_player_id: str, **changes) -> list[dict]:
    return [
        {**link, **changes} if link["source_player_id"] == source_player_id else dict(link)
        for link in base
    ]


def rows(frame) -> list[dict]:
    assert isinstance(frame, pd.DataFrame)
    absent = sorted(ROUND_COLUMNS - set(frame.columns))
    assert not absent, f"round schema lacks {absent}"
    return frame.to_dict("records")


def entries(value) -> list[dict]:
    if isinstance(value, pd.DataFrame):
        return value.to_dict("records")
    return [dict(item) for item in value]


def missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def members(value) -> set:
    assert isinstance(value, Iterable) and not isinstance(value, str | bytes), repr(value)
    return set(value)


def day(value) -> str:
    return pd.Timestamp(value).date().isoformat()


def obs(row: dict) -> tuple:
    return (
        frozenset(members(row["source_urls"])),
        int(row["round"]),
        day(row["round_date"]),
        int(row["score"]),
    )


def namesake_at_desert(table: list[dict]) -> list[dict]:
    """The DP World Tour Sam Lee's rounds: the only Sam Lee at the Desert Classic."""
    return [
        r for r in table if r["player_name"] == "Sam Lee" and DESERT in members(r["source_urls"])
    ]


def of_player(table: list[dict], player_id: str) -> list[dict]:
    return [r for r in table if not missing(r["player_id"]) and r["player_id"] == player_id]


def assert_unresolved(row: dict) -> None:
    assert missing(row["player_id"]), row
    assert not bool(row["resolved"]), row


def assert_resolved(row: dict, player_id: str) -> None:
    assert row["player_id"] == player_id, row
    assert bool(row["resolved"]), row


def canonical(frame) -> list[tuple]:
    out = []
    for row in rows(frame):
        cells = []
        for name in sorted(ROUND_COLUMNS):
            value = row[name]
            if isinstance(value, Iterable) and not isinstance(value, str | bytes):
                value = tuple(sorted(value))
            elif missing(value):
                value = None
            elif name == "round_date":
                value = day(value)
            cells.append(value)
        out.append(tuple(cells))
    return out


def snapshot_bytes(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def written_report(out: Path) -> dict:
    found = []
    for path in sorted(out.rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and REPORT_FIELDS <= data.keys():
            found.append(data)
    assert found, f"no JSON coverage report with {sorted(REPORT_FIELDS)} under {out}"
    return found[0]


def test_collect_captures_public_sources_and_writes_report(tmp_path):
    fixtures_before = snapshot_bytes(FIXTURES)

    report, records = collect(tmp_path)

    assert isinstance(report, CoverageReport)
    observed = [r for r in records if r["state"] == "observed"]
    assert {r["source_url"] for r in observed} == ACQUIRED
    # The paid source is never acquired, though its file is on disk; the missing one cannot be.
    assert not {r["source_url"] for r in observed} & {GULF_PAID, SPRING}

    incomplete = entries(report.incomplete_records)
    assert {(e["source"], e["field"]) for e in incomplete} == {(STRAITS_ID, "score")}
    assert all(isinstance(e["disposition"], str) and e["disposition"].strip() for e in incomplete)

    written = written_report(tmp_path / "out")
    assert {e["source"] for e in written["unavailable_sources"]} == {SPRING_ID, PAID_ID}
    assert {e["circuit"] for e in written["weak_overlap"]} == {"AUS", "ALPS"}
    assert {(e["source"], e["field"]) for e in written["incomplete_records"]} == {
        (STRAITS_ID, "score")
    }

    # Collecting again appends at most: no snapshot changes, the observed evidence is the same.
    snapshots = tmp_path / "snapshots"
    before = snapshot_bytes(snapshots)
    collect_international(MANIFEST, snapshots, tmp_path / "out")
    after = snapshot_bytes(snapshots)
    for path, content in before.items():
        assert after.get(path) == content, f"{path} was changed or removed"
    again = {r["hash"] for r in load_records(snapshots) if r["state"] == "observed"}
    assert again == {r["hash"] for r in observed}

    assert snapshot_bytes(FIXTURES) == fixtures_before, "collect wrote into the fixture directory"


def test_normalized_rounds_are_one_row_per_player_event_round(tmp_path):
    _, records = collect(tmp_path)

    table = rows(normalize_rounds(records, links(), LATE))

    # 14 Desert + 10 Highveld (20 source rows) + 11 Straits (one score missing) + 12 + 6.
    assert len(table) == 53
    keys = {
        (r["player_name"] if missing(r["player_id"]) else r["player_id"], r["event_id"], r["round"])
        for r in table
    }
    assert len(keys) == len(table), "a (player, event, round) appears twice"
    assert all(int(r["score"]) > 0 for r in table)

    every_url = set().union(*(members(r["source_urls"]) for r in table))
    assert every_url == ACQUIRED
    assert all(members(r["circuits"]) == {"DPWT"} for r in table if obs(r)[0] == {DESERT})
    assert all(members(r["circuits"]) == {"ASIA"} for r in table if obs(r)[0] == {STRAITS})

    # The round without a score is reported, not observed.
    wendt_straits = sorted(obs(r)[1:] for r in of_player(table, WENDT) if obs(r)[0] == {STRAITS})
    assert wendt_straits == [(1, "2024-04-11", 69), (2, "2024-04-12", 71), (3, "2024-04-13", 70)]

    # Players with no link at all stay unresolved; everyone linked by LATE is resolved.
    unresolved = [r for r in table if missing(r["player_id"])]
    assert {r["player_name"] for r in unresolved} == UNLINKED_NAMES
    for row in table:
        assert bool(row["resolved"]) is (not missing(row["player_id"])), row


def test_normalized_rounds_do_not_depend_on_input_order(tmp_path):
    _, records = collect(tmp_path)

    forward = normalize_rounds(records, links(), DECISION)
    backward = normalize_rounds(list(reversed(records)), list(reversed(links())), DECISION)

    assert canonical(forward) == canonical(backward)


def test_major_only_player_keeps_international_history(tmp_path):
    _, records = collect(tmp_path)

    table = rows(normalize_rounds(records, links(), DECISION))

    mine = of_player(table, FENNIMORE)
    for row in mine:
        assert_resolved(row, FENNIMORE)
        assert row["player_name"] == "Arlo Fennimore"
    # Every dated round with its real score: no zero-filled or empty record, nothing from the
    # paid feed (61, 62 at the Gulf Masters), the co-sanctioned rounds once each.
    assert sorted(obs(r) for r in mine) == sorted(FENNIMORE_ROUNDS)


def test_co_sanctioned_round_is_counted_once(tmp_path):
    _, records = collect(tmp_path)
    archive = {r["hash"]: r for r in records}

    table = rows(normalize_rounds(records, links(), DECISION))

    touching = [r for r in table if members(r["source_urls"]) & HIGHVELD]
    got = sorted(
        (r["player_id"], int(r["round"]), day(r["round_date"]), int(r["score"])) for r in touching
    )
    assert got == sorted(HIGHVELD_ROUNDS)
    for row in touching:
        assert members(row["source_urls"]) == HIGHVELD, row
        assert members(row["circuits"]) == {"DPWT", "SUN"}, row
        hashes = members(row["snapshot_hashes"])
        assert hashes <= archive.keys(), "provenance points outside the archive"
        assert {archive[h]["source_url"] for h in hashes} == HIGHVELD, row

    highveld_events = {r["event_id"] for r in touching}
    desert_events = {r["event_id"] for r in table if obs(r)[0] == {DESERT}}
    assert len(highveld_events) == 1 and len(desert_events) == 1
    assert not missing(next(iter(highveld_events)))
    assert highveld_events.isdisjoint(desert_events), "two events merged into one"


def test_later_identity_link_does_not_rewrite_cutoff(tmp_path):
    _, records = collect(tmp_path)
    cases = [
        (DECISION, None),
        # Sorts after the link as text, but is 23:00 UTC the day before.
        ("2025-06-01T01:00:00+02:00", None),
        ("2025-06-01T00:00:00Z", SAM_LEE_DP),
        # Sorts before the link as text, but is 01:00 UTC after it.
        ("2025-05-31T21:00:00-04:00", SAM_LEE_DP),
        (LATE, SAM_LEE_DP),
    ]
    first = canonical(normalize_rounds(records, links(), DECISION))
    for decision_at, want in cases:
        table = rows(normalize_rounds(records, links(), decision_at))

        namesake = namesake_at_desert(table)
        assert sorted(obs(r) for r in namesake) == sorted(DESERT_SAM_LEE), decision_at
        for row in namesake:
            if want is None:
                assert_unresolved(row)
            else:
                assert_resolved(row, want)
        # The other Sam Lee never absorbs these rounds, by name or otherwise.
        assert sorted(obs(r) for r in of_player(table, SAM_LEE_ASIA)) == sorted(STRAITS_SAM_LEE)
        if want is None:
            assert of_player(table, SAM_LEE_DP) == [], decision_at

    # Knowing the link now does not change what the earlier decision saw.
    assert canonical(normalize_rounds(records, links(), DECISION)) == first


@pytest.mark.parametrize(
    ("published_at", "verified", "want"),
    [
        pytest.param("2025-02-01T00:00:00+00:00", True, SAM_LEE_DP, id="verified-before"),
        pytest.param("2025-02-01T00:00:00+00:00", False, None, id="claimed-unverified"),
        pytest.param("2025-04-01T00:00:00+00:00", True, None, id="verified-after"),
    ],
)
def test_identity_link_publication_must_be_verified_before_decision(
    tmp_path, published_at, verified, want
):
    _, records = collect(tmp_path)
    # Retrieved on 2025-06-01, after the decision, with a publication time.
    dated = with_link(links(), "dp-1002", published_at=published_at, publication_verified=verified)

    table = rows(normalize_rounds(records, dated, DECISION))

    namesake = namesake_at_desert(table)
    assert len(namesake) == 2
    for row in namesake:
        if want is None:
            assert_unresolved(row)
        else:
            assert_resolved(row, want)


@pytest.mark.parametrize(
    ("claimed", "want"),
    [
        pytest.param(SAM_LEE_ASIA, None, id="disagree"),
        pytest.param(SAM_LEE_DP, SAM_LEE_DP, id="agree"),
    ],
)
def test_conflicting_identity_links_leave_namesake_unresolved(tmp_path, claimed, want):
    _, records = collect(tmp_path)
    # A second, independent page links the DP World Tour Sam Lee before the decision.
    second = {
        "circuit": "DPWT",
        "source_player_id": "dp-1002",
        "player_id": claimed,
        "evidence_url": "https://directory.example.test/golfers/sam-lee",
        "retrieved_at": "2025-01-10T00:00:00+00:00",
        "published_at": None,
        "publication_verified": False,
    }

    table = rows(normalize_rounds(records, [*links(), second], LATE))

    namesake = namesake_at_desert(table)
    assert len(namesake) == 2
    for row in namesake:
        if want is None:
            assert_unresolved(row)
        else:
            assert_resolved(row, want)
    assert sorted(obs(r) for r in of_player(table, SAM_LEE_ASIA)) == sorted(STRAITS_SAM_LEE)


def test_missing_source_and_disconnected_circuit_are_reported(tmp_path):
    report, _ = collect(tmp_path)

    gaps = entries(report.unavailable_sources)
    assert {g["source"] for g in gaps} == {SPRING_ID, PAID_ID}
    reasons = {g["source"]: g["disposition"] for g in gaps}
    assert all(isinstance(r, str) and r.strip() for r in reasons.values()), reasons
    assert reasons[SPRING_ID] != reasons[PAID_ID], "a missing file is not a paid source"

    # AUS shares one linked player, ALPS none; JGTO is a gap, not a disconnected circuit.
    weak = {w["circuit"]: int(w["shared_players"]) for w in entries(report.weak_overlap)}
    assert weak == {"AUS": 1, "ALPS": 0}


@pytest.mark.parametrize(
    ("threshold", "want"),
    [
        pytest.param(1, {"ALPS": 0}, id="one"),
        pytest.param(2, {"AUS": 1, "ALPS": 0}, id="two"),
    ],
)
def test_weak_overlap_threshold_comes_from_the_manifest(tmp_path, threshold, want):
    copy = tmp_path / "international"
    shutil.copytree(FIXTURES, copy)
    manifest = copy / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["min_shared_players"] = threshold
    manifest.write_text(json.dumps(data, indent=2), encoding="utf-8")

    report, _ = collect(tmp_path, manifest)

    weak = {w["circuit"]: int(w["shared_players"]) for w in entries(report.weak_overlap)}
    assert weak == want
    assert {g["source"] for g in entries(report.unavailable_sources)} == {SPRING_ID, PAID_ID}


def _usable_rounds(records, identity_links, decision_at):
    assert hasattr(international, "usable_rounds"), "missing cutoff-specific usable round report"
    return international.usable_rounds(records, identity_links, decision_at)


def _record_spring_open(tmp_path, **source_metadata):
    copy = tmp_path / "international"
    shutil.copytree(FIXTURES, copy)
    manifest = copy / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    spring = next(source for source in data["sources"] if source["id"] == SPRING_ID)
    spring.update(source_metadata, file="spring_open_acquired.json")
    manifest.write_text(json.dumps(data), encoding="utf-8")
    _, records = collect(tmp_path, manifest)
    spring_links = json.loads((copy / "spring_open_links.json").read_text(encoding="utf-8"))
    return records, [*links(), *spring_links["links"]]


def _round_keys(frame):
    return set(frame[["player_id", "event_id", "round"]].itertuples(index=False, name=None))


@pytest.mark.parametrize(
    ("published_at", "verified", "decision_at", "admitted"),
    [
        pytest.param("2025-02-15T00:00:00Z", True, DECISION, True, id="verified-publication"),
        pytest.param("2025-02-15T00:00:00Z", False, DECISION, False, id="claimed-publication"),
        pytest.param("2025-04-01T00:00:00Z", True, DECISION, False, id="later-publication"),
        pytest.param(
            "2025-02-15T00:00:00Z", False, "2025-05-01T00:00:00Z", True, id="from-retrieval"
        ),
    ],
)
def test_usable_round_report_counts_dated_verified_links(
    tmp_path, published_at, verified, decision_at, admitted
):
    _, original = collect(tmp_path / "original")
    records, identities = _record_spring_open(
        tmp_path / "expanded",
        retrieved_at="2025-05-01T00:00:00Z",
        published_at=published_at,
        publication_verified=verified,
    )

    base, _ = _usable_rounds(original, links(), decision_at)
    expanded, by_circuit = _usable_rounds(records, identities, decision_at)
    new_rounds = expanded.loc[expanded["source_urls"].map(lambda urls: SPRING in urls)]
    assert _round_keys(base) <= _round_keys(expanded)
    assert len(expanded) - len(base) == len(new_rounds) == (2 if admitted else 0)
    if admitted:
        assert {(r["player_id"], obs(r)) for r in rows(new_rounds)} == {
            (FENNIMORE, (frozenset({SPRING}), 1, "2024-03-28", 70)),
            ("pga:53001", (frozenset({SPRING}), 2, "2024-03-30", 69)),
        }
        assert new_rounds["state"].eq("observed").all()
        assert new_rounds["cohort"].isna().all()
        assert new_rounds["course"].isna().all()
        expected = {
            "acquired_rows": 4,
            "usable_observations": 2,
            "unknown_dates": 1,
            "conflicting_results": 0,
            "unresolved_links": 1,
            "shared_players": 1,
        }
        assert {field: by_circuit["JGTO"][field] for field in expected} == expected
    else:
        spring_counts = by_circuit.get("JGTO", {})
        assert spring_counts.get("usable_observations", 0) == 0
        assert spring_counts.get("shared_players", 0) == 0

    fit_before = decision_at[:10]
    audit = audit_added_inputs(base, new_rounds, fit_before=fit_before)
    gained = audit.players.loc[audit.players["gained_observed"] > 0]
    assert dict(zip(gained["player_id"], gained["gained_observed"], strict=True)) == (
        {FENNIMORE: 1, "pga:53001": 1} if admitted else {}
    )
    model = fit_transfer(expanded, fit_before=fit_before)
    if admitted:
        assert model.circuits.loc["JGTO", "overlap_status"] == "weak"
        assert model.circuits.loc["JGTO", "shared_players"] == 1
        isolated = fit_transfer(new_rounds, fit_before=fit_before)
        assert isolated.circuits.loc["JGTO", "overlap_status"] == "disconnected"
    else:
        assert "JGTO" not in model.circuits.index


def test_suspended_round_is_not_dated_by_schedule_guess(tmp_path):
    records, identities = _record_spring_open(tmp_path)
    normalized = rows(normalize_rounds(records, identities, DECISION))
    # The event has a start date and another player has a date for round two.
    spring = [r for r in of_player(normalized, FENNIMORE) if SPRING in r["source_urls"]]
    suspended = [r for r in spring if r["round"] == 2]
    assert len(suspended) == 1
    assert suspended[0]["score"] == 68
    assert missing(suspended[0]["round_date"])

    usable, by_circuit = _usable_rounds(records, identities, DECISION)
    assert by_circuit["JGTO"]["unknown_dates"] == 1
    assert by_circuit["JGTO"]["unresolved_links"] == 1
    assert sorted(
        obs(r) for r in of_player(rows(usable), FENNIMORE) if SPRING in r["source_urls"]
    ) == [(frozenset({SPRING}), 1, "2024-03-28", 70)]


def test_linked_co_sanctioned_round_reaches_transfer_once(tmp_path):
    _, records = collect(tmp_path)
    usable, _ = _usable_rounds(records, links(), DECISION)
    is_highveld = usable["source_urls"].map(lambda urls: bool(HIGHVELD.intersection(urls)))
    joint = usable.loc[is_highveld]
    assert sorted((r["player_id"], *obs(r)[1:]) for r in rows(joint)) == sorted(HIGHVELD_ROUNDS)
    hashes = {r["hash"] for r in records if r["source_url"] in HIGHVELD}
    for row in rows(joint):
        assert members(row["source_urls"]) == HIGHVELD
        assert members(row["snapshot_hashes"]) == hashes

    model = fit_transfer(usable, fit_before="2025-03-01")
    assert model.circuits.loc["DPWT+SUN", "shared_players"] == 3
    assert "SUN" not in model.circuits.index
    audit = audit_added_inputs(usable.loc[~is_highveld], joint, fit_before="2025-03-01")
    gained = audit.players.loc[audit.players["gained_observed"] > 0]
    assert dict(zip(gained["player_id"], gained["gained_observed"], strict=True)) == {
        FENNIMORE: 4,
        OKAFOR: 4,
        WENDT: 2,
    }


@pytest.mark.parametrize(("field", "incompatible"), [("score", 73), ("date", "2024-03-08")])
def test_later_links_and_conflicting_scores_cannot_inflate_gains(tmp_path, field, incompatible):
    copy = tmp_path / "international"
    shutil.copytree(FIXTURES, copy)
    manifest = copy / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    partner = next(source for source in data["sources"] if source["url"] == SUN_HIGHVELD)
    original_manifest = copy / "original.json"
    original_manifest.write_text(
        json.dumps({**data, "sources": [s for s in data["sources"] if s != partner]}),
        encoding="utf-8",
    )
    _, original = collect(tmp_path / "original", original_manifest)

    response = copy / partner["file"]
    board = json.loads(response.read_text(encoding="utf-8"))
    round_one = next(
        r for r in board["rounds"] if r["player"]["id"] == "sun-501" and r["round"] == 1
    )
    round_one[field] = incompatible
    response.write_text(json.dumps(board), encoding="utf-8")
    _, expanded = collect(tmp_path / "expanded", manifest)

    base, _ = _usable_rounds(original, links(), DECISION)
    early, counts = _usable_rounds(expanded, links(), DECISION)
    contested = (FENNIMORE, "DPWT:E2024-011+SUN:SS-24-07", 1)
    assert contested in _round_keys(base)
    assert _round_keys(early) == _round_keys(base) - {contested}
    assert len(early) == len(base) - 1
    assert counts["DPWT"]["conflicting_results"] == 1
    assert counts["DPWT"]["unresolved_links"] == 2

    later, later_counts = _usable_rounds(expanded, links(), LATE)
    assert sorted(obs(r) for r in of_player(rows(later), SAM_LEE_DP)) == sorted(DESERT_SAM_LEE)
    assert _round_keys(early) <= _round_keys(later)
    assert len(later) == len(early) + 2
    assert contested not in _round_keys(later)
    assert later_counts["DPWT"]["conflicting_results"] == 1
    assert later_counts["DPWT"]["unresolved_links"] == 0


def _collect_cutoff_report(tmp_path, manifest=MANIFEST):
    out = tmp_path / "out"
    report = collect_international(manifest, tmp_path / "snapshots", out, decision_at=DECISION)
    cutoff = json.loads((out / "international_usable_rounds.json").read_text(encoding="utf-8"))
    rounds = pd.read_json(StringIO(json.dumps(cutoff["rounds"])), orient="table")
    return report, cutoff["by_circuit"], rounds


def test_exported_co_sanctioned_rounds_fit_with_pga_reference(tmp_path):
    _, _, exported = _collect_cutoff_report(tmp_path)
    highveld = exported.loc[exported["source_urls"].map(lambda urls: bool(HIGHVELD & set(urls)))]
    reference = pd.DataFrame(
        [
            {
                "player_id": OKAFOR,
                "circuit": "PGAT",
                "event_id": "PGAT:reference",
                "round": 1,
                "round_date": "2024-02-01",
                "score": 65,
                "resolved": True,
                "state": "observed",
            }
        ]
    )
    fit_day = DECISION[:10]

    audit = audit_added_inputs(reference, highveld, fit_before=fit_day).players
    audit = audit.set_index("player_id")
    assert audit["gained_observed"].to_dict() == {FENNIMORE: 4, OKAFOR: 4, WENDT: 2}

    model = fit_transfer(pd.concat([reference, highveld], ignore_index=True), fit_before=fit_day)
    assert set(model.circuits.index) == {"PGAT", "DPWT+SUN"}
    assert model.circuits["shared_players"].to_dict() == {"PGAT": 1, "DPWT+SUN": 1}
    assert model.circuits.loc["DPWT+SUN", "overlap_status"] == "weak"
    assert model.circuits.loc["DPWT+SUN", "offset"] > model.circuits.loc["PGAT", "offset"]
    unadjusted = (65 + 68 + 68 + 71 + 70) / 5
    assert audit.loc[OKAFOR, "added_score"] != pytest.approx(unadjusted)


def _highveld_mirror_manifest(tmp_path, *, conflicting):
    copy = tmp_path / "international"
    shutil.copytree(FIXTURES, copy)
    manifest = copy / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    primary = next(source for source in data["sources"] if source["url"] == DPWT_HIGHVELD)
    sun = next(source for source in data["sources"] if source["url"] == SUN_HIGHVELD)
    mirror = {**primary, "id": "highveld-mirror", "url": HIGHVELD_MIRROR, "file": "mirror.json"}
    board = json.loads((copy / primary["file"]).read_text(encoding="utf-8"))
    data["sources"] = [primary, mirror]
    if conflicting:
        contested = next(
            r for r in board["rounds"] if r["player"]["id"] == "dp-1001" and r["round"] == 1
        )
        contested["score"] = 73
        # Only DPWT declares the partnership. SUN cannot publish the disputed round on its own.
        response = copy / sun["file"]
        sun_board = json.loads(response.read_text(encoding="utf-8"))
        sun_board["event"]["co_sanctioned_with"] = []
        response.write_text(json.dumps(sun_board), encoding="utf-8")
        data["sources"].append(sun)
    (copy / mirror["file"]).write_text(json.dumps(board), encoding="utf-8")
    manifest.write_text(json.dumps(data), encoding="utf-8")
    return manifest


def test_agreeing_same_circuit_mirrors_keep_both_provenances(tmp_path):
    manifest = _highveld_mirror_manifest(tmp_path, conflicting=False)
    report, coverage, usable = _collect_cutoff_report(tmp_path, manifest)

    urls = {DPWT_HIGHVELD, HIGHVELD_MIRROR}
    hashes = {source["url"]: source["snapshot_hash"] for source in report.acquired_sources}
    assert hashes.keys() == urls
    assert len(set(hashes.values())) == 2
    assert coverage["DPWT"]["acquired_rows"] == 20
    assert coverage["DPWT"]["usable_observations"] == 10
    assert coverage["DPWT"]["conflicting_results"] == 0
    observed = rows(usable)
    assert sorted((r["player_id"], *obs(r)[1:]) for r in observed) == sorted(HIGHVELD_ROUNDS)
    for row in observed:
        assert (members(row["source_urls"]), members(row["snapshot_hashes"])) == (
            urls,
            set(hashes.values()),
        )


def test_same_circuit_mirror_conflict_blocks_co_sanctioned_round(tmp_path):
    manifest = _highveld_mirror_manifest(tmp_path, conflicting=True)
    _, coverage, usable = _collect_cutoff_report(tmp_path, manifest)

    assert coverage["DPWT"]["acquired_rows"] == 20
    assert coverage["SUN"]["acquired_rows"] == 10
    assert coverage["DPWT"]["conflicting_results"] == coverage["SUN"]["conflicting_results"] == 1
    assert coverage["SUN"]["usable_observations"] == 9
    assert sorted((r["player_id"], *obs(r)[1:]) for r in rows(usable)) == sorted(
        set(HIGHVELD_ROUNDS) - {(FENNIMORE, 1, "2024-03-07", 72)}
    )
    audit = audit_added_inputs(usable.iloc[:0], usable, fit_before=DECISION[:10])
    assert audit.players.set_index("player_id")["gained_observed"].to_dict() == {
        FENNIMORE: 3,
        OKAFOR: 4,
        WENDT: 2,
    }


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        pytest.param("date", "2024-03", id="partial-date"),
        pytest.param("date", "2024-02-30", id="impossible-date"),
        pytest.param("score", 0, id="zero-score"),
        pytest.param("score", 70.5, id="fractional-score"),
        pytest.param("score", "WD", id="withdrawal"),
        pytest.param("round", 0, id="zero-round"),
        pytest.param("round", 1.5, id="fractional-round"),
    ],
)
def test_malformed_evidence_is_acquired_but_excluded(tmp_path, field, invalid):
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    spring = next(source for source in data["sources"] if source["id"] == SPRING_ID)
    spring["file"] = "spring_open_acquired.json"
    data.update(sources=[spring], identity_links="spring_open_links.json")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    shutil.copyfile(FIXTURES / data["identity_links"], tmp_path / data["identity_links"])
    board = json.loads((FIXTURES / spring["file"]).read_text(encoding="utf-8"))
    bad, control = board["rounds"][0], board["rounds"][3]
    bad[field] = invalid
    board["rounds"] = [bad, control]
    (tmp_path / spring["file"]).write_text(json.dumps(board), encoding="utf-8")

    report, coverage, usable = _collect_cutoff_report(tmp_path, manifest)

    spring_counts = coverage["JGTO"]
    assert spring_counts["acquired_rows"] == 2
    assert spring_counts["usable_observations"] == 1
    assert [(r["player_id"], obs(r)) for r in rows(usable)] == [
        ("pga:53001", (frozenset({SPRING}), 2, "2024-03-30", 69))
    ]
    assert spring_counts["unresolved_links"] == 0
    field_reported = any(
        entry["source"] == SPRING_ID and entry["field"] == field and entry["disposition"].strip()
        for entry in entries(report.incomplete_records)
    )
    assert field_reported or (field == "date" and spring_counts["unknown_dates"] == 1)
