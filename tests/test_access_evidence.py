"""Dated access and purse evidence: `fantasygolf.sources.access`.

The contract these tests pin (docs/design.md documents it; README and docs/data-source.md describe
acquisition and refresh). Evidence is stored through `fantasygolf.sources.snapshots`; there is no
second store.

Command:

    python -m fantasygolf.sources.access refresh --manifest SOURCES.json \\
        --decision-at CUTOFF --output-root EVIDENCE

`main(argv) -> int` runs the same command in process (argv without the program name) and returns
its exit code. The exit code is 0 when the refresh ran, also when sources are missing, 404 or in
conflict: those are coverage dispositions, never blockers. `CUTOFF` is ISO 8601 with an explicit
UTC offset; a naive timestamp or a bare date is refused with a non-zero exit before anything is
written. The cutoff may lie in the future, so the January 17 draft refresh runs now from recorded
responses and again on the day with the same command: until the cutoff has passed (by the wall
clock at the run), its frozen selection is provisional and a re-run with newer evidence replaces it.

Manifest (`SOURCES.json`):

    {"sources": [{
        "source": "pga-field-R2027010",   # unique name, reported in coverage rows
        "kind": "field",                  # field | leaderboard | membership | routes | purse
        "event": "R2027010",              # every kind but membership
        "tour": "R",                      # membership only
        "url": "https://...",             # each snapshot's source_url
        "replay": [{                      # recorded responses, replayed offline
            "retrieved_at": "2027-01-05T15:00:00+00:00",
            "status": 200,                # the recorded HTTP status
            "body": {...},                # or "file": a path relative to the manifest's folder
            "published_at": null,         # optional, with "publication_verified": false
        }],
    }]}

A source with a `replay` list never touches the network: every recorded response is captured with
its own `retrieved_at` and publication time, whatever the cutoff, and selection at the cutoff
decides what counts (snapshots' timestamp precedence). `"replay": []` is a configured source with
no recorded response. A source without `replay` is fetched live, retrieved now.

Bodies by kind (status 200):

- `field`: the event page's dehydrated state, `{"queries": [{"queryKey": ["field", ...],
  "state": {"data": {"id": EVENT, "players": [{"id"}], "alternates": [{"id"}]}}}]}`. `players` is
  the published (listed) field and `alternates` the alternates: commitments, never starts. Each
  version is a new snapshot; a player missing from a later version has withdrawn.
- `leaderboard`: the same shape with a `leaderboard` query, `{"tournamentId": EVENT, "players":
  [{"id", "kind": "player", "scoringData": {"position", "rounds": [{"display"}]}}]}`. Only a
  round-one score, a finishing position (`"T12"`, `"3"`) or `"CUT"` proves a start; `"WD"`
  without a round-one score does not. Starts are outcomes.
- `membership`: a tour's priority ranking, `{"tourCode", "year", "categories": [{"displayName",
  "players": [{"playerId"}]}]}`.
- `routes`: an event's documented qualification routes and hard exclusions,
  `{"routes": [{"rule", "players": [ids]} | {"rule", "membership": TOUR}],
  "exclusions": [{"rule", "players": [ids]}]}`. A membership route is held by every member of
  that tour.
- `purse`: `{"purse": "$20,000,000"}`; the evidence value is whole dollars (20000000). A null
  purse is `absent`, never 0.

A 404 or any other failed response is a failed retrieval, never a value. Sources for the same
event and kind feed one evidence key, so publications that disagree make it `unresolved`.

Outputs under `--output-root`:

- The snapshot store itself: `load_records(output_root)` reads every capture, with `source_url`
  the source's `url` and `retrieved_at` the recorded one. Earlier versions stay byte for byte.
- The frozen selection, `freeze_selection(output_root, CUTOFF, ...)` under `manifests/`, one per
  cutoff. A re-run whose selection is the same leaves it byte for byte. While the cutoff is still
  later than now the selection is provisional: a re-run whose selection differs replaces it and the
  cutoff's reports, and exits 0. Once the cutoff has passed, a re-run whose selection differs is
  refused: exit 1, the frozen selection and its reports unchanged. Either way earlier snapshot
  records stay byte for byte. The tests stay clear of the clock: "not yet passed" is a 2099 cutoff
  and "passed" a 2026-01-17 one.
- `coverage/*.csv`: one row per manifest source and decision, columns `decision_at`, `source`,
  `event`, `kind`, `disposition` (more allowed). Dispositions: `observed` (available at the cutoff,
  also through a verified earlier publication), `absent` (the source says there is none),
  `not_found` (a 404), `unavailable` (another failed retrieval), `conflict` (sources for the same
  key disagree), `retrospective` (captured only after the cutoff, without a verified earlier
  publication) and `missing` (no recorded response at all).
- `access/*.csv`: one row per event and player named by the evidence selected for that event at
  the cutoff (a membership route names every member), columns `decision_at`, `event`, `player`,
  `status`, `basis` (more allowed). The first status that applies: `started` (a start on the
  event's leaderboard); `excluded` (a hard exclusion in that event's routes; `basis` names the
  source and the rule, and it applies to that event only); `listed`; `alternate`; `possible` (a
  documented route; `basis` names the rule). Missing tour membership, absence from a field list
  and a conditional route never make a player `excluded`.
"""

# noqa: I001 until fantasygolf.sources.access exists, ruff files it under third-party imports.
from __future__ import annotations  # noqa: I001

import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from fantasygolf.sources.access import main
from fantasygolf.sources.snapshots import load_records, select_as_of

ROOT = Path(__file__).resolve().parents[1]
REGULAR = "R2027010"
MAJOR = "R2027014"

# Offsets differ on purpose: every time compares as an instant.
JAN05 = "2027-01-05T15:00:00+00:00"
FIRST_CUT = "2027-01-08T12:00:00-05:00"
JAN12 = "2027-01-12T15:00:00+00:00"
DRAFT = "2027-01-17T12:00:00-05:00"
JAN20 = "2027-01-20T15:00:00+00:00"
JAN26 = "2027-01-26T23:00:00+00:00"
LATE = "2027-01-31T12:00:00-05:00"
# The wall clock decides whether a cutoff has passed; each stays on its side of it.
PASSED = "2026-01-17T12:00:00-05:00"
NOT_YET = "2099-01-17T12:00:00-05:00"

SCHEFFLER = "46046"
MCILROY = "28237"
SCHAUFFELE = "48081"
RAHM = "46970"
ABERG = "52955"
MORIKAWA = "50525"


def page(query: str, data: dict) -> dict:
    """A pgatour.com page's dehydrated state holding one query."""
    event = data.get("id") or data.get("tournamentId")
    return {"queries": [{"queryKey": [query, {"tournamentId": event}], "state": {"data": data}}]}


def field_page(event: str, listed, alternates=()) -> dict:
    data = {
        "id": event,
        "players": [{"id": player} for player in listed],
        "alternates": [{"id": player} for player in alternates],
    }
    return page("field", data)


def leaderboard_page(event: str, results: dict[str, tuple[str, list[str]]]) -> dict:
    players = [
        {
            "id": player,
            "kind": "player",
            "scoringData": {"position": position, "rounds": [{"display": r} for r in rounds]},
        }
        for player, (position, rounds) in results.items()
    ]
    return page("leaderboard", {"tournamentId": event, "players": players})


def response(retrieved_at: str, body=None, *, status: int = 200, **publication) -> dict:
    return {"retrieved_at": retrieved_at, "status": status, "body": body, **publication}


def source(name: str, kind: str, *responses, event=None, tour=None, url=None) -> dict:
    entry = {
        "source": name,
        "kind": kind,
        "url": url or f"https://evidence.test/{name}",
        "replay": list(responses),
    }
    if event is not None:
        entry["event"] = event
    if tour is not None:
        entry["tour"] = tour
    return entry


def write_manifest(path: Path, *sources: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sources": list(sources)}, indent=2), encoding="utf-8")
    return path


def refresh(manifest: Path, decision_at: str, out: Path) -> int:
    argv = [
        "refresh",
        "--manifest",
        str(manifest),
        "--decision-at",
        decision_at,
        "--output-root",
        str(out),
    ]
    try:
        return main(argv)
    except SystemExit as stop:
        if stop.code is None:
            return 0
        return stop.code if isinstance(stop.code, int) else 1


def instant(text: str) -> datetime:
    moment = datetime.fromisoformat(text)
    assert moment.tzinfo is not None, f"naive timestamp {text!r}"
    return moment


def report(out: Path, name: str, decision_at: str) -> list[dict]:
    cutoff = instant(decision_at)
    rows = []
    for path in sorted((out / name).glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            rows += [row for row in csv.DictReader(handle) if instant(row["decision_at"]) == cutoff]
    assert rows, f"no {name} rows for {decision_at}"
    return rows


def coverage(out: Path, decision_at: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for row in report(out, "coverage", decision_at):
        assert rows.get(row["source"], row) == row, f"two coverage rows for {row['source']}"
        rows[row["source"]] = row
    return rows


def statuses(out: Path, decision_at: str) -> dict[tuple[str, str], dict]:
    rows: dict[tuple[str, str], dict] = {}
    for row in report(out, "access", decision_at):
        key = (row["event"], row["player"])
        assert rows.get(key, row)["status"] == row["status"], f"two statuses for {key}"
        rows[key] = row
    return rows


def event_statuses(out: Path, decision_at: str, event: str) -> dict[str, str]:
    table = statuses(out, decision_at)
    return {player: row["status"] for (e, player), row in table.items() if e == event}


def frozen(out: Path, decision_at: str) -> Path:
    cutoff = instant(decision_at)
    found = [
        path
        for path in sorted((out / "manifests").glob("*.json"))
        if instant(json.loads(path.read_text(encoding="utf-8"))["decision_at"]) == cutoff
    ]
    assert len(found) == 1, f"one frozen selection for {decision_at}, found {found}"
    return found[0]


def records_from(out: Path, url: str) -> list[dict]:
    return [record for record in load_records(out) if record["source_url"] == url]


def files(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_refresh_preserves_versions_and_offline_selection(tmp_path):
    out = tmp_path / "evidence"
    url = "https://www.pgatour.test/tournaments/R2027010/field"
    early = response(JAN05, field_page(REGULAR, [SCHEFFLER, MCILROY]))
    # Scheffler withdrew and Aberg committed between the two captures.
    later = response(JAN12, field_page(REGULAR, [MCILROY, ABERG]))
    first = write_manifest(
        tmp_path / "input" / "first.json",
        source("field", "field", early, event=REGULAR, url=url),
    )
    both = write_manifest(
        tmp_path / "input" / "sources.json",
        source("field", "field", early, later, event=REGULAR, url=url),
    )

    assert refresh(first, FIRST_CUT, out) == 0
    assert len(records_from(out, url)) == 1
    first_selection = frozen(out, FIRST_CUT)
    first_bytes = first_selection.read_bytes()
    archive = files(out / "records")
    assert event_statuses(out, FIRST_CUT, REGULAR) == {SCHEFFLER: "listed", MCILROY: "listed"}

    assert refresh(both, DRAFT, out) == 0
    versions = records_from(out, url)
    assert sorted(instant(r["retrieved_at"]) for r in versions) == [instant(JAN05), instant(JAN12)]
    for path, content in archive.items():
        assert path.read_bytes() == content, f"{path} changed"
    assert event_statuses(out, DRAFT, REGULAR) == {MCILROY: "listed", ABERG: "listed"}

    # Replaying both recorded versions at the first cutoff selects only the earlier one.
    assert refresh(both, FIRST_CUT, out) == 0
    assert len(records_from(out, url)) == 2
    assert frozen(out, FIRST_CUT) == first_selection
    assert first_selection.read_bytes() == first_bytes
    assert event_statuses(out, FIRST_CUT, REGULAR) == {SCHEFFLER: "listed", MCILROY: "listed"}

    earlier = {r["hash"] for r in versions if instant(r["retrieved_at"]) == instant(JAN05)}
    keys = {r["key"] for r in versions}
    chosen = {
        row["hash"]
        for row in select_as_of(load_records(out), FIRST_CUT).to_dict("records")
        if row["key"] in keys and isinstance(row["hash"], str)
    }
    assert chosen and chosen <= earlier


@pytest.mark.parametrize(
    ("decision_at", "replaced"),
    [
        pytest.param(NOT_YET, True, id="cutoff-not-yet-passed"),
        pytest.param(PASSED, False, id="cutoff-passed"),
    ],
)
def test_rerun_replaces_a_differing_selection_only_until_the_cutoff_passes(
    tmp_path, decision_at, replaced
):
    out = tmp_path / "evidence"
    field_url = "https://www.pgatour.test/tournaments/R2027010/field"
    purse_url = "https://www.pgatour.test/tournaments/R2027010/purse"
    # Both captures precede both cutoffs: only whether the cutoff has passed differs.
    early_at, later_at = "2026-01-05T15:00:00+00:00", "2026-01-12T15:00:00+00:00"
    field_early = response(early_at, field_page(REGULAR, [SCHEFFLER, MCILROY]))
    # A late WD: Scheffler withdrew and Aberg got in.
    field_later = response(later_at, field_page(REGULAR, [MCILROY, ABERG]))
    purse_early = response(early_at, {"purse": None})
    purse_later = response(later_at, {"purse": "$20,000,000"})
    first = write_manifest(
        tmp_path / "input" / "first.json",
        source("field", "field", field_early, event=REGULAR, url=field_url),
        source("purse", "purse", purse_early, event=REGULAR, url=purse_url),
    )
    second = write_manifest(
        tmp_path / "input" / "second.json",
        source("field", "field", field_early, field_later, event=REGULAR, url=field_url),
        source("purse", "purse", purse_early, purse_later, event=REGULAR, url=purse_url),
    )

    assert refresh(first, decision_at, out) == 0
    first_bytes = frozen(out, decision_at).read_bytes()
    archive = files(out / "records")
    assert event_statuses(out, decision_at, REGULAR) == {SCHEFFLER: "listed", MCILROY: "listed"}
    assert coverage(out, decision_at)["purse"]["disposition"] == "absent"

    assert refresh(second, decision_at, out) == (0 if replaced else 1)

    for path, content in archive.items():
        assert path.read_bytes() == content, f"{path} changed"
    held = {record["hash"]: record for record in load_records(out)}
    keys = {record["source_url"]: record["key"] for record in held.values()}
    selection = frozen(out, decision_at)
    assert (selection.read_bytes() == first_bytes) is not replaced
    selected = {row["key"]: row for row in json.loads(selection.read_text("utf-8"))["selected"]}
    expected_at = instant(later_at if replaced else early_at)
    for url in (field_url, purse_url):
        row = selected[keys[url]]
        assert instant(held[row["hash"]]["retrieved_at"]) == expected_at, url
    if replaced:
        assert selected[keys[purse_url]]["value"] == 20_000_000
    # The cutoff's reports follow its frozen selection.
    assert event_statuses(out, decision_at, REGULAR) == (
        {MCILROY: "listed", ABERG: "listed"}
        if replaced
        else {SCHEFFLER: "listed", MCILROY: "listed"}
    )
    assert coverage(out, decision_at)["purse"]["disposition"] == (
        "observed" if replaced else "absent"
    )


def test_commitment_alternate_and_start_are_distinct(tmp_path):
    out = tmp_path / "evidence"
    field = source(
        "field",
        "field",
        response(
            JAN05,
            field_page(REGULAR, [SCHEFFLER, MCILROY, SCHAUFFELE], alternates=[ABERG, MORIKAWA]),
        ),
        event=REGULAR,
    )
    results = {
        SCHEFFLER: ("T12", ["68", "70", "69", "71"]),  # listed, finished
        MCILROY: ("WD", []),  # listed, withdrew before round one
        SCHAUFFELE: ("WD", ["77"]),  # listed, a round-one score, then withdrew
        ABERG: ("CUT", ["74", "75"]),  # an alternate who got in
    }  # Morikawa: an alternate never on the leaderboard
    board = source(
        "leaderboard",
        "leaderboard",
        response(JAN26, leaderboard_page(REGULAR, results)),
        event=REGULAR,
    )
    manifest = write_manifest(tmp_path / "input" / "sources.json", field, board)

    # The outcome is captured first; the draft refresh then reads the same store.
    assert refresh(manifest, LATE, out) == 0
    assert refresh(manifest, DRAFT, out) == 0

    assert event_statuses(out, DRAFT, REGULAR) == {
        SCHEFFLER: "listed",
        MCILROY: "listed",
        SCHAUFFELE: "listed",
        ABERG: "alternate",
        MORIKAWA: "alternate",
    }
    assert coverage(out, DRAFT)["leaderboard"]["disposition"] == "retrospective"

    late = event_statuses(out, LATE, REGULAR)
    assert {player: late.get(player) for player in (SCHEFFLER, SCHAUFFELE, ABERG, MORIKAWA)} == {
        SCHEFFLER: "started",
        SCHAUFFELE: "started",
        ABERG: "started",
        MORIKAWA: "alternate",
    }
    assert late.get(MCILROY) != "started"
    assert coverage(out, LATE)["leaderboard"]["disposition"] == "observed"
    assert records_from(out, board["url"]), "the start is kept in the archive"


def test_conditional_major_route_survives_missing_tour_membership(tmp_path):
    out = tmp_path / "evidence"
    owgr = "Top 50 in the Official World Golf Ranking on March 30 (conditional)"
    suspension = "Suspended from PGA TOUR co-sanctioned events"
    ranking = {
        "tourCode": "R",
        "year": 2027,
        "categories": [{"displayName": "Top 125 FedExCup", "players": [{"playerId": SCHAUFFELE}]}],
    }
    major_routes = {
        "routes": [
            {"rule": owgr, "players": [RAHM]},
            {"rule": "Previous season TOUR Championship qualifiers", "membership": "R"},
        ],
        "exclusions": [],
    }
    regular_routes = {
        "routes": [{"rule": "PGA TOUR priority ranking", "membership": "R"}],
        "exclusions": [{"rule": suspension, "players": [RAHM]}],
    }
    manifest = write_manifest(
        tmp_path / "input" / "sources.json",
        # Schauffele holds regular-tour membership; Rahm does not.
        source("priority-ranking", "membership", response(JAN05, ranking), tour="R"),
        source("masters-routes", "routes", response(JAN05, major_routes), event=MAJOR),
        # The early invitation list does not name Rahm.
        source(
            "masters-field", "field", response(JAN12, field_page(MAJOR, [SCHAUFFELE])), event=MAJOR
        ),
        source("regular-routes", "routes", response(JAN05, regular_routes), event=REGULAR),
    )

    assert refresh(manifest, DRAFT, out) == 0
    table = statuses(out, DRAFT)

    assert table[(MAJOR, RAHM)]["status"] == "possible"
    assert owgr in table[(MAJOR, RAHM)]["basis"]
    assert table[(MAJOR, SCHAUFFELE)]["status"] == "listed"

    # The hard exclusion carries its source and rule and stays within that event.
    assert table[(REGULAR, RAHM)]["status"] == "excluded"
    assert "regular-routes" in table[(REGULAR, RAHM)]["basis"]
    assert suspension in table[(REGULAR, RAHM)]["basis"]
    assert table[(REGULAR, SCHAUFFELE)]["status"] == "possible"
    assert "PGA TOUR priority ranking" in table[(REGULAR, SCHAUFFELE)]["basis"]


def test_missing_and_conflicting_sources_have_coverage_rows(tmp_path):
    out = tmp_path / "evidence"
    sources = [
        source("purse-schedule", "purse", response(JAN05, {"purse": "$20,000,000"}), event=MAJOR),
        source("purse-press", "purse", response(JAN12, {"purse": "$21,000,000"}), event=MAJOR),
        source("purse-404", "purse", response(JAN05, None, status=404), event="R2027016"),
        source("purse-503", "purse", response(JAN05, None, status=503), event="R2027018"),
        source("purse-unpublished", "purse", response(JAN05, {"purse": None}), event="R2027020"),
        source("purse-after", "purse", response(JAN20, {"purse": "$9,000,000"}), event="R2027022"),
        source(
            "purse-archive",
            "purse",
            response(JAN20, {"purse": "$8,000,000"}, published_at=JAN05, publication_verified=True),
            event="R2027024",
        ),
        source("purse-none", "purse", event="R2027026"),
        source("purse-known", "purse", response(JAN05, {"purse": "$4,000,000"}), event=REGULAR),
    ]
    url = {entry["source"]: entry["url"] for entry in sources}
    manifest = write_manifest(tmp_path / "input" / "sources.json", *sources)

    assert refresh(manifest, DRAFT, out) == 0

    rows = coverage(out, DRAFT)
    assert {name: row["disposition"] for name, row in rows.items()} == {
        "purse-schedule": "conflict",
        "purse-press": "conflict",
        "purse-404": "not_found",
        "purse-503": "unavailable",
        "purse-unpublished": "absent",
        "purse-after": "retrospective",
        "purse-archive": "observed",
        "purse-none": "missing",
        "purse-known": "observed",
    }
    for entry in sources:
        row = rows[entry["source"]]
        assert (row["event"], row["kind"]) == (entry["event"], "purse"), entry["source"]

    # No disposition turns into a number: the frozen selection holds no zero purse.
    keys = {record["source_url"]: record["key"] for record in load_records(out)}
    assert keys[url["purse-schedule"]] == keys[url["purse-press"]]
    assert url["purse-after"] in keys, "a retrospective capture is kept and labelled"
    data = json.loads(frozen(out, DRAFT).read_text(encoding="utf-8"))
    selected = {row["key"]: row for row in data["selected"]}
    assert selected[keys[url["purse-known"]]]["value"] == 4_000_000
    assert selected[keys[url["purse-archive"]]]["value"] == 8_000_000
    conflict = selected[keys[url["purse-schedule"]]]
    assert (conflict["state"], conflict["value"]) == ("unresolved", None)
    for name in ("purse-404", "purse-503", "purse-unpublished", "purse-after"):
        key = keys.get(url[name])
        assert key is None or selected.get(key, {}).get("value") is None, name
    assert all(row["value"] != 0 for row in data["selected"])


@pytest.mark.parametrize(
    "naive",
    [
        pytest.param("2027-01-17T12:00:00", id="no-offset"),
        pytest.param("2027-01-17", id="bare-date"),
    ],
)
def test_decision_at_without_offset_is_refused(tmp_path, naive):
    out = tmp_path / "evidence"
    manifest = write_manifest(
        tmp_path / "input" / "sources.json",
        source("field", "field", response(JAN05, field_page(REGULAR, [SCHEFFLER])), event=REGULAR),
    )

    assert refresh(manifest, naive, out) != 0
    assert not out.exists() or files(out) == {}

    assert refresh(manifest, DRAFT, out) == 0
    assert event_statuses(out, DRAFT, REGULAR) == {SCHEFFLER: "listed"}


def test_refresh_runs_as_a_module_offline_for_a_future_cutoff(tmp_path):
    inputs = tmp_path / "input"
    recorded = inputs / "responses" / "field-2026-12-10.json"
    recorded.parent.mkdir(parents=True)
    body = field_page(REGULAR, [SCHEFFLER], alternates=[ABERG])
    recorded.write_text(json.dumps(body), encoding="utf-8")
    replay = {
        "retrieved_at": "2026-12-10T15:00:00+00:00",
        "status": 200,
        "file": "responses/field-2026-12-10.json",
    }
    manifest = write_manifest(
        inputs / "sources.json", source("field", "field", replay, event=REGULAR)
    )
    out = tmp_path / "output" / "evidence"
    # Any attempt to reach the network goes to a dead loopback proxy and fails.
    dead = "http://127.0.0.1:9"
    proxies = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        **{name: dead for name in proxies},
        **{name.lower(): dead for name in proxies},
        "NO_PROXY": "",
        "no_proxy": "",
    }

    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "fantasygolf.sources.access",
            "refresh",
            "--manifest",
            str(manifest),
            "--decision-at",
            DRAFT,
            "--output-root",
            str(out),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=120,
    )

    assert done.returncode == 0, done.stderr[-2000:]
    assert frozen(out, DRAFT).is_file()
    assert coverage(out, DRAFT)["field"]["disposition"] == "observed"
    assert event_statuses(out, DRAFT, REGULAR) == {SCHEFFLER: "listed", ABERG: "alternate"}
