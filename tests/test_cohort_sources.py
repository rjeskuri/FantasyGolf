"""Complete amateur, college and feeder cohorts: `fantasygolf.sources.cohorts` (#35).

The contract these tests pin (docs/design.md and docs/data-source.md describe it):

`collect_cohorts(source_manifest, snapshot_root, output_root, *, client=None, retrieved_at=None)
-> CoverageReport` fetches every source the manifest lists through `client`, stores each response
it gets in the snapshot store at `snapshot_root` (`fantasygolf.sources.snapshots.capture`), and
writes the cohort view as of the manifest's `as_of` under `output_root`.

- `client`: any object with `get_json(url, params=None) -> dict` that raises
  `fantasygolf.fetch.FetchError` (with `.status`) when a fetch fails. These tests pass a
  `PoliteClient` over `httpx.MockTransport` serving the recordings in `tests/fixtures/cohorts/`
  (`recorded.json` maps each URL to a status and a body under `bodies/`; all data is synthetic).
- `retrieved_at`: the ISO 8601 retrieval time this run records (default: now, UTC).

Manifest (JSON):

    {"as_of": "YYYY-MM-DD",                      # the view's cutoff, inclusive
     "extreme_rookies": ["pgatour:90002", ...],  # a private selection: counted, never named
     "sources": [{"id", "kind", "url", "cohort" (entries), "circuit" (entries, rounds)}, ...]}

Source kinds and their payloads:

- `entries`: `{"known_on", "players": [{"id", "name", ...}]}`. Every listed player is a member of
  the source's `cohort` once `known_on <= as_of`, whatever later happens to them.
- `rounds`: `{"event": {"id", "name", "course"}, "players": [{"id", "name", "rounds": [{"round",
  "date", "score"}]}]}`. A score that is not a number from 45 to 110 (null, "WD", 0) is missing,
  never zero; a numeric string is a score. Rounds dated after `as_of` stay out of the view.
- `identity`: `{"links": [{"source_player_id", "pgatour_id", "status": "confirmed" | "candidate",
  "known_on"}]}`. Links known after `as_of` stay out of the view. A member with a confirmed link is
  `linked`; one with only candidate links is `ambiguous`; one with none is `unlinked`.
- `earnings`: `{"season", "players": [{"pgatour_id", "earnings"}]}`. Later professional
  outcomes: acquired and stored, never used to select members.

A source whose fetch fails (404, 5xx) is `unavailable`; one whose payload does not parse for its
kind is `malformed`. Neither contributes anything, and evidence an earlier run stored is kept.

Outputs under `output_root`, all JSON:

- `members.json`: `[{"cohort", "source_player_id", "link_state", "pgatour_id", ...}]`, one row
  per cohort member; `pgatour_id` is null unless `link_state` is `linked`.
- `rounds.json`: `[{"source_player_id", "circuit", "event_id", "round", "course", "date",
  "score", "state", "source_hash"}]`, one row per round a source lists dated on or before
  `as_of`, members or not; `state` is `observed` (an integer score) or `unavailable` (score
  null); `source_hash` is the snapshot the row was read from.
- `coverage.json`: `{"sources": [...], "cohorts": {...}}`, the report; aggregate only.

Only minimal identity fields (IDs, name, link) reach the outputs: no birth dates or contact data.

`CoverageReport`:

- `.sources`: one dict per manifest source: `id`, `disposition` (`acquired`, `unavailable`,
  `malformed`), `status` (the HTTP status of a failed fetch), `hash` (the snapshot of an acquired
  source) and `retrieved_at`.
- `.cohorts`: `{cohort: {members, linked, ambiguous, unlinked, members_with_rounds (with at least
  one observed round), observed_rounds, missing_rounds, new_players, new_rounds,
  extreme_rookies}}`, integer counts over the members as of `as_of`. `new_players` counts members
  and `new_rounds` observed member rounds (by player, event and round) that the previous outputs
  in `output_root` did not have.
"""

# noqa: I001 until fantasygolf.sources.cohorts exists, ruff files it under third-party imports.
from __future__ import annotations  # noqa: I001

import json
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import httpx

from fantasygolf.fetch import PoliteClient, RawCache
from fantasygolf.sources.cohorts import CoverageReport, collect_cohorts
from fantasygolf.sources.snapshots import load_records

FIXTURES = Path(__file__).parent / "fixtures" / "cohorts"
MANIFEST = FIXTURES / "manifest.json"
SITE = "https://records.example.test"
REGIONAL = f"{SITE}/college/results/cr-2024"
FINAL = f"{SITE}/college/results/cr-2024-b"
FEEDER_OPEN = f"{SITE}/feeder/results/fd-2025-a"
EARNINGS = f"{SITE}/pga/earnings/2026"
T1 = "2026-12-01T10:00:00+00:00"
T2 = "2026-12-02T10:00:00+00:00"
T3 = "2026-12-03T10:00:00+00:00"

# Sources the base manifest does not list.
EXTRA = {
    "college-class-2024-addendum": {
        "kind": "entries",
        "cohort": "college-2024",
        "circuit": "college",
        "url": f"{SITE}/college/rosters/class-2024-addendum",
    },
    "college-class-2024-late": {
        "kind": "entries",
        "cohort": "college-2024",
        "circuit": "college",
        "url": f"{SITE}/college/rosters/class-2024-late",
    },
    "feeder-summer-2025": {
        "kind": "rounds",
        "circuit": "feeder",
        "url": f"{SITE}/feeder/results/fd-2025-c",
    },
    "identity-links-late": {"kind": "identity", "url": f"{SITE}/identity/links-late"},
}

BASE_DISPOSITIONS = {
    "college-class-2024": "acquired",
    "college-regional-2024": "acquired",
    "college-final-2024": "unavailable",  # recorded 404
    "amateur-entries-2024": "acquired",
    "amateur-championship-2024": "acquired",
    "amateur-qualifier-2024": "unavailable",  # recorded 503
    "feeder-entries-2025": "acquired",
    "feeder-open-2025": "acquired",
    "feeder-classic-2025": "malformed",  # a 200 without a leaderboard
    "identity-links": "acquired",
    "pga-earnings-2026": "acquired",
}
FAILED_STATUS = {"college-final-2024": 404, "amateur-qualifier-2024": 503}
# A value only the source's own recorded body holds, to show the snapshot is that response.
TOKENS = {
    "college-class-2024": "ncaa:1005",
    "college-regional-2024": "ncaa:1099",
    "amateur-entries-2024": "usga:2002",
    "amateur-championship-2024": "am-2024",
    "feeder-entries-2025": "kft:3002",
    "feeder-open-2025": "fd-2025-a",
    "identity-links": "pgatour:90003",
    "pga-earnings-2026": "pgatour:90031",
}

BASE_MEMBERS = {
    ("college-2024", "ncaa:1001"): ("linked", "pgatour:90001"),
    # Confirmed on the cutoff day itself: inside the view.
    ("college-2024", "ncaa:1002"): ("linked", "pgatour:90002"),
    ("college-2024", "ncaa:1003"): ("ambiguous", None),
    ("college-2024", "ncaa:1004"): ("unlinked", None),
    ("college-2024", "ncaa:1005"): ("unlinked", None),
    ("amateur-2024", "usga:2001"): ("linked", "pgatour:90011"),
    ("amateur-2024", "usga:2002"): ("unlinked", None),
    ("feeder-2025", "kft:3001"): ("linked", "pgatour:90031"),
    ("feeder-2025", "kft:3002"): ("unlinked", None),
}

ROUND_FIELDS = (
    "source_player_id",
    "circuit",
    "event_id",
    "round",
    "course",
    "date",
    "score",
    "state",
)


def rounds_of(circuit: str, event: str, course: str, dates: tuple, players: dict) -> set[tuple]:
    """Expected round rows; `players` maps a source player ID to its scores (None: missing)."""
    rows = set()
    for player, scores in players.items():
        for number, (date, score) in enumerate(zip(dates, scores, strict=False), start=1):
            state = "unavailable" if score is None else "observed"
            rows.add((player, circuit, event, number, course, date, score, state))
    return rows


BASE_ROUNDS = (
    rounds_of(
        "college",
        "cr-2024",
        "Pine Hollow GC",
        ("2024-05-13", "2024-05-14", "2024-05-15"),
        {
            "ncaa:1001": (71, 68, 70),  # round 2 recorded as the text "68"
            "ncaa:1002": (74, 76, None),  # round 3 listed without a score
            "ncaa:1003": (69, 72, 73),
            "ncaa:1004": (None, None),  # recorded as 0 and "WD"
            "ncaa:1099": (75, 77, 74),  # in no cohort, still a normalized round
        },
    )
    | rounds_of(
        "amateur",
        "am-2024",
        "Harbor Links",
        ("2024-08-12", "2024-08-13"),
        {"usga:2001": (72, 70), "usga:2002": (79, None)},
    )
    | rounds_of(
        "feeder",
        "fd-2025-a",
        "Mesa Verde CC",
        ("2025-06-27", "2025-06-28", "2025-06-29", "2025-06-30"),
        # Round 4 is on the cutoff day: inside the view. kft:3002 missed the cut: no rows 3, 4.
        {"kft:3001": (68, 67, 70, 69), "kft:3002": (74, 75)},
    )
)
FINAL_ROUNDS = rounds_of(
    "college",
    "cr-2024-b",
    "Willow Bend",
    ("2024-04-20", "2024-04-21"),
    {"ncaa:1001": (70, 72), "ncaa:1005": (77, None), "ncaa:1006": (73, 71)},
)

COUNTS = (
    "members",
    "linked",
    "ambiguous",
    "unlinked",
    "members_with_rounds",
    "observed_rounds",
    "missing_rounds",
    "new_players",
    "new_rounds",
    "extreme_rookies",
)


def tally(*values: int) -> dict[str, int]:
    return dict(zip(COUNTS, values, strict=True))


BASE_COUNTS = {
    "college-2024": tally(5, 2, 1, 2, 3, 8, 3, 5, 8, 1),
    "amateur-2024": tally(2, 1, 0, 1, 2, 3, 1, 2, 3, 0),
    "feeder-2025": tally(2, 1, 0, 1, 2, 6, 0, 2, 6, 1),
}

# Values only the private fields of the recorded bodies hold, and those fields' names.
PRIVATE_VALUES = (
    "2005-02-11",
    "avery.quill@example.test",
    "+1-555-0101",
    "Cedar Falls Synthetic",
    "2005-11-30",
    "2004-07-19",
)
PRIVATE_FIELDS = ("birth", "email", "phone", "hometown")


def settled(table: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    """The same counts with nothing newly observed."""
    return {cohort: {**row, "new_players": 0, "new_rounds": 0} for cohort, row in table.items()}


def body(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class Recorded:
    """A MockTransport handler serving `recorded.json`; `overrides` maps a URL to
    `(status, body)`. A URL with no recording is noted and answered 418."""

    def __init__(self, overrides: dict[str, tuple[int, dict]] | None = None) -> None:
        index = json.loads((FIXTURES / "recorded.json").read_text(encoding="utf-8"))
        self.routes = {
            url: (entry["status"], body(entry["file"]) if "file" in entry else {"error": "x"})
            for url, entry in index.items()
        }
        self.routes.update(overrides or {})
        self.requested: list[str] = []
        self.unknown: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requested.append(url)
        if url not in self.routes:
            self.unknown.append(url)
            return httpx.Response(418, json={"error": "no recording"})
        status, payload = self.routes[url]
        return httpx.Response(status, json=payload)


@dataclass
class Run:
    report: CoverageReport
    out: Path
    snapshots: Path
    server: Recorded


def collect(
    base: Path,
    *,
    server: Recorded | None = None,
    retrieved_at: str = T1,
    extra: tuple[str, ...] = (),
    rookies: list[str] | None = None,
    as_of: str | None = None,
) -> Run:
    """Run `collect_cohorts` on the fixture manifest (plus `extra` sources) under `base`."""
    server = server or Recorded()
    base.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest["sources"] += [{"id": name, **EXTRA[name]} for name in extra]
    if rookies is not None:
        manifest["extreme_rookies"] = rookies
    if as_of is not None:
        manifest["as_of"] = as_of
    path = base / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # A fresh raw cache per run, so every run asks the server again.
    cache = RawCache(Path(tempfile.mkdtemp(prefix="raw-", dir=base)))
    client = PoliteClient(
        "cohorts",
        cache,
        transport=httpx.MockTransport(server),
        min_interval=0.0,
        max_retries=1,
        sleep=lambda seconds: None,
    )
    with client:
        report = collect_cohorts(
            path, base / "snapshots", base / "out", client=client, retrieved_at=retrieved_at
        )
    assert isinstance(report, CoverageReport)
    assert server.unknown == [], "requested a URL the manifest does not list"
    return Run(report, base / "out", base / "snapshots", server)


def load_rows(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(rows, list) and all(isinstance(row, dict) for row in rows), path.name
    return rows


def member_view(out: Path) -> dict[tuple, tuple]:
    rows = load_rows(out / "members.json")
    view = {
        (row["cohort"], row["source_player_id"]): (row["link_state"], row["pgatour_id"])
        for row in rows
    }
    assert len(view) == len(rows), "one row per cohort member"
    return view


def round_view(out: Path) -> set[tuple]:
    rows = load_rows(out / "rounds.json")
    keys = [(row["source_player_id"], row["event_id"], row["round"]) for row in rows]
    assert len(keys) == len(set(keys)), "one row per player, event and round"
    return {tuple(row[name] for name in ROUND_FIELDS) for row in rows}


def counts(report: CoverageReport) -> dict[str, dict[str, int]]:
    return {cohort: {name: row[name] for name in COUNTS} for cohort, row in report.cohorts.items()}


def dispositions(report: CoverageReport) -> dict[str, str]:
    ids = [source["id"] for source in report.sources]
    assert len(ids) == len(set(ids)), "one entry per manifest source"
    return {source["id"]: source["disposition"] for source in report.sources}


def failed_statuses(report: CoverageReport) -> dict[str, int | None]:
    return {
        source["id"]: source["status"]
        for source in report.sources
        if source["disposition"] == "unavailable"
    }


def instant(text: str) -> datetime:
    return datetime.fromisoformat(text)


def output_files(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def player_identifiers() -> set[str]:
    """Every player ID and name in the recorded bodies."""
    found = set()
    for path in (FIXTURES / "bodies").glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        players = data.get("players")
        for player in players if isinstance(players, list) else []:
            found.update(str(player[k]) for k in ("id", "name", "pgatour_id") if k in player)
        for link in data.get("links", []):
            found.update((link["source_player_id"], link["pgatour_id"]))
    return found


def test_cohort_is_selected_before_future_earnings(tmp_path):
    baseline = collect(tmp_path / "baseline")

    assert dispositions(baseline.report)["pga-earnings-2026"] == "acquired"
    # ncaa:1002 (pgatour:90002) earned 0 and usga:2001 (pgatour:90011) is not on the money list;
    # ncaa:1004, ncaa:1005, usga:2002 and kft:3002 never matched a PGA TOUR player.
    assert member_view(baseline.out) == BASE_MEMBERS

    later_outcomes = {
        "fortunes-reversed": (
            (
                200,
                {
                    "season": 2026,
                    "players": [
                        {"pgatour_id": "pgatour:90001", "earnings": 0},
                        {"pgatour_id": "pgatour:90002", "earnings": 2400000},
                        {"pgatour_id": "pgatour:90011", "earnings": 85000},
                    ],
                },
            ),
            "acquired",
        ),
        "nobody-earns": ((200, {"season": 2026, "players": []}), "acquired"),
        "money-list-unavailable": ((404, {"error": "not found"}), "unavailable"),
    }
    for name, (response, disposition) in later_outcomes.items():
        run = collect(tmp_path / name, server=Recorded({EARNINGS: response}))

        assert dispositions(run.report)["pga-earnings-2026"] == disposition, name
        assert member_view(run.out) == BASE_MEMBERS, name
        assert round_view(run.out) == BASE_ROUNDS, name
        assert counts(run.report) == BASE_COUNTS, name


def test_missing_rounds_are_not_zero_scores(tmp_path):
    run = collect(tmp_path / "backfill")

    # Missing scores stay null and `unavailable` (never 0, never dropped); observed rounds keep
    # their score; nothing is invented for rounds no source lists (ncaa:1005, kft:3002 R3-R4).
    assert round_view(run.out) == BASE_ROUNDS
    # Members without a single observed round are still members.
    assert member_view(run.out) == BASE_MEMBERS
    coverage = {
        cohort: (row["members_with_rounds"], row["observed_rounds"], row["missing_rounds"])
        for cohort, row in counts(run.report).items()
    }
    assert coverage == {
        "college-2024": (3, 8, 3),
        "amateur-2024": (2, 3, 1),
        "feeder-2025": (2, 6, 0),
    }

    # Each row names the snapshot of the response it was read from.
    hashes = {source["id"]: source["hash"] for source in run.report.sources}
    evidence: dict[str, set] = {}
    for row in load_rows(run.out / "rounds.json"):
        evidence.setdefault(row["event_id"], set()).add(row["source_hash"])
    assert evidence == {
        "cr-2024": {hashes["college-regional-2024"]},
        "am-2024": {hashes["amateur-championship-2024"]},
        "fd-2025-a": {hashes["feeder-open-2025"]},
    }


def test_round_and_identity_dates_gate_features(tmp_path):
    late = ("college-class-2024-late", "feeder-summer-2025", "identity-links-late")
    early = collect(tmp_path / "early")
    later = collect(tmp_path / "later", extra=late)

    assert dispositions(later.report) == {**BASE_DISPOSITIONS, **dict.fromkeys(late, "acquired")}
    # An entrant listed 2025-07-01, feeder rounds from 2025-07-01 on and links confirmed after
    # 2025-06-30 (ncaa:1003, ncaa:1004, kft:3002) leave the 2025-06-30 view as it was.
    assert member_view(later.out) == member_view(early.out) == BASE_MEMBERS
    assert round_view(later.out) == round_view(early.out) == BASE_ROUNDS
    assert counts(later.report) == counts(early.report) == BASE_COUNTS

    # Control: once the cutoff passes them, the same records do enter the view.
    moved = collect(tmp_path / "moved", extra=late, as_of="2025-12-31")
    assert member_view(moved.out) == {
        **BASE_MEMBERS,
        ("college-2024", "ncaa:1003"): ("linked", "pgatour:90003"),
        ("college-2024", "ncaa:1004"): ("linked", "pgatour:90004"),
        ("college-2024", "ncaa:1007"): ("unlinked", None),
        ("feeder-2025", "kft:3002"): ("linked", "pgatour:90032"),
    }
    assert round_view(moved.out) == BASE_ROUNDS | rounds_of(
        "feeder",
        "fd-2025-c",
        "Copper Ridge",
        ("2025-07-01", "2025-07-02"),
        {"kft:3001": (66, 71), "kft:3002": (70, 72)},
    )


def test_backfill_reports_new_observations_and_dispositions(tmp_path, monkeypatch):
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    base = tmp_path / "backfill"
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    first = collect(base, retrieved_at=T1)

    assert dispositions(first.report) == BASE_DISPOSITIONS
    assert failed_statuses(first.report) == FAILED_STATUS
    assert {source["url"] for source in manifest["sources"]} <= set(first.server.requested)
    # Each acquired source is a snapshot of its actual response, with its hash and dates.
    stored = {record["hash"]: record for record in load_records(first.snapshots)}
    reported = {source["id"]: source for source in first.report.sources}
    for source in manifest["sources"]:
        if BASE_DISPOSITIONS[source["id"]] != "acquired":
            continue
        entry = reported[source["id"]]
        assert entry["hash"] in stored, f"{source['id']}: no snapshot for its hash"
        record = stored[entry["hash"]]
        assert record["source_url"] == source["url"], source["id"]
        assert record["state"] == "observed", source["id"]
        assert instant(record["retrieved_at"]) == instant(T1), source["id"]
        assert instant(entry["retrieved_at"]) == instant(T1), source["id"]
        assert TOKENS[source["id"]] in json.dumps(record["response"]), source["id"]
    assert counts(first.report) == BASE_COUNTS
    assert member_view(first.out) == BASE_MEMBERS
    assert round_view(first.out) == BASE_ROUNDS
    written = json.loads((first.out / "coverage.json").read_text(encoding="utf-8"))
    assert written["cohorts"] == first.report.cohorts
    assert [(s["id"], s["disposition"]) for s in written["sources"]] == [
        (s["id"], s["disposition"]) for s in first.report.sources
    ]

    # A rerun on the same responses: the same dispositions, nothing gained, nothing duplicated.
    again = collect(base, retrieved_at=T2)

    assert dispositions(again.report) == BASE_DISPOSITIONS
    assert failed_statuses(again.report) == FAILED_STATUS
    assert counts(again.report) == settled(BASE_COUNTS)
    assert member_view(again.out) == BASE_MEMBERS
    assert round_view(again.out) == BASE_ROUNDS
    hashes = {record["hash"] for record in load_records(base / "snapshots")}
    assert {row["source_hash"] for row in load_rows(again.out / "rounds.json")} <= hashes

    # The conference final comes back and an addendum lists ncaa:1006 (and ncaa:1001 again).
    recovered = Recorded({FINAL: (200, body("bodies/college_final_2024.json"))})
    gained = collect(
        base, retrieved_at=T3, server=recovered, extra=("college-class-2024-addendum",)
    )

    assert dispositions(gained.report) == {
        **BASE_DISPOSITIONS,
        "college-final-2024": "acquired",
        "college-class-2024-addendum": "acquired",
    }
    assert failed_statuses(gained.report) == {"amateur-qualifier-2024": 503}
    assert counts(gained.report) == {
        **settled(BASE_COUNTS),
        # One new member; new observed rounds: ncaa:1001 two, ncaa:1005 one, ncaa:1006 two.
        "college-2024": tally(6, 2, 1, 3, 5, 13, 4, 1, 5, 1),
    }
    assert member_view(gained.out) == {
        **BASE_MEMBERS,
        ("college-2024", "ncaa:1006"): ("unlinked", None),
    }
    assert round_view(gained.out) == BASE_ROUNDS | FINAL_ROUNDS

    # Everything went under the roots it was given.
    assert list(workdir.iterdir()) == []


def test_failed_refetch_keeps_earlier_rounds(tmp_path):
    base = tmp_path / "backfill"
    first = collect(base, retrieved_at=T1)
    regional = {source["id"]: source["hash"] for source in first.report.sources}[
        "college-regional-2024"
    ]

    outage = Recorded({REGIONAL: (503, {"error": "maintenance"}), FEEDER_OPEN: (404, {})})
    later = collect(base, retrieved_at=T2, server=outage)

    assert dispositions(later.report) == {
        **BASE_DISPOSITIONS,
        "college-regional-2024": "unavailable",
        "feeder-open-2025": "unavailable",
    }
    assert failed_statuses(later.report) == {
        **FAILED_STATUS,
        "college-regional-2024": 503,
        "feeder-open-2025": 404,
    }
    # A failed retrieval says nothing about the rounds: the stored evidence still stands.
    assert round_view(later.out) == BASE_ROUNDS
    assert counts(later.report) == settled(BASE_COUNTS)
    evidence = {
        row["source_hash"]
        for row in load_rows(later.out / "rounds.json")
        if row["event_id"] == "cr-2024"
    }
    assert evidence == {regional}


ROOKIE_LISTS = {
    "fixture": (
        ["pgatour:90002", "pgatour:90003", "pgatour:90031"],
        # pgatour:90003 is only a candidate for ncaa:1003: not counted.
        {"college-2024": 1, "amateur-2024": 0, "feeder-2025": 1},
    ),
    "none": ([], {"college-2024": 0, "amateur-2024": 0, "feeder-2025": 0}),
    "other": (
        ["pgatour:90001", "pgatour:90011", "pgatour:90004", "pgatour:99999"],
        {"college-2024": 1, "amateur-2024": 1, "feeder-2025": 0},
    ),
}


def test_extreme_rookies_are_counted_not_named(tmp_path):
    identifiers = player_identifiers() | {i for ids, _ in ROOKIE_LISTS.values() for i in ids}
    runs = {}
    for name, (rookies, want) in ROOKIE_LISTS.items():
        run = collect(tmp_path / name, rookies=rookies)

        got = {cohort: row["extreme_rookies"] for cohort, row in run.report.cohorts.items()}
        assert got == want, name
        published = json.dumps(
            {"sources": run.report.sources, "cohorts": run.report.cohorts}, default=str
        ) + (run.out / "coverage.json").read_text(encoding="utf-8")
        assert sorted(i for i in identifiers if i in published) == [], name
        runs[name] = run

    # The selection leaves no trace by player: any output that differs with it names no one.
    reference = output_files(runs["none"].out)
    for name, run in runs.items():
        files = output_files(run.out)
        assert set(files) == set(reference), name
        for path, content in files.items():
            if content != reference[path]:
                text = content.decode("utf-8", "replace")
                named = sorted(i for i in identifiers if i in text)
                assert named == [], f"{name}: {path} differs with the selection and names {named}"


def test_outputs_carry_only_minimal_identity_fields(tmp_path):
    run = collect(tmp_path / "backfill")

    files = output_files(run.out)
    assert {"members.json", "rounds.json", "coverage.json"} <= set(files)
    for path, content in files.items():
        text = content.decode("utf-8", "replace")
        leaked = [value for value in PRIVATE_VALUES if value in text]
        leaked += [field for field in PRIVATE_FIELDS if field in text.lower()]
        assert leaked == [], f"{path} carries {leaked}"
