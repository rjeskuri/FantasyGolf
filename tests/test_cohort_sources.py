"""Complete amateur, college and feeder cohorts: `fantasygolf.sources.cohorts` (#35).

The contract these tests pin (docs/design.md and docs/data-source.md describe it):

`collect_cohorts(source_manifest, snapshot_root, output_root, *, client=None, retrieved_at=None)
-> CoverageReport` fetches every source the manifest lists through `client`, stores each response
it gets in the snapshot store at `snapshot_root` (`fantasygolf.sources.snapshots.capture`), and
writes the cohort view as of the manifest's `as_of` under `output_root`.

- `client`: any object with `get_json(url, params=None) -> dict` and `post_json(url, body) -> dict`
  that raises `fantasygolf.fetch.FetchError` (with `.status`) when a fetch fails. These tests pass
  a `PoliteClient` over `httpx.MockTransport` serving the recordings in `tests/fixtures/cohorts/`
  (`recorded.json` maps each URL to a status and a body under `bodies/`; all data is synthetic)
  and, for POSTs, the pgatour.com past-results recordings in `tests/fixtures/pgatour/`, matched on
  the exact recorded request. With no `client`, a default `PoliteClient` is used.
- `retrieved_at`: the ISO 8601 retrieval time this run records (default: now, UTC).

Manifest (JSON):

    {"as_of": "YYYY-MM-DD",                      # the view's cutoff, inclusive
     "extreme_rookies": ["pgatour:90002", ...],  # a private selection: counted, never named
     "sources": [{"id", "kind", "url", "cohort" (entries), "circuit" (entries, rounds)}, ...]}

A `pgatour_past_results` source has no `url`: `{"id", "kind": "pgatour_past_results",
"tournament_id", "year", "known_on", "circuit"}`. It is one `post_json(GRAPHQL_URL,
{"operationName": "TournamentPastResults", "query": ENDPOINTS["event_results"].query,
"variables": {"tournamentPastResultsId": tournament_id, "year": year}})` (both names from
`fantasygolf.sources.pgatour.endpoints`; `year` is the API variable as given, e.g. 20240). Each
listed round of each entry in
`data.tournamentPastResults.players` becomes a rounds row: `source_player_id` `pgatour:<player id
as listed, zero-padded>`, `event_id` the payload's `id`, `round` its 1-based position, `course`
null, `date` the source's `known_on` (the event's closing date), `circuit` the source's, and the
score rule below. Team results (`players` empty, `teams` listed) give no individual rounds.

A source whose `kind` has no adapter is never fetched and never dropped: its report entry has
disposition `unsupported`, `status` null and `hash` null.

Source kinds and their payloads:

- `entries`: `{"known_on", "players": [{"id", "name", ...}]}`. Every listed player is a member of
  the source's `cohort` once `known_on <= as_of`, whatever later happens to them. The view reads
  each entries source's latest observed snapshot whose `known_on <= as_of`: a roster re-dated
  past `as_of` (or refetched malformed) never erases membership an earlier snapshot showed.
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
The same holds for every file under `snapshot_root`: a snapshot's `response` holds only the fields
its kind's parser reads (a malformed 200 stores no body: `response` null), and its `value` carries
`raw_sha256`, the sha256 of the payload as served in canonical JSON (`json.dumps(payload,
sort_keys=True, separators=(",", ":"), ensure_ascii=False)`, UTF-8). The default client keeps no
cache of full bodies anywhere.

`CoverageReport`:

- `.sources`: one dict per manifest source: `id`, `disposition` (`acquired`, `unavailable`,
  `malformed`, `unsupported`), `status` (the HTTP status of a failed fetch), `hash` (the snapshot
  of an acquired source) and `retrieved_at`.
- `.cohorts`: `{cohort: {members, linked, ambiguous, unlinked, members_with_rounds (with at least
  one observed round), observed_rounds, missing_rounds, new_players, new_rounds,
  extreme_rookies}}`, integer counts over the members as of `as_of`. `new_players` counts members
  and `new_rounds` observed member rounds (by player, event and round) that the previous outputs
  in `output_root` did not have. Each cohort also lists `entry_sources_without_evidence`, its
  entries sources with no observed snapshot at all.
"""

# noqa: I001 until fantasygolf.sources.cohorts exists, ruff files it under third-party imports.
from __future__ import annotations  # noqa: I001

import copy
import hashlib
import json
import tempfile
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from pathlib import Path

import httpx
from pandas.testing import assert_frame_equal

from fantasygolf.circuit_transfer import fit_transfer
from fantasygolf.fetch import PoliteClient, RawCache
from fantasygolf.sources.cohorts import CoverageReport, collect_cohorts
from fantasygolf.sources.pgatour.endpoints import ENDPOINTS, GRAPHQL_URL
from fantasygolf.sources.snapshots import capture, load_records

FIXTURES = Path(__file__).parent / "fixtures" / "cohorts"
MANIFEST = FIXTURES / "manifest.json"
PGATOUR = Path(__file__).parent / "fixtures" / "pgatour"
SITE = "https://records.example.test"
CLASS = f"{SITE}/college/rosters/class-2024"
REGIONAL = f"{SITE}/college/results/cr-2024"
FINAL = f"{SITE}/college/results/cr-2024-b"
FEEDER_ENTRIES = f"{SITE}/feeder/entries/2025"
FEEDER_OPEN = f"{SITE}/feeder/results/fd-2025-a"
IDENTITY = f"{SITE}/identity/links"
EARNINGS = f"{SITE}/pga/earnings/2026"
T1 = "2026-12-01T10:00:00+00:00"
T2 = "2026-12-02T10:00:00+00:00"
T3 = "2026-12-03T10:00:00+00:00"
T4 = "2026-12-04T10:00:00+00:00"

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
# The fields each kind's parser reads: a stored response may hold these and nothing else.
MINIMAL_FIELDS = {
    "entries": {"known_on", "players", "id", "name"},
    "rounds": {"event", "id", "name", "course", "players", "rounds", "round", "date", "score"},
    "identity": {"links", "source_player_id", "pgatour_id", "status", "known_on"},
    "earnings": {"season", "players", "pgatour_id", "earnings"},
}
# Fields a past-results payload carries that normalized rounds never need: money and points
# (later outcomes), nationality, par-relative scores, seasons and the winner blocks.
UNNEEDED_PAST_RESULTS_FIELDS = {
    "additionalData",
    "additionalDataHeaders",
    "availableSeasons",
    "country",
    "countryFlag",
    "parRelativeScore",
    "winner",
    "winningTeam",
}

# Results on the pgatour.com GraphQL API, one manifest source per recorded fixture in
# tests/fixtures/pgatour/event_results/ (its manifest.json holds the request each answers).
# `known_on` is the event's closing date; 1995 is asked for through the 2024 tournament id.
PAST_KIND = "pgatour_past_results"
PAST_SOURCES = {
    "masters-1995": (
        {"tournament_id": "R2024014", "year": 19950, "known_on": "1995-04-09", "circuit": "major"},
        "1995_masters_tournament.json",
    ),
    "genesis-2023": (
        {
            "tournament_id": "R2023007",
            "year": 20230,
            "known_on": "2023-02-19",
            "circuit": "pga-tour",
        },
        "2023_genesis_invitational.json",
    ),
    "masters-2024": (
        {"tournament_id": "R2024014", "year": 20240, "known_on": "2024-04-14", "circuit": "major"},
        "2024_masters_tournament.json",
    ),
    # A team event: teams[] filled, players[] empty.
    "zurich-2024": (
        {
            "tournament_id": "R2024018",
            "year": 20240,
            "known_on": "2024-04-28",
            "circuit": "pga-tour",
        },
        "2024_zurich_classic.json",
    ),
}
PAST_EVENTS = {
    "masters-1995": "R1995014",
    "genesis-2023": "R2023007",
    "masters-2024": "R2024014",
}
# An entry list naming players by their pgatour.com IDs: two 2024 Masters amateurs and a player
# whose only record in the fixtures is a Zurich Classic team.
MASTERS_ROSTER = f"{SITE}/amateur/entries/masters-2024"
ROSTER_BODY = {
    "known_on": "2024-03-01",
    "players": [
        {"id": "pgatour:63807", "name": "Neal Shipley"},
        {"id": "pgatour:56513", "name": "Jasper Stubbs"},
        {"id": "pgatour:35617", "name": "Martin Trainer"},
    ],
}
# A college results site with no adapter yet.
UNSUPPORTED_URL = f"{SITE}/golfstat/results/2024"
PAST_MANIFEST_SOURCES = [
    *({"id": name, "kind": PAST_KIND, **fields} for name, (fields, _) in PAST_SOURCES.items()),
    {
        "id": "masters-amateurs-entries",
        "kind": "entries",
        "cohort": "masters-amateurs-2024",
        "circuit": "amateur",
        "url": MASTERS_ROSTER,
    },
    {
        "id": "college-results-site",
        "kind": "golfstat_results",
        "circuit": "college",
        "url": UNSUPPORTED_URL,
    },
]
PAST_DISPOSITIONS = {
    **dict.fromkeys(PAST_SOURCES, "acquired"),
    "masters-amateurs-entries": "acquired",
    "college-results-site": "unsupported",
}


def settled(table: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    """The same counts with nothing newly observed."""
    return {cohort: {**row, "new_players": 0, "new_rounds": 0} for cohort, row in table.items()}


def body(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def served_sha256(payload) -> str:
    """The `raw_sha256` a snapshot carries for a payload served as `payload`."""
    return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()


def recorded_body(url: str) -> dict:
    index = json.loads((FIXTURES / "recorded.json").read_text(encoding="utf-8"))
    return body(index[url]["file"])


@cache
def _past_results_text(file: str) -> str:
    return (PGATOUR / "event_results" / file).read_text(encoding="utf-8")


def past_results(file: str) -> dict:
    """A fresh copy of one recorded TournamentPastResults response."""
    return json.loads(_past_results_text(file))


def past_results_requests() -> dict[tuple[str, int], dict]:
    """(tournamentPastResultsId, year) -> the recorded request body; file name under `file`."""
    index = json.loads((PGATOUR / "manifest.json").read_text(encoding="utf-8"))
    found = {}
    for entry in index["fixtures"]:
        if entry["family"] != "event_results":
            continue
        request = entry["request"]
        assert (request["method"], request["url"]) == ("POST", GRAPHQL_URL), entry["file"]
        variables = request["body"]["variables"]
        key = (variables["tournamentPastResultsId"], variables["year"])
        found[key] = {"body": request["body"], "file": entry["file"].split("/")[-1]}
    return found


class Recorded:
    """A MockTransport handler serving `recorded.json` by URL (GET) and the recorded pgatour.com
    past results by exact request (POST to GRAPHQL_URL with the recorded body). `overrides` maps a
    URL, and `past_results` a (tournament id, year), to `(status, body)`. Any other request is
    noted in `unknown` and answered 418."""

    def __init__(
        self,
        overrides: dict[str, tuple[int, dict]] | None = None,
        past_results: dict[tuple[str, int], tuple[int, dict]] | None = None,
    ) -> None:
        index = json.loads((FIXTURES / "recorded.json").read_text(encoding="utf-8"))
        self.routes = {
            url: (entry["status"], body(entry["file"]) if "file" in entry else {"error": "x"})
            for url, entry in index.items()
        }
        self.routes.update(overrides or {})
        self.posts = {
            canonical(recording["body"]): (key, recording["file"])
            for key, recording in past_results_requests().items()
        }
        self.past_overrides = past_results or {}
        self.requested: list[str] = []
        self.posted: list[dict] = []
        self.unknown: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requested.append(url)
        if request.method == "POST":
            sent = json.loads(request.content or b"null")
            self.posted.append({"url": url, "body": sent})
            match = self.posts.get(canonical(sent)) if url == GRAPHQL_URL else None
            if match is not None:
                key, file = match
                status, payload = self.past_overrides.get(key, (200, None))
                payload = past_results(file) if payload is None else payload
                return httpx.Response(status, json=payload)
        elif request.method == "GET" and url in self.routes:
            status, payload = self.routes[url]
            return httpx.Response(status, json=payload)
        self.unknown.append(f"{request.method} {url}")
        return httpx.Response(418, json={"error": "no recording"})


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
    sources: list[dict] | None = None,
) -> Run:
    """Run `collect_cohorts` on the fixture manifest (its sources replaced by `sources`, plus
    `extra` sources) under `base`."""
    server = server or Recorded()
    base.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if sources is not None:
        manifest["sources"] = copy.deepcopy(sources)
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
    assert server.unknown == [], "made a request with no recording"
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


def leaks(files: dict[str, bytes]) -> dict[str, list[str]]:
    """Per file, the private values and field names it carries."""
    found = {}
    for path, content in files.items():
        text = content.decode("utf-8", "replace")
        leaked = [value for value in PRIVATE_VALUES if value in text]
        leaked += [field for field in PRIVATE_FIELDS if field in text.lower()]
        if leaked:
            found[path] = leaked
    return found


def json_keys(value) -> set[str]:
    """Every object key anywhere in a JSON value."""
    if isinstance(value, dict):
        return set(value).union(*(json_keys(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(json_keys(item) for item in value))
    return set()


def past_rounds(name: str) -> set[tuple]:
    """Expected rounds rows (ROUND_FIELDS) for one past-results source, from its recording."""
    fields, file = PAST_SOURCES[name]
    results = past_results(file)["data"]["tournamentPastResults"]
    rows = set()
    for entry in results["players"] or []:
        for number, item in enumerate(entry["rounds"], start=1):
            score = int(item["score"])
            assert 45 <= score <= 110, (file, entry["id"], number)  # true of every recording
            player = f"pgatour:{entry['player']['id']}"
            rows.add(
                (player, fields["circuit"], results["id"], number, None, fields["known_on"])
                + (score, "observed")
            )
    return rows


def cohort_rounds(report: CoverageReport, cohort: str) -> tuple[int, ...]:
    row = report.cohorts[cohort]
    names = ("members", "members_with_rounds", "observed_rounds", "missing_rounds")
    return tuple(row[name] for name in names)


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


def transfer_rows(run: Run, decision_at: str = T1):
    return replay_transfer(run.out, run.snapshots, decision_at)


def replay_transfer(out: Path, snapshots: Path, decision_at: str = T1):
    # Import at the point of use so the existing acquisition cases still run before #80.
    from fantasygolf.sources.cohorts import cohort_rounds as transfer_view

    return transfer_view(
        load_rows(out / "members.json"),
        load_rows(out / "rounds.json"),
        decision_at=decision_at,
        records=load_records(snapshots),
    )


def test_complete_cohort_exports_transfer_ready_rounds(tmp_path):
    sources = json.loads(MANIFEST.read_text(encoding="utf-8"))["sources"]
    supplement = f"{SITE}/amateur/entries/2024-supplement"
    sources += [
        {
            "id": "amateur-supplement",
            "kind": "entries",
            "cohort": "amateur-2024",
            "circuit": "amateur",
            "url": supplement,
        },
        {"id": "unsupported-college-results", "kind": "golfstat_results", "url": UNSUPPORTED_URL},
    ]
    run = collect(
        tmp_path,
        sources=sources,
        server=Recorded(
            {IDENTITY: (200, body("bodies/transfer_identity_2025.json")), supplement: (404, {})}
        ),
    )

    assert member_view(run.out) == {
        **BASE_MEMBERS,
        ("feeder-2025", "kft:3001"): ("linked", "pgatour:90001"),
        ("feeder-2025", "kft:3002"): ("ambiguous", None),
    }
    coverage = json.loads((run.out / "coverage.json").read_text(encoding="utf-8"))
    assert {
        cohort: row["entry_sources_without_evidence"] for cohort, row in coverage["cohorts"].items()
    } == {"college-2024": [], "amateur-2024": ["amateur-supplement"], "feeder-2025": []}
    sources_by_id = {source["id"]: source for source in coverage["sources"]}
    unsupported = sources_by_id["unsupported-college-results"]
    assert unsupported["disposition"] == "unsupported"
    assert unsupported["status"] is None and unsupported["hash"] is None
    assert UNSUPPORTED_URL not in run.server.requested

    rows = transfer_rows(run)
    feeder = rows.loc[rows["resolved"] & rows["circuit"].eq("feeder")].sort_values("round")
    assert list(feeder["round"]) == [1, 2, 3, 4]
    assert list(feeder["score"]) == [68, 67, 70, 69]
    dates = ["2025-06-27", "2025-06-28", "2025-06-29", "2025-06-30"]
    assert list(feeder["round_date"].astype(str)) == dates
    assert set(feeder["player_id"]) == {"pgatour:90001"}
    assert set(feeder["cohort"]) == {"feeder-2025"}
    assert set(feeder["event_id"]) == {"fd-2025-a"}
    assert set(feeder["course"]) == {"Mesa Verde CC"}
    assert set(feeder["state"]) == {"observed"}
    feeder_evidence = {
        sources_by_id[source]["evidence_hash"]
        for source in ("feeder-entries-2025", "identity-links", "feeder-open-2025")
    }
    assert all(feeder_evidence <= set(hashes) for hashes in feeder["snapshot_hashes"])
    model = fit_transfer(rows, fit_before="2025-07-01")
    assert model.circuits["shared_players"].to_dict() == {"amateur": 0, "college": 1, "feeder": 1}


def test_cohort_membership_survives_removed_future_earnings(tmp_path):
    baseline = collect(tmp_path / "baseline")
    assert dispositions(baseline.report)["pga-earnings-2026"] == "acquired"
    sources = json.loads(MANIFEST.read_text(encoding="utf-8"))["sources"]
    non_earner = ("college-2024", "ncaa:1002")  # 90002, explicitly zero on the money list
    unmatched = ("college-2024", "ncaa:1005")  # roster only: no round, link or money-list row
    without = collect(
        tmp_path / "no-earnings", sources=[s for s in sources if s["id"] != "pga-earnings-2026"]
    )
    assert "pga-earnings-2026" not in dispositions(without.report)
    restated = {
        "season": 2026,
        "players": [
            {"pgatour_id": "pgatour:90002", "earnings": 2300000},
            {"pgatour_id": "pgatour:90999", "earnings": 400000},
        ],
    }
    changed = collect(tmp_path / "restated-earnings", server=Recorded({EARNINGS: (200, restated)}))
    assert dispositions(changed.report)["pga-earnings-2026"] == "acquired"
    for run in (baseline, without, changed):
        members = member_view(run.out)
        assert members == BASE_MEMBERS
        assert members[non_earner] == ("linked", "pgatour:90002")
        assert members[unmatched] == ("unlinked", None)
        assert run.report.cohorts["college-2024"]["members"] == 5
    for run in (without, changed):
        # The full views include dates, link states, scores and recorded round provenance.
        for name in ("members.json", "rounds.json"):
            assert load_rows(run.out / name) == load_rows(baseline.out / name)
        assert run.report.cohorts == baseline.report.cohorts
    expected = transfer_rows(baseline)
    for run in (without, changed):
        assert_frame_equal(transfer_rows(run), expected)


def test_historical_cohort_view_requires_available_evidence(tmp_path):
    urls = {CLASS, REGIONAL, FEEDER_ENTRIES, FEEDER_OPEN, IDENTITY}
    sources = [
        source
        for source in json.loads(MANIFEST.read_text(encoding="utf-8"))["sources"]
        if source["url"] in urls
    ]
    links = (200, body("bodies/transfer_identity_2025.json"))
    # Every listed date is in 2025 or earlier. Vary which evidence was still missing at T2.
    for late_url, early_circuits, fitted_circuits in (
        (CLASS, {"feeder"}, {"feeder"}),
        (IDENTITY, {"college", "feeder"}, set()),
        (FEEDER_OPEN, {"college"}, {"college"}),
    ):
        root = tmp_path / late_url.split("/")[-1]
        collect(root, sources=sources, server=Recorded({IDENTITY: links, late_url: (404, {})}))
        run = collect(root, sources=sources, server=Recorded({IDENTITY: links}), retrieved_at=T3)

        early = transfer_rows(run, T2)
        assert set(early["circuit"]) == early_circuits, late_url
        if late_url == IDENTITY:
            assert early["player_id"].isna().all()
            assert not early["resolved"].any()
        early_fit = fit_transfer(early, fit_before="2026-12-02")
        assert set(early_fit.circuits.index) == fitted_circuits, late_url
        assert early_fit.circuits["shared_players"].sum() == 0, late_url

        # The same stored evidence supports the later decision precisely at retrieval.
        # Express that instant with a different offset to exercise timestamp comparison.
        later = transfer_rows(run, "2026-12-03T19:00:00+09:00")
        assert set(later["circuit"]) == {"college", "feeder"}, late_url
        later_fit = fit_transfer(later, fit_before="2026-12-03")
        assert later_fit.circuits["shared_players"].to_dict() == {"college": 1, "feeder": 1}

        if late_url == FEEDER_OPEN:
            # A source's claim of early publication is insufficient until independently verified.
            acquired = next(
                r
                for r in load_records(run.snapshots)
                if r["source_url"] == FEEDER_OPEN and r["state"] == "observed"
            )
            archive = {
                key: value
                for key, value in acquired.items()
                if key not in {"hash", "request_sha256", "response_sha256"}
            }
            archive["published_at"] = T1
            capture(run.snapshots, archive)
            assert set(transfer_rows(run, T2)["circuit"]) == {"college"}
            verified = capture(run.snapshots, {**archive, "publication_verified": True})
            rebuilt = transfer_rows(run, T2)
            feeder = rebuilt.loc[rebuilt["circuit"].eq("feeder")]
            assert len(feeder) == 6
            assert all(verified in hashes for hashes in feeder["snapshot_hashes"])
            rebuilt_fit = fit_transfer(rebuilt, fit_before="2026-12-02")
            assert rebuilt_fit.circuits["shared_players"].to_dict() == {"college": 1, "feeder": 1}

    # Capturing an outcome or link early does not make its future date eligible.
    captured = collect(
        tmp_path / "dated-facts",
        sources=sources,
        server=Recorded({IDENTITY: links}),
        retrieved_at="2025-06-29T18:00:00+00:00",
    )
    for cutoff, linked, feeder_rounds in (
        ("2025-06-29T23:59:59+00:00", False, {1, 2, 3}),
        ("2025-06-30T23:59:59+00:00", True, {1, 2, 3, 4}),
    ):
        rows = transfer_rows(captured, cutoff)
        assert ("pgatour:90002" in set(rows["player_id"].dropna())) == linked
        assert set(rows.loc[rows["event_id"].eq("fd-2025-a"), "round"]) == feeder_rounds


def test_unavailable_rounds_and_ambiguous_links_stay_out_of_fit(tmp_path):
    roster = recorded_body(FEEDER_ENTRIES)
    roster["players"].append({"id": "pgatour:90100", "name": "Jules Rennick"})
    results = recorded_body(FEEDER_OPEN)
    results["event"].pop("course")
    results["players"][0]["rounds"][3]["score"] = "WD"
    results["players"].append(
        {"id": "pgatour:90100", "rounds": [{"round": 1, "date": "2025-06-27", "score": 73}]}
    )
    links = body("bodies/transfer_identity_2025.json")
    responses = {FEEDER_ENTRIES: (200, roster), FEEDER_OPEN: (200, results), IDENTITY: (200, links)}
    first = collect(tmp_path, server=Recorded(responses))

    members = member_view(first.out)
    assert members[("college-2024", "ncaa:1003")] == ("ambiguous", None)  # candidate only
    assert members[("feeder-2025", "kft:3002")] == ("ambiguous", None)  # conflicting confirmations
    assert members[("feeder-2025", "pgatour:90100")] == ("linked", "pgatour:90100")  # source ID
    assert cohort_rounds(first.report, "feeder-2025") == (3, 3, 6, 1)

    # One member gains a confirmation while another loses one. The gain is one even though
    # the total number linked in this cohort has not changed.
    revised = {
        "links": [link for link in links["links"] if link["source_player_id"] != "ncaa:1002"]
    }
    revised["links"].append(
        {
            "source_player_id": "ncaa:1003",
            "pgatour_id": "pgatour:90001",
            "status": "confirmed",
            "known_on": "2025-06-01",
        }
    )
    followup = {**responses, IDENTITY: (200, revised)}
    second = collect(tmp_path, retrieved_at=T2, server=Recorded(followup))
    coverage = json.loads((second.out / "coverage.json").read_text(encoding="utf-8"))["cohorts"]
    assert coverage["college-2024"]["linked"] == first.report.cohorts["college-2024"]["linked"] == 2
    assert {cohort: row.get("new_links") for cohort, row in coverage.items()} == {
        "amateur-2024": 0,
        "college-2024": 1,
        "feeder-2025": 0,
    }
    repeated = collect(tmp_path, retrieved_at=T3, server=Recorded(followup))
    assert repeated.report.cohorts["college-2024"]["new_links"] == 0

    # The first decision is reproducible after the confirmations change.
    rows = transfer_rows(repeated, T1)
    unresolved_scores = rows.loc[~rows["resolved"] & rows["state"].eq("observed")]
    assert unresolved_scores["player_id"].isna().all()
    assert set(zip(unresolved_scores["event_id"], unresolved_scores["score"], strict=True)) == {
        ("cr-2024", 69),
        ("cr-2024", 72),
        ("cr-2024", 73),
        ("am-2024", 79),
        ("fd-2025-a", 74),
        ("fd-2025-a", 75),
    }
    missing = rows.loc[rows["state"].eq("unavailable")]
    assert len(missing) == 5 and missing["score"].isna().all()
    direct = rows.loc[rows["player_id"].eq("pgatour:90100")]
    assert len(direct) == 1 and direct["resolved"].all() and direct["course"].isna().all()
    model = fit_transfer(rows, fit_before="2025-07-01")
    expected_fit = fit_transfer(rows.loc[rows["score"].notna()], fit_before="2025-07-01")
    assert model.circuits["shared_players"].to_dict() == {"amateur": 0, "college": 1, "feeder": 1}
    assert_frame_equal(model.circuits, expected_fit.circuits)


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
    # Each acquired source is a snapshot of its actual response, minimized before it was stored:
    # its hash and dates, the hash of the payload as served, and only the fields its parser reads.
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
        assert json_keys(record["response"]) <= MINIMAL_FIELDS[source["kind"]], source["id"]
        served = served_sha256(recorded_body(source["url"]))
        assert record["value"]["raw_sha256"] == served, source["id"]
    # A malformed 200 is hashed as served and stored without its body.
    malformed = stored[reported["feeder-classic-2025"]["hash"]]
    assert malformed["response"] is None
    served = served_sha256(recorded_body(f"{SITE}/feeder/results/fd-2025-b"))
    assert malformed["value"]["raw_sha256"] == served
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
    base = tmp_path / "backfill"
    run = collect(base)

    files = output_files(run.out)
    assert {"members.json", "rounds.json", "coverage.json"} <= set(files)
    # Minimized before storing: the snapshot store holds no private field either.
    stored = output_files(run.snapshots)
    assert any(path.startswith("records") for path in stored)
    assert leaks(files) == {}
    assert leaks(stored) == {}

    # A roster refetched malformed, still carrying contact details and a birth date: its body is
    # never stored, and the earlier evidence stands.
    exposed = {
        "players": [
            {
                "id": "ncaa:1001",
                "name": "Avery Quill",
                "birth_date": "2005-02-11",
                "email": "avery.quill@example.test",
                "phone": "+1-555-0101",
            }
        ]
    }
    again = collect(base, retrieved_at=T2, server=Recorded({CLASS: (200, exposed)}))

    assert dispositions(again.report)["college-class-2024"] == "malformed"
    assert member_view(again.out) == BASE_MEMBERS
    assert leaks(output_files(again.out)) == {}
    assert leaks(output_files(again.snapshots)) == {}
    hashes = {source["id"]: source["hash"] for source in again.report.sources}
    record = {r["hash"]: r for r in load_records(again.snapshots)}[hashes["college-class-2024"]]
    assert record["response"] is None
    assert record["value"]["raw_sha256"] == served_sha256(exposed)

    # A remote error can echo private text, and a listed non-score can carry a scorer's note.
    # Neither text is needed to retain the corresponding unavailable source or round.
    echoed = "contact avery.quill@example.test (born 2005-02-11)"
    note = "WD; scorer's internal note: Cedar Falls Synthetic"
    results = recorded_body(REGIONAL)
    results["players"][0]["rounds"][0]["score"] = note
    third = collect(
        base,
        retrieved_at=T3,
        server=Recorded(
            {CLASS: (200, {"errors": [{"message": echoed}]}), REGIONAL: (200, results)}
        ),
    )
    assert dispositions(third.report)["college-class-2024"] == "unavailable"
    assert member_view(third.out) == BASE_MEMBERS
    assert cohort_rounds(third.report, "college-2024") == (5, 3, 7, 4)
    files = output_files(third.out) | output_files(third.snapshots)
    assert leaks(files) == {}
    assert all(
        echoed.encode() not in value and note.encode() not in value for value in files.values()
    )
    transfer = transfer_rows(third, T3).to_json()
    assert leaks({"transfer view": transfer.encode()}) == {}


def test_default_client_keeps_no_full_bodies(tmp_path, monkeypatch):
    # The default client, offline: every httpx client built without a transport gets the
    # recordings. One source, so the default throttle never waits.
    server = Recorded()
    real_init = httpx.Client.__init__

    def offline(self, *args, **kwargs):
        if kwargs.get("transport") is None:
            kwargs["transport"] = httpx.MockTransport(server)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.Client, "__init__", offline)
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    for name in ("FANTASYGOLF_DB", "FANTASYGOLF_CACHE", "FANTASYGOLF_REPORTS"):
        monkeypatch.setenv(name, str(tmp_path / "env" / name.lower()))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest["sources"] = [s for s in manifest["sources"] if s["id"] == "college-class-2024"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    report = collect_cohorts(path, tmp_path / "snapshots", tmp_path / "out", retrieved_at=T1)

    assert server.requested == [CLASS]
    assert dispositions(report) == {"college-class-2024": "acquired"}
    assert member_view(tmp_path / "out") == {
        ("college-2024", f"ncaa:{n}"): ("unlinked", None) for n in range(1001, 1006)
    }
    (record,) = load_records(tmp_path / "snapshots")
    assert record["value"]["raw_sha256"] == served_sha256(recorded_body(CLASS))
    # No raw cache of the full body under the snapshot root, nor anywhere else the run wrote.
    assert leaks(output_files(tmp_path)) == {}


def test_redated_roster_keeps_membership_known_at_as_of(tmp_path):
    base = tmp_path / "backfill"
    # The class roster updated in place: now dated after the cutoff, with one more player.
    redated = body("bodies/college_class_2024.json")
    redated["known_on"] = "2025-08-15"
    redated["players"].append({"id": "ncaa:1008", "name": "Rowan Pell", "team": "North Ridge"})
    no_gaps = {"college-2024": [], "amateur-2024": [], "feeder-2025": []}

    # The feeder entry list is down on the first run: that cohort has no members yet and says so.
    first = collect(base, retrieved_at=T1, server=Recorded({FEEDER_ENTRIES: (404, {})}))

    assert dispositions(first.report) == {**BASE_DISPOSITIONS, "feeder-entries-2025": "unavailable"}
    assert member_view(first.out) == {
        key: value for key, value in BASE_MEMBERS.items() if key[0] != "feeder-2025"
    }
    assert first.report.cohorts["feeder-2025"]["members"] == 0
    gaps = {c: row["entry_sources_without_evidence"] for c, row in first.report.cohorts.items()}
    assert gaps == {**no_gaps, "feeder-2025": ["feeder-entries-2025"]}

    # The re-dated roster is acquired, but the 2025-06-30 view keeps the roster known then.
    second = collect(base, retrieved_at=T2, server=Recorded({CLASS: (200, redated)}))

    assert dispositions(second.report) == BASE_DISPOSITIONS
    assert member_view(second.out) == BASE_MEMBERS
    assert counts(second.report)["college-2024"] == settled(BASE_COUNTS)["college-2024"]
    gaps = {c: row["entry_sources_without_evidence"] for c, row in second.report.cohorts.items()}
    assert gaps == no_gaps

    # A malformed refetch changes nothing either.
    third = collect(base, retrieved_at=T3, server=Recorded({CLASS: (200, {"roster": "updating"})}))

    assert dispositions(third.report) == {**BASE_DISPOSITIONS, "college-class-2024": "malformed"}
    assert member_view(third.out) == BASE_MEMBERS
    assert counts(third.report) == settled(BASE_COUNTS)

    # Control: with the cutoff past its date, the re-dated roster and its new player are the view.
    moved = collect(
        base, retrieved_at=T4, as_of="2025-12-31", server=Recorded({CLASS: (200, redated)})
    )

    assert member_view(moved.out) == {
        **BASE_MEMBERS,
        ("college-2024", "ncaa:1008"): ("unlinked", None),
    }
    college = counts(moved.report)["college-2024"]
    assert (college["members"], college["unlinked"], college["new_players"]) == (6, 3, 1)


def test_feeder_results_are_acquired_from_pgatour_graphql(tmp_path):
    server = Recorded({MASTERS_ROSTER: (200, ROSTER_BODY)})
    run = collect(
        tmp_path / "closing-day", server=server, sources=PAST_MANIFEST_SOURCES, as_of="2024-04-14"
    )

    # One POST per source, built from the registry: the recorded GraphQL document and variables.
    want = [
        {
            "url": GRAPHQL_URL,
            "body": {
                "operationName": "TournamentPastResults",
                "query": ENDPOINTS["event_results"].query,
                "variables": {
                    "tournamentPastResultsId": fields["tournament_id"],
                    "year": fields["year"],
                },
            },
        }
        for fields, _ in PAST_SOURCES.values()
    ]
    assert sorted(run.server.posted, key=canonical) == sorted(want, key=canonical)
    assert dispositions(run.report) == PAST_DISPOSITIONS
    # A kind with no adapter is reported, never fetched.
    assert UNSUPPORTED_URL not in run.server.requested
    entry = {s["id"]: s for s in run.report.sources}["college-results-site"]
    assert (entry["status"], entry["hash"]) == (None, None)
    written = json.loads((run.out / "coverage.json").read_text(encoding="utf-8"))
    assert [(s["id"], s["disposition"]) for s in written["sources"]] == [
        (s["id"], s["disposition"]) for s in run.report.sources
    ]

    # Every listed round of every player, dated the closing day; a team event adds none.
    rounds = past_rounds("masters-1995") | past_rounds("genesis-2023") | past_rounds("masters-2024")
    assert round_view(run.out) == rounds
    per_event = {}
    for row in rounds:
        per_event[row[2]] = per_event.get(row[2], 0) + 1
    # Players times rounds listed: 1995 47x4, 38x2, 1x1; 2023 68x4, 60x2, 1x1; 2024 60x4, 29x2.
    assert per_event == {"R1995014": 265, "R2023007": 393, "R2024014": 298}
    crenshaw = {
        ("pgatour:01235", "major", "R1995014", n, None, "1995-04-09", score, "observed")
        for n, score in enumerate((70, 67, 69, 68), start=1)
    }
    assert crenshaw <= rounds
    # Doug Ford withdrew after round 1: one row, nothing invented for rounds 2 to 4.
    assert {row for row in rounds if row[0] == "pgatour:01359"} == {
        ("pgatour:01359", "major", "R1995014", 1, None, "1995-04-09", 88, "observed")
    }

    # Each row names its own source's snapshot, which holds a minimized response and the hash of
    # the payload as served.
    hashes = {s["id"]: s["hash"] for s in run.report.sources}
    evidence: dict[str, set] = {}
    for row in load_rows(run.out / "rounds.json"):
        evidence.setdefault(row["event_id"], set()).add(row["source_hash"])
    assert evidence == {event: {hashes[name]} for name, event in PAST_EVENTS.items()}
    stored = {record["hash"]: record for record in load_records(run.snapshots)}
    for name, (_, file) in PAST_SOURCES.items():
        record = stored[hashes[name]]
        assert record["value"]["raw_sha256"] == served_sha256(past_results(file)), name
        assert json_keys(record) & UNNEEDED_PAST_RESULTS_FIELDS == set(), name

    # The amateurs' rounds count for their cohort; the team-only entrant has none, none missing.
    assert cohort_rounds(run.report, "masters-amateurs-2024") == (3, 2, 6, 0)

    # The day before the closing day, that event's rounds are out of the view.
    early = collect(
        tmp_path / "eve",
        server=Recorded({MASTERS_ROSTER: (200, ROSTER_BODY)}),
        sources=PAST_MANIFEST_SOURCES,
        as_of="2024-04-13",
    )

    assert round_view(early.out) == past_rounds("masters-1995") | past_rounds("genesis-2023")
    assert cohort_rounds(early.report, "masters-amateurs-2024") == (3, 0, 0, 0)


def test_pgatour_rounds_without_a_score_stay_missing(tmp_path):
    masters = past_results("2024_masters_tournament.json")
    players = {e["id"]: e for e in masters["data"]["tournamentPastResults"]["players"]}
    players["56513"]["rounds"][1]["score"] = "-"
    players["63807"]["rounds"][2]["score"] = "0"
    broken = {"data": {"tournamentPastResults": {"id": "R2023007", "players": "pending"}}}
    server = Recorded(
        {MASTERS_ROSTER: (200, ROSTER_BODY)},
        past_results={("R2024014", 20240): (200, masters), ("R2023007", 20230): (200, broken)},
    )
    run = collect(
        tmp_path / "backfill", server=server, sources=PAST_MANIFEST_SOURCES, as_of="2024-06-30"
    )

    assert dispositions(run.report) == {**PAST_DISPOSITIONS, "genesis-2023": "malformed"}
    recorded = past_rounds("masters-2024")
    stubbs = ("pgatour:56513", "major", "R2024014", 2, None, "2024-04-14")
    shipley = ("pgatour:63807", "major", "R2024014", 3, None, "2024-04-14")
    assert {stubbs + (76, "observed"), shipley + (80, "observed")} <= recorded
    rescored = recorded - {stubbs + (76, "observed"), shipley + (80, "observed")}
    rescored |= {stubbs + (None, "unavailable"), shipley + (None, "unavailable")}
    # Missing, never zero and never dropped; the malformed event contributes nothing.
    assert round_view(run.out) == past_rounds("masters-1995") | rescored
    assert cohort_rounds(run.report, "masters-amateurs-2024") == (3, 2, 4, 2)

    hashes = {s["id"]: s["hash"] for s in run.report.sources}
    stored = {record["hash"]: record for record in load_records(run.snapshots)}
    assert stored[hashes["masters-2024"]]["value"]["raw_sha256"] == served_sha256(masters)
    assert stored[hashes["genesis-2023"]]["response"] is None
    assert stored[hashes["genesis-2023"]]["value"]["raw_sha256"] == served_sha256(broken)


SYN_NCAA = "ncaa:syn-entrant"
SYN_PGAT = "pgatour:990081"
SYN_LINK = (
    {"id": "syn-link", "kind": "identity", "url": f"{SITE}/syn-links"},
    {
        "links": [
            {
                "source_player_id": SYN_NCAA,
                "pgatour_id": SYN_PGAT,
                "status": "confirmed",
                "known_on": "2024-05-01",
            }
        ]
    },
)


def synthetic_roster(cohort, *player_ids):
    return (
        {"id": cohort, "kind": "entries", "cohort": cohort, "url": f"{SITE}/{cohort}"},
        {"known_on": "2024-05-01", "players": [{"id": pid} for pid in player_ids]},
    )


def synthetic_event(source_id, event_id, player_id, *rounds, url):
    return (
        {"id": source_id, "kind": "rounds", "circuit": "college", "url": url},
        {
            "event": {"id": event_id},
            "players": [
                {
                    "id": player_id,
                    "rounds": [
                        {"round": number, "date": day, "score": score}
                        for number, day, score in rounds
                    ],
                }
            ],
        },
    )


def collect_recordings(root: Path, *recordings, retrieved_at=T1) -> CoverageReport:
    sources = []
    for source, payload in recordings:
        filename = f"{source['id']}.json"
        (root / filename).write_text(json.dumps(payload), encoding="utf-8")
        sources.append({**source, "recorded_file": filename})
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"as_of": "2025-06-30", "sources": sources}), encoding="utf-8")
    return collect_cohorts(manifest, root / "snapshots", root / "out", retrieved_at=retrieved_at)


def test_roster_aliases_share_one_observed_round_per_cohort(tmp_path):
    report = collect_recordings(
        tmp_path,
        synthetic_roster("syn-college", SYN_NCAA, SYN_PGAT),
        synthetic_roster("syn-invitational", SYN_PGAT),
        SYN_LINK,
        synthetic_event(
            "syn-official", "syn-regional", SYN_PGAT, (1, "2024-05-20", 71), url=f"{SITE}/official"
        ),
    )
    out = tmp_path / "out"
    assert member_view(out) == {
        ("syn-college", SYN_NCAA): ("linked", SYN_PGAT),
        ("syn-college", SYN_PGAT): ("linked", SYN_PGAT),
        ("syn-invitational", SYN_PGAT): ("linked", SYN_PGAT),
    }

    fields = ["cohort", "player_id", "event_id", "round", "score", "resolved"]
    rounds = replay_transfer(out, tmp_path / "snapshots")[fields]
    coverage = {
        cohort: tuple(row[field] for field in ("members", "observed_rounds", "new_rounds"))
        for cohort, row in report.cohorts.items()
    }
    assert (coverage, sorted(rounds.itertuples(index=False, name=None))) == (
        {"syn-college": (2, 1, 1), "syn-invitational": (1, 1, 1)},
        [
            ("syn-college", SYN_PGAT, "syn-regional", 1, 71, True),
            ("syn-invitational", SYN_PGAT, "syn-regional", 1, 71, True),
        ],
    )


def test_official_copy_of_previously_observed_round_gains_nothing(tmp_path):
    roster = synthetic_roster("syn-college", SYN_NCAA)
    listed_round = (1, "2024-05-20", 71)
    original = synthetic_event(
        "syn-original", "syn-regional", SYN_NCAA, listed_round, url=f"{SITE}/college-results"
    )
    official = synthetic_event(
        "syn-official", "syn-regional", SYN_PGAT, listed_round, url=f"{SITE}/official"
    )
    expanded = synthetic_event(
        "syn-official",
        "syn-regional",
        SYN_PGAT,
        listed_round,
        (2, "2024-05-21", 69),
        url=f"{SITE}/official",
    )
    baseline = collect_recordings(tmp_path, roster, SYN_LINK, original)
    with_official = collect_recordings(
        tmp_path, roster, SYN_LINK, original, official, retrieved_at=T2
    )
    with_extra_round = collect_recordings(
        tmp_path, roster, SYN_LINK, original, expanded, retrieved_at=T3
    )

    assert [
        (row["observed_rounds"], row["new_rounds"])
        for report in (baseline, with_official, with_extra_round)
        for row in report.cohorts.values()
    ] == [(1, 1), (1, 0), (2, 1)]


def test_recorded_graphql_errors_keep_previous_successful_rounds(tmp_path):
    source = {
        "id": "syn-feeder",
        "kind": "pgatour_past_results",
        "tournament_id": "R2025901",
        "year": 20250,
        "known_on": "2025-05-18",
        "circuit": "feeder",
    }
    players = [{"player": {"id": "990082"}, "rounds": [{"score": "72"}]}]
    first = collect_recordings(
        tmp_path,
        (source, {"data": {"tournamentPastResults": {"id": "R2025901", "players": players}}}),
    )
    good_hash = first.sources[0]["hash"]
    out, snapshots = tmp_path / "out", tmp_path / "snapshots"
    expected = {("pgatour:990082", "feeder", "R2025901", 1, None, "2025-05-18", 72, "observed")}
    assert round_view(out) == expected

    error_text = "synthetic upstream error detail"
    valid_empty = {"data": {"tournamentPastResults": {"id": "R2025901", "players": []}}}
    failed = collect_recordings(
        tmp_path, (source, {**valid_empty, "errors": [{"message": error_text}]}), retrieved_at=T2
    )
    entry = failed.sources[0]
    failure_record = next(r for r in load_records(snapshots) if r["hash"] == entry["hash"])
    retained = round_view(out)

    assert all(
        error_text.encode() not in content
        for root in (out, snapshots)
        for content in output_files(root).values()
    )
    healthy = collect_recordings(tmp_path, (source, valid_empty), retrieved_at=T3)
    assert (healthy.sources[0]["disposition"], round_view(out)) == ("acquired", set())

    assert (entry["disposition"], entry["evidence_hash"], failure_record["response"], retained) == (
        "unavailable",
        good_hash,
        None,
        expected,
    )


def test_distinct_recorded_events_share_a_published_url(tmp_path):
    published_url = f"{SITE}/college-results/two-events"
    report = collect_recordings(
        tmp_path,
        synthetic_roster("syn-college", SYN_PGAT),
        synthetic_event(
            "syn-qualifier-file",
            "syn-qualifier",
            SYN_PGAT,
            (1, "2024-05-20", 71),
            url=published_url,
        ),
        synthetic_event(
            "syn-final-file", "syn-final", SYN_PGAT, (1, "2024-05-22", 68), url=published_url
        ),
    )
    out = tmp_path / "out"
    event_sources = {s["id"]: s["hash"] for s in report.sources if s["kind"] == "rounds"}
    written = {
        (row["event_id"], row["score"], row["source_hash"])
        for row in load_rows(out / "rounds.json")
    }
    replay = replay_transfer(out, tmp_path / "snapshots")
    assert (written, sorted(zip(replay["event_id"], replay["score"], strict=True))) == (
        {
            ("syn-qualifier", 71, event_sources["syn-qualifier-file"]),
            ("syn-final", 68, event_sources["syn-final-file"]),
        },
        [("syn-final", 68), ("syn-qualifier", 71)],
    )


def capture_legacy_recordings(snapshots, *recordings):
    for source, payload in recordings:
        url = source["url"]
        capture(
            snapshots,
            {
                "key": f"cohorts/{source['kind']}/{url}",
                "source_url": url,
                "request": {"method": "GET", "url": url},
                "response": payload,
                "value": {"disposition": "acquired", "raw_sha256": served_sha256(payload)},
                "state": "observed",
                "published_at": None,
                "publication_verified": False,
                "retrieved_at": T1,
                "effective_from": None,
                "effective_to": None,
                "parser_version": "cohorts/2",
            },
        )


def test_legacy_manifest_replay_survives_later_event_from_same_url(tmp_path):
    from fantasygolf.sources.cohorts import cohort_rounds as transfer_view

    published_url = f"{SITE}/college-results/two-events"
    roster = synthetic_roster("syn-college", SYN_PGAT)
    original_event = synthetic_event(
        "syn-qualifier-file", "syn-qualifier", SYN_PGAT, (1, "2024-05-20", 71), url=published_url
    )
    original_manifest = tmp_path / "original-manifest.json"
    original_manifest.write_text(
        json.dumps({"as_of": "2025-06-30", "sources": [roster[0], original_event[0]]}),
        encoding="utf-8",
    )
    snapshots = tmp_path / "snapshots"
    capture_legacy_recordings(snapshots, roster, original_event)

    def replay():
        return transfer_view(
            [],
            [],
            decision_at=T1,
            records=load_records(snapshots),
            source_manifest=original_manifest,
        )

    before = replay()
    fields = ["cohort", "source_player_id", "player_id", "event_id", "round", "score"]
    assert list(before[fields].itertuples(index=False, name=None)) == [
        ("syn-college", SYN_PGAT, SYN_PGAT, "syn-qualifier", 1, 71)
    ]

    later_event = synthetic_event(
        "syn-final-file", "syn-final", SYN_PGAT, (1, "2024-05-22", 68), url=published_url
    )
    collect_recordings(tmp_path, roster, later_event, retrieved_at=T2)
    assert replay_transfer(tmp_path / "out", snapshots, T2)["event_id"].tolist() == ["syn-final"]

    assert_frame_equal(replay(), before)


def test_final_only_replay_cannot_claim_legacy_qualifier_from_same_url(tmp_path):
    from fantasygolf.sources.cohorts import cohort_rounds as transfer_view

    snapshots = tmp_path / "snapshots"
    published_url = f"{SITE}/college-results/two-events"
    roster = synthetic_roster("syn-college", SYN_PGAT)
    qualifier = synthetic_event(
        "syn-qualifier-file", "syn-qualifier", SYN_PGAT, (1, "2025-06-28", 71), url=published_url
    )
    original_manifest = tmp_path / "original-manifest.json"
    original_manifest.write_text(
        json.dumps({"as_of": "2025-06-30", "sources": [roster[0], qualifier[0]]}),
        encoding="utf-8",
    )
    capture_legacy_recordings(snapshots, roster, qualifier)

    corrected_qualifier = synthetic_event(
        "syn-qualifier-file", "syn-qualifier", SYN_PGAT, (1, "2025-06-28", 70), url=published_url
    )
    collect_recordings(tmp_path, roster, corrected_qualifier, retrieved_at=T2)
    final = synthetic_event(
        "syn-final-file",
        "syn-final",
        SYN_PGAT,
        (1, "2025-06-30", 68),
        (2, "2025-07-01", 69),
        url=published_url,
    )
    collect_recordings(tmp_path, roster, final, retrieved_at=T3)

    fields = ["event_id", "round", "score"]
    records = load_records(snapshots)
    for cutoff, score in ((T1, 71), (T2, 70), (T3, 70)):
        replay = transfer_view(
            [], [], decision_at=cutoff, records=records, source_manifest=original_manifest
        )
        assert list(replay[fields].itertuples(index=False, name=None)) == [
            ("syn-qualifier", 1, score)
        ]

    out = tmp_path / "out"
    # Only the final's cutoff-day round enters the final export, starting at its own retrieval.
    for cutoff, expected in ((T3, [("syn-final", 1, 68)]), (T2, []), (T1, [])):
        replay = replay_transfer(out, snapshots, cutoff)
        assert list(replay[fields].itertuples(index=False, name=None)) == expected, cutoff


def test_alias_conflict_and_correction_update_member_coverage_and_gains(tmp_path):
    invitational_alias = "college:syn-invitational-entrant"
    link_source, link_payload = SYN_LINK
    (college_link,) = link_payload["links"]
    links = (
        link_source,
        {"links": [college_link, {**college_link, "source_player_id": invitational_alias}]},
    )
    college = synthetic_roster("syn-college", SYN_NCAA)
    invitational = synthetic_roster("syn-invitational", invitational_alias)
    regional = synthetic_event(
        "syn-college-results",
        "syn-regional",
        SYN_NCAA,
        (1, "2024-05-20", 71),
        url=f"{SITE}/college-results",
    )
    fields = (
        "members_with_rounds",
        "observed_rounds",
        "missing_rounds",
        "conflicting_rounds",
        "new_rounds",
    )
    coverage = {}
    # The second collection reads the conflicting outputs when it computes gains.
    for phase, score, retrieved_at in (("conflicting", 73, T1), ("corrected", 71, T2)):
        invitational_results = synthetic_event(
            "syn-invitational-results",
            "syn-regional",
            invitational_alias,
            (1, "2024-05-20", score),
            url=f"{SITE}/invitational-results",
        )
        report = collect_recordings(
            tmp_path,
            college,
            invitational,
            links,
            regional,
            invitational_results,
            retrieved_at=retrieved_at,
        )
        for member in load_rows(tmp_path / "out" / "members.json"):
            cohort = member["cohort"]
            coverage[phase, cohort] = {
                "member_rounds": (member["observed_rounds"], member["missing_rounds"]),
                **{field: report.cohorts[cohort][field] for field in fields},
            }

    conflicting = {
        "member_rounds": (0, 1),
        "members_with_rounds": 0,
        "observed_rounds": 0,
        "missing_rounds": 1,
        "conflicting_rounds": 1,
        "new_rounds": 0,
    }
    corrected = {
        "member_rounds": (1, 0),
        "members_with_rounds": 1,
        "observed_rounds": 1,
        "missing_rounds": 0,
        "conflicting_rounds": 0,
        "new_rounds": 1,
    }
    assert coverage == {
        ("conflicting", "syn-college"): conflicting,
        ("conflicting", "syn-invitational"): conflicting,
        ("corrected", "syn-college"): corrected,
        ("corrected", "syn-invitational"): corrected,
    }


def test_cohort_replay_ignores_unrelated_unavailable_snapshot(tmp_path):
    collect_recordings(
        tmp_path,
        synthetic_roster("syn-college", SYN_PGAT),
        synthetic_event(
            "syn-official", "syn-regional", SYN_PGAT, (1, "2024-05-20", 71), url=f"{SITE}/official"
        ),
    )
    out, snapshots = tmp_path / "out", tmp_path / "snapshots"
    before = replay_transfer(out, snapshots)
    assert before["score"].tolist() == [71]

    url = f"{SITE}/availability"
    capture(
        snapshots,
        {
            "key": f"availability/{SYN_PGAT}",
            "source_url": url,
            "request": {"method": "GET", "url": url},
            "response": {"status": 404, "body": None},
            "value": None,
            "state": "unavailable",
            "published_at": None,
            "publication_verified": False,
            "retrieved_at": T1,
            "effective_from": None,
            "effective_to": None,
            "parser_version": "access/2",
        },
    )

    assert_frame_equal(replay_transfer(out, snapshots), before)
