# Design

## Decision-time evidence (`fantasygolf.sources.snapshots`)

A decision (a pick, a trade check) must be reproducible from the evidence that was knowable when
it was made. `RawCache` in `fetch.py` keeps only the current response for a request and overwrites
it, so it cannot answer "what did we know on January 17?". The snapshot store answers it: every
version of every piece of evidence is kept, selection happens at an explicit cutoff, and the
selection is frozen into a manifest that later evidence cannot change. The module imports no local
analytics code.

### Public interface

| function | does |
|---|---|
| `capture(root: Path, record: dict) -> str` | Stores one snapshot and returns its content hash (sha256 hex). The same record again returns the same hash and writes nothing. |
| `load_records(root: Path) -> list[dict]` | Every stored snapshot: the sanitized record plus `hash`, `request_sha256`, `response_sha256`. A file whose content no longer hashes to its name raises `ValueError`. |
| `select_as_of(records, decision_at: str) -> DataFrame` | One row per key, ordered by key, with columns `key`, `state`, `value`, `hash`, `availability`. The result does not depend on input order. |
| `freeze_selection(root: Path, decision_at: str, selected) -> Path` | Writes the manifest for a decision once. The same selection again returns the existing path; a different one raises `FileExistsError`. Every non-null hash must be in the archive. |

### Record schema

| field | meaning |
|---|---|
| `key` | what the evidence is about, e.g. `R2026010/player:46046/status` |
| `source_url` | where it came from; selection compares sources by this |
| `request` | `{method, url, params, body}`; `headers` are dropped before hashing and storage, so no authentication value reaches disk |
| `response` | the raw JSON body |
| `value` | what the evidence parser read from the response |
| `state` | `observed`, `absent` (the source says explicitly there is none) or `unavailable` (the retrieval failed) |
| `published_at` | when the source says the fact was published (optional) |
| `publication_verified` | whether independent evidence (a verified archive) attests `published_at` |
| `retrieved_at` | when we captured it (required) |
| `effective_from`, `effective_to` | the interval the fact applies to (optional) |
| `parser_version` | the parser that produced `value` |

Unknown fields are refused. Timestamps are ISO 8601 with an offset (`Z` or `+hh:mm`); a naive
timestamp is refused. They are stored as given and compared as instants, never as text.

### Storage

- Snapshots: `<root>/records/<hash[:2]>/<hash>.json`. The hash is sha256 of the canonical JSON of
  the sanitized record, so it covers the content and `retrieved_at` but never headers. Files are
  written to a temp file and hard-linked into place, which fails rather than replacing an existing
  file: the store only appends.
- `request_sha256` and `response_sha256` hash the sanitized request and the response alone, so two
  snapshots of the same request (or the same body) can be matched.
- Manifests: `<root>/manifests/<decision_at in UTC, YYYYMMDDTHHMMSSffffffZ>.json`, holding
  `{"decision_at": ..., "selected": [{key, hash, state, value, availability}, ...]}`, created the
  same exclusive way.

### Timestamp precedence

Availability is decided at selection, against the cutoff `decision_at` (inclusive):

1. `retrieved_at <= decision_at`: availability `captured`, known from its retrieval time. A capture
   we actually made before the decision.
2. Else `publication_verified` and `published_at <= decision_at`: availability `reconstructed`,
   known from its publication time. A verified predecision archive: retrieved later, but
   independent evidence shows it was public before the decision.
3. Else `retrospective`: ignored. An unverified `published_at` claim is not enough.

`effective_from` and `effective_to` never make evidence available earlier and do not filter the
selection; they describe the fact, not when it became knowable. A withdrawal published on
January 18 with an effective date of January 16 cannot change a January 17 selection.

### Selection

- Per key and source, the available record with the latest availability time wins (ties: later
  `retrieved_at`, then hash). An `unavailable` record never displaces an `observed` or `absent`
  one: a failed retrieval says nothing about the fact.
- Across sources, the winners' `(state, value)` must agree; then the row takes the most recent
  winner's hash and availability. If they disagree the key is `unresolved`, with no value, hash
  or availability. `unavailable` winners take part only when no source has anything else.
- A key with no available record is `unobserved`, with no value, hash or availability.
- `absent` and `unavailable` rows keep their hash but carry no value.

### Archive verification

Two checks keep a decision honest:

- **Content**: `load_records` recomputes each snapshot's hash and refuses a file whose content
  does not match its name, so an edited archive is never read silently.
- **Publication**: `reconstructed` relies on `publication_verified`, which the caller sets only
  when an independent archive attests `published_at`. Unverified publication times never move
  evidence before its retrieval.

A frozen manifest is the record of a decision: later captures, including verified backdated
corrections that would change a fresh `select_as_of`, never rewrite it.

## Complete cohorts (`fantasygolf.sources.cohorts`)

A model trained only on players who reached the PGA TOUR learns from survivors. To measure what
amateur, college and feeder evidence adds, each cohort holds everyone who entered (non-earners,
players never matched to a PGA TOUR ID, players with missing rounds), chosen from records dated
before any professional outcome. docs/data-source.md describes the manifest, payloads and
dispositions.

### Public interface

`collect_cohorts(source_manifest, snapshot_root, output_root, *, client=None, retrieved_at=None)
-> CoverageReport`. `client` is any object with `get_json(url, params=None) -> dict` that raises
`FetchError` (default: a `PoliteClient`); `retrieved_at` is the run's ISO 8601 time with an offset
(default: now, UTC). `CoverageReport` holds `as_of`, `retrieved_at`, `sources` (one entry per
manifest source, in manifest order) and `cohorts`.

### Steps

1. **Acquire.** Every manifest source is fetched once and captured in the snapshot store under
   the key `cohorts/<kind>/<url>` with `parser_version` `cohorts/1`.
2. **Evidence.** `select_as_of(records, retrieved_at)` over those keys picks each source's latest
   `observed` snapshot known at the run's retrieval time; a failed or malformed retrieval never
   displaces it. The view re-parses that snapshot's raw response.
3. **View** as of the manifest's `as_of`, inclusive, dates compared as dates:
   - Members: every player an `entries` source lists, once its `known_on <= as_of`; one row per
     cohort and source player ID, the earliest `known_on` kept. Earnings, links and rounds never
     add or remove a member.
   - Links: `identity` links with `known_on <= as_of`. Exactly one distinct confirmed PGA TOUR ID
     makes a member `linked`; several confirmed IDs, or only candidates, `ambiguous`; none,
     `unlinked`. `pgatour_id` is null unless `linked`.
   - Rounds: every round a `rounds` source lists dated on or before `as_of`, members or not; one
     row per player, event and round (a round listed twice keeps its first observed score).
4. **Write** `members.json`, `rounds.json` and `coverage.json` under `output_root`, each replaced
   atomically.

### Normalized round (`rounds.json`)

| field | meaning |
|---|---|
| `source_player_id` | the player's ID in the source, e.g. `ncaa:1001` |
| `circuit` | the source's manifest `circuit` |
| `event_id`, `course` | from the payload's `event` |
| `round`, `date` | the round number and its ISO date |
| `score` | the integer score, or null when missing |
| `state` | `observed` (a score) or `unavailable` (listed without a usable score) |
| `source_hash` | the snapshot the row was read from |

A round no source lists has no row: missing evidence is never a zero or an invented round.

### Minimal identity fields

`members.json` rows carry `cohort`, `source_player_id`, `name`, `circuit`, `known_on`,
`link_state`, `pgatour_id`, `observed_rounds` and `missing_rounds`; `rounds.json` carries IDs, not
names; `coverage.json` carries aggregates only, no player ID or name. Nothing else a payload holds
reaches an output. The extreme-rookie selection changes only counts in `coverage.json`. Raw
responses stay in `snapshot_root`, and both roots belong under ignored paths (`data/raw/`,
`reports/`).

### Coverage and gains

Per cohort, over its members as of `as_of`: `members`, `linked`, `ambiguous`, `unlinked`,
`members_with_rounds` (at least one observed round), `observed_rounds`, `missing_rounds`,
`extreme_rookies` (linked members whose `pgatour_id` is in the private selection) and
`entry_sources_without_evidence` (the cohort's entries sources with no observed snapshot at all,
so its membership is known to be incomplete). A cohort whose entries source fails keeps the
members an earlier snapshot holds.

Gains compare against the previous outputs in `output_root`, read before they are replaced:
`new_players` counts members whose cohort and source player ID `members.json` did not have, and
`new_rounds` counts observed member rounds (by player, event and round) that `rounds.json` did not
have as observed. A rerun on the same responses gains nothing and duplicates nothing.
