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

## International rounds (`fantasygolf.sources.international`)

Major-only entrants have no PGA Tour history to project from, so their evidence is DP World Tour
and other circuits' rounds. Those rounds are only useful if each is counted once, attributed to
the right player and limited to what was knowable at the decision. The module turns recorded
results (docs/data-source.md, International results) into round observations in the shared round
schema below. It imports no local analytics code beyond the snapshot store.

### Public interface

| function | does |
|---|---|
| `collect_international(source_manifest: Path, snapshot_root: Path, output_root: Path) -> CoverageReport` | Captures each acquired public source as one `observed` snapshot (key `international/<circuit>/<circuit event id>`, `source_url` the manifest `url`, `response` the recorded body, `value` the parsed rounds, `parser_version` `international-rounds-v1`), then writes the coverage report to `<output_root>/international_coverage.json` and returns it. The same manifest again captures the same snapshots and writes nothing new to the store. |
| `normalize_rounds(records, identity_links, decision_at: str) -> DataFrame` | One row per (player, event, round) observation from the records available at `decision_at`, in the round schema. The result does not depend on the order of either input. |

`records` is `load_records(snapshot_root)` (other keys are ignored); `identity_links` is the
links file's `links` list.

### Round schema

The shared contract for round-level evidence: the domestic round adapter, when it exists, emits
the same columns.

| column | meaning |
|---|---|
| `player_id` | the canonical (PGA Tour) id from the identity link available at `decision_at`; missing when there is none |
| `resolved` | False exactly when `player_id` is missing |
| `player_name` | the name as the source published it |
| `source_player_ids` | every circuit-local id the row came from, as `<circuit>:<id>` |
| `circuits` | the circuits sanctioning the event: two for a co-sanctioned event |
| `event_id` | one id per real event: `<circuit>:<event id>`, joined with `+` for a co-sanctioned event (`DPWT:E2024-011+SUN:SS-24-07`) |
| `event_name` | the event's published name |
| `round` | round number |
| `round_date` | the date the round was played (a timestamp; missing when unpublished) |
| `score` | strokes; never missing |
| `source_urls` | every source URL the observation came from |
| `snapshot_hashes` | every archived snapshot it came from |

Rows are ordered by event, round, player id, then circuit-local ids. A round without a player
id, round number or score is not an observation: it is left out of the rows and listed in the
coverage report's `incomplete_records`.

### Linkage evidence

A circuit-local player id becomes a canonical id only through a dated identity link, never
through a name. Links are evidence like any snapshot and are chosen with `select_as_of`, so
they follow the store's precedence:

- A link is available at `decision_at` when `retrieved_at <= decision_at`, or when
  `publication_verified` and `published_at <= decision_at`; compared as instants. A link
  retrieved after the decision does not resolve it, so the decision's rows stay as they were.
- Per evidence URL the latest available link wins. Available links from different evidence that
  name different canonical ids leave the player unresolved.
- An unresolved row stays in the frame, flagged, with no canonical id, so it cannot enter a
  player's features. Two namesakes stay apart because their circuit-local ids differ.

### Deduplication

An observation is identified by (player, event, round): the canonical id when resolved, else
(circuit, circuit-local id); `event_id` as above; the round number.

- Co-sanctioned event ids are joined from the `co_sanctioned_with` declarations of every selected
  document, so either circuit's page is enough to join them.
- Rounds of one observation merge into one row holding every source URL and snapshot hash, so a
  co-sanctioned round counts once with both references kept.
- Merging goes through identity links only. If a player is unresolved in one circuit's page of a
  co-sanctioned event, that page's round stays its own unresolved row.
- Sources that disagree on a merged round's score or date make it no observation: it is left out.
- Per key the store's selection picks the document: the latest available capture of a page, and
  two pages for the same circuit event must agree or the event contributes nothing.

### Coverage report

`CoverageReport` (and the JSON file, the same fields) holds lists of plain mappings:

| field | entries |
|---|---|
| `acquired_sources` | `{source, circuit, url, event_id, rounds, snapshot_hash}` per acquired source |
| `unavailable_sources` | `{source, circuit, url, disposition}` per source not acquired; a paid source and a missing recording have different dispositions |
| `incomplete_records` | `{source, event_id, source_player_id, round, field, disposition}` per missing field of an acquired round |
| `weak_overlap` | `{circuit, shared_players, players}` per acquired circuit whose linked canonical players number fewer than the manifest's `min_shared_players` |
| `min_shared_players` | the threshold used |

Shared players are counted against every link in the links file, whatever its date (evidence
that disagrees still leaves a player unlinked): the report describes the evidence as it stands,
not a decision. A circuit with nothing acquired is an
acquisition gap in `unavailable_sources`, never a weak-overlap entry.
