# Design

## Decision-time evidence (`fantasygolf.sources.snapshots`)

A decision (a pick, a trade check) must be reproducible from the evidence that was knowable when
it was made. `RawCache` in `fetch.py` keeps only the current response for a request and overwrites
it, so it cannot answer "what did we know on January 17?". The snapshot store answers it: every
version of every piece of evidence is kept, selection happens at an explicit cutoff, and the
selection is frozen into a manifest that later evidence cannot change once the cutoff has passed.
The module imports no local analytics code.

### Public interface

| function | does |
|---|---|
| `capture(root: Path, record: dict) -> str` | Stores one snapshot and returns its content hash (sha256 hex). The same record again returns the same hash and writes nothing. |
| `load_records(root: Path) -> list[dict]` | Every stored snapshot: the sanitized record plus `hash`, `request_sha256`, `response_sha256`. A file whose content no longer hashes to its name raises `ValueError`. |
| `select_as_of(records, decision_at: str) -> DataFrame` | One row per key, ordered by key, with columns `key`, `state`, `value`, `hash`, `availability`. The result does not depend on input order. |
| `freeze_selection(root: Path, decision_at: str, selected) -> Path` | Writes the manifest for a decision once. The same selection again returns the existing path; a different one raises `FileExistsError`. Every non-null hash must be in the archive. |
| `freeze_provisional_selection(root: Path, decision_at: str, selected) -> Path` | `freeze_selection` once the cutoff has passed (by the wall clock). While `decision_at` is still ahead the manifest is provisional: a different selection replaces it atomically, the same one leaves it byte for byte. |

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
  `{"decision_at": ..., "selected": [{key, hash, state, value, availability}, ...]}`, one per
  cutoff, created the same exclusive way. The one exception is a provisional manifest (its cutoff
  still ahead), which `freeze_provisional_selection` replaces with a temp file and an atomic
  rename.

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

A frozen manifest is the record of a decision: once its cutoff has passed, later captures,
including verified backdated corrections that would change a fresh `select_as_of`, never rewrite
it. Before then the decision has not been made yet, so the manifest is provisional and the last
selection frozen before the cutoff is the record.

## Access and purse evidence (`fantasygolf.sources.access`)

Who could play an event, and for how much, as known at a decision. The module captures through
the snapshot store above (no second store) and imports no local analytics code.

```sh
python -m fantasygolf.sources.access refresh --manifest SOURCES.json \
    --decision-at CUTOFF --output-root EVIDENCE
```

`main(argv) -> int` runs it in process. `CUTOFF` is ISO 8601 with a UTC offset; a naive time or a
bare date exits 2 before anything is written, and a future cutoff is allowed. A malformed
manifest exits 2 before any capture. Missing, 404, failed and conflicting sources are coverage
dispositions and still exit 0. A passed cutoff whose frozen selection the store no longer
reproduces exits 1 and preserves the frozen file and reports.

### Manifest

`{"sources": [...]}`; other top-level keys are ignored. Each source has a unique `source` name, a
`kind` (`field`, `leaderboard`, `membership`, `routes`, `purse`, `availability`) and a `url`.
Membership takes `tour` and an optional integer `year`. Field, leaderboard, routes and purse
take `event`. `replay` holds recorded responses of the form
`{retrieved_at, status (default 200), body | file, published_at, publication_verified}` with
`file` relative to the manifest. An entry with `replay` works offline. An empty list adds no
captures and reuses the source's existing records. An entry without `replay` fetches live.
Routes and availability always need `replay`. Duplicate source keys and URLs are refused.

### Records

One evidence key per event and kind, whichever source reports it: `<event>/<kind>`, and
`tour:<tour>/membership` for the ranking. Sources for one key that disagree make it `unresolved`.
Each recorded response becomes one snapshot with `source_url` the source's `url`, `request`
`{method: GET, url}`, `response` `{status, body}` (plus `error` for a live failure) and the
response's own `retrieved_at`, `published_at` and `publication_verified`. Routes and availability
store normalized response bodies and use `parser_version` `access/2`. Other sources use `access/1`.

| kind | `value` when observed | `absent` when |
|---|---|---|
| `field` | `{listed, alternates}`: commitments, never starts | the page has no field for the event, or both lists are empty |
| `leaderboard` | `{started}`: outcomes | no player proved a start |
| `membership` | `{year, categories: [{name, players}]}` in ranking order | another tour or `year`, or no players |
| `routes` | `{routes: [{rule, players} or {rule, membership}], exclusions: [{rule, players}]}` | never |
| `purse` | whole dollars (`"$20,000,000"` is 20000000) | null, `"$0"`, no digits, or the event is not on the schedule |
| `availability` | `{player_id, kind}` with `kind` either `injury` or `return` | never |

A start needs a round-one score (45 to 120), a finishing position (`"T12"`, `"3"`), `"CUT"` or
`"MC"`; `"WD"` without a round-one score is no start. Player ids are strings, numeric ones padded
to five digits. A non-2xx status, an empty body or a body of the wrong shape is `unavailable`.
A qualification response needs at least one documented rule. A route with `players: []`
preserves the published criteria without creating an access row. Bodies are the page's kept
queries (`{"queries": [...]}`), the bare data, or an earlier collector's cache envelope
`{"url", "downloaded", "data"}`.

### Availability notices and replay

Each valid response has one PGA TOUR `player_id`, `kind` (`injury`, `withdrawal` or `return`),
and an offset-aware `effective_from`. Its key is `availability/<player>/<reported kind>/<effective UTC>`.
This keeps repeated absences and returns independently selectable and groups repeated versions
of the same dated status. The response retains those three fields only. The snapshot records
`effective_from` and the selected value maps both `injury` and `withdrawal` to the replay kind
`injury`. Invalid notices carry no body or fact.

For downstream replay, read each `observed` availability row from the frozen selection. Take
`player_id` and `kind` from its `value`. Join `hash` to `load_records(root)` and use the record's
`retrieved_at` for `revealed_at` when availability is `captured` or `published_at` when it is
`reconstructed`. The hash retains the source URL and provenance. Use each decision's own
selection, since the selected version may differ across cutoffs. The effective date describes
when the status applies.

### Selection and freezing

Every refresh selects over the whole store with `select_as_of` and freezes only the keys
knowable at the cutoff (`unobserved` rows are left out), through `freeze_provisional_selection`.
Late captures enter the selection only through verified pre-cutoff publication. Cutoffs that
represent the same instant share a manifest, even with different UTC offsets.

While the cutoff is still ahead of the wall clock at the run, its selection is provisional: a
run whose selection differs (a live capture ahead of a future cutoff, a late withdrawal, a newly
published purse) replaces the manifest and the cutoff's coverage and access reports, and exits
0. So the draft refresh runs now and again as often as needed before the cutoff; the last run
before it is the decision record. Once the cutoff has passed, evidence that would change the
selection (a verified backdated publication) is refused. The run exits 1 and the revised evidence
can be inspected at a later cutoff. When the selection is still the same, a rerun leaves any
existing reports intact and can fill in a missing one. Snapshot records remain append-only.

### Coverage (`coverage/<cutoff UTC>.csv`)

One row per manifest source for the cutoff, updated on provisional runs, with
`decision_at, source, event, tour, kind, disposition, key, url, versions` (the source's records
in the store) and, for the selected record, `retrieved_at, published_at, availability,
http_status`. The disposition is the first that applies:

1. `missing`: no recorded response at all.
2. `retrospective`: captured only after the cutoff, without a verified earlier publication.
3. `not_found` (404) or `unavailable` (any other failure): the source's selected record failed.
4. `conflict`: the key is `unresolved` because sources disagree.
5. `observed` (also through a verified earlier publication) or `absent`.

The source's own record is chosen by the store's precedence applied to that source alone. For
availability, `versions` counts all its notices and failed captures. The row shows the most
recent knowable notice, or the most recent knowable failed capture if it has no usable notice.
The frozen manifest holds all selected notice keys.

### Access (`access/<cutoff UTC>.csv`)

One row per event and player named by the evidence selected at the cutoff (`decision_at, event,
player, status, basis`); a membership route names every member of that tour's selected ranking.
The first status that applies:

1. `started`: a start on the event's leaderboard.
2. `excluded`: a hard exclusion in that event's own routes; `basis` is `<source>: <rule>` and it
   applies to that event only.
3. `listed`: on the published field.
4. `alternate`.
5. `possible`: a documented route; `basis` names the source and the rule.

Missing tour membership, absence from a field list and a conditional route never make a player
`excluded`, and absence from a field never proves that no attempt was made. `basis` names the
manifest source, or the URL when the selected record came from another manifest.

### Purse evidence

A purse is whole dollars from the published amount. An unpublished purse (null, `"$0"`, `"TBD"`)
is `absent` and a failed retrieval `unavailable`; neither ever becomes 0, so the frozen selection
holds no zero purse. Two publications that disagree (a schedule and a press release) leave the key
`unresolved` with no value until one is corrected.

## International rounds (`fantasygolf.sources.international`)

Major-only entrants have no PGA Tour history to project from, so their evidence is DP World Tour
and other circuits' rounds. Those rounds are only useful if each is counted once, attributed to
the right player and limited to what was knowable at the decision. The module turns recorded
results (docs/data-source.md, International results) into round observations in the shared round
schema below. It imports no local analytics code beyond the snapshot store.

### Public interface

| function | does |
|---|---|
| `collect_international(source_manifest: Path, snapshot_root: Path, output_root: Path, *, decision_at: str \| None = None) -> CoverageReport` | Captures each acquired public source as one `observed` snapshot (key `international/<circuit>/<circuit event id>`, `source_url` the manifest `url`, `response` the recorded body, `value` the parsed rounds, `parser_version` `international-rounds-v1`), then writes the coverage report to `<output_root>/international_coverage.json` and returns it. A cutoff also writes `international_usable_rounds.json`. The same manifest again captures the same snapshots and writes nothing new to the store. |
| `normalize_rounds(records, identity_links, decision_at: str) -> DataFrame` | One row per (player, event, round) observation from the records available at `decision_at`, in the round schema. The result does not depend on the order of either input. |
| `usable_rounds(records, identity_links, decision_at: str) -> tuple[DataFrame, dict]` | Returns the model-ready subset and coverage indexed by publishing circuit. Rows have `state="observed"`, nullable `cohort` and `course`, and keep the normalized provenance, including `circuits`. The transfer node `circuit` joins the sorted sanctioning circuits with `+`. |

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
| `round` | positive integer round number |
| `round_date` | the date the round was played, from a valid `YYYY-MM-DD` value, represented as a timestamp |
| `score` | strokes as a positive integer |
| `source_urls` | every source URL the observation came from |
| `snapshot_hashes` | every archived snapshot it came from |

Rows are ordered by event, round, player id, then circuit-local ids. The coverage report's
`incomplete_records` lists missing fields and malformed dates, rounds and scores. A missing
player ID or a missing or invalid round number or score excludes the row from normalization.
A missing or invalid date leaves the round undated unless another publisher supplies it.

### Linkage evidence

A circuit-local player id becomes a canonical id only through a dated identity link, never
through a name. Links are evidence like any snapshot and are chosen with `select_as_of`, so
they follow the store's precedence:

- A link is available at `decision_at` when `retrieved_at <= decision_at`, or when
  `publication_verified` and `published_at <= decision_at`, compared as instants. The same
  availability rule applies to results, independently of the date played. Later retrievals can
  enter an earlier decision only through verified publication of the exact evidence.
- Per evidence URL the latest available link wins. Available links from different evidence that
  name different canonical ids leave the player unresolved.
- An unresolved row stays in the frame, flagged, with no canonical id, so it cannot enter a
  player's features. Two namesakes stay apart because their circuit-local ids differ.

### Deduplication

An observation is identified by (player, event, round): the canonical id when resolved, else
(circuit, circuit-local id); `event_id` as above; the round number.

- Co-sanctioned event ids are joined from the `co_sanctioned_with` declarations in the latest
  available publications, so either circuit's page is enough to join them. Conflict reporting
  and observation selection use those same event ids.
- Rounds of one observation merge into one row holding every source URL and snapshot hash, so a
  co-sanctioned round counts once with both references kept.
- Merging goes through identity links only. If a player is unresolved in one circuit's page of a
  co-sanctioned event, that page's round stays its own unresolved row.
- Sources that disagree on a merged round's score or date make it no observation: it is left out.
- Each page contributes its latest available evidence. When pages for the same circuit event
  agree, the observation keeps all their references. When the pages disagree, that circuit
  event's pages are withheld and any conflicting round is also excluded from the co-sanctioned
  event.

### Coverage report

`CoverageReport` (and the JSON file, the same fields) holds lists of plain mappings:

| field | entries |
|---|---|
| `acquired_sources` | `{source, circuit, url, event_id, rounds, snapshot_hash}` per acquired source |
| `unavailable_sources` | `{source, circuit, url, disposition}` per source not acquired; a paid source and a missing recording have different dispositions |
| `incomplete_records` | `{source, event_id, source_player_id, round, field, disposition}` per missing or invalid field of an acquired round |
| `weak_overlap` | `{circuit, shared_players, players}` per acquired circuit whose linked canonical players number fewer than the manifest's `min_shared_players` |
| `min_shared_players` | the threshold used |

Shared players are counted against every link in the links file, whatever its date (evidence
that disagrees still leaves a player unlinked): the report describes the evidence as it stands,
not a decision. A circuit with nothing acquired is an
acquisition gap in `unavailable_sources`, never a weak-overlap entry.

### Coverage at a decision cutoff

The cutoff report uses only publications and links available at `decision_at`. A usable
observation has a resolved ID, a score and an evidenced played date through the cutoff's UTC day.
An explicit unknown date stays unknown on the source row. Another publisher's evidence can
supply the date for the same linked observation. The transfer fit applies its own strictly earlier
`fit_before` date.

| `by_circuit` field | counted per publishing circuit |
|---|---|
| `acquired_rows` | rows in the latest available recording of each source, including incomplete rows |
| `unknown_dates` | acquired rows with a missing or invalid played date |
| `unresolved_links` | acquired rows without a resolvable canonical player at the cutoff |
| `conflicting_results` | observation groups with incompatible scores or dates, counted once in each participating publication circuit |
| `usable_observations` | unique model rows supported by that circuit's publications |
| `shared_players` | distinct usable players from that circuit who have usable rounds in more than one transfer circuit group |

The exclusion counts can overlap. A co-sanctioned round can appear in the coverage of both
publishers while remaining one model row. Co-sanctioning alone creates no cross-circuit overlap.
The cutoff report carries the manifest's weak-overlap threshold and the circuits below it. The
model's fitted overlap status also accounts for connectivity to the anchor and any reference
rounds included in the fit.

## Complete cohorts (`fantasygolf.sources.cohorts`)

A model trained only on players who reached the PGA TOUR learns from survivors. To measure what
amateur, college and feeder evidence adds, each cohort holds everyone who entered (non-earners,
players never matched to a PGA TOUR ID, players with missing rounds), chosen from records dated
before any professional outcome. docs/data-source.md describes the manifest, payloads and
dispositions.

### Public interface

`collect_cohorts(source_manifest, snapshot_root, output_root, *, client=None, retrieved_at=None)
-> CoverageReport`. `client` is any object with `get_json(url, params=None) -> dict` and
`post_json(url, body) -> dict` that raises `FetchError`. The default is two `PoliteClient`s with
no raw cache: one for the `GET` sources and, only when the manifest has `pgatour_past_results`
sources, one for the pgatour.com API carrying `PGATOUR_API_KEY`. `retrieved_at` is the run's ISO
8601 time with an offset (default: now, UTC). `CoverageReport` holds `as_of`, `retrieved_at`,
`sources` (one entry per manifest source, in manifest order) and `cohorts`.

`cohort_rounds(members, rounds, *, decision_at, records, source_manifest=None) -> DataFrame`
rebuilds the evidence for `fit_transfer`. Pass the decoded `members.json` and `rounds.json`
arrays and `records=load_records(snapshot_root)`. Pass the original manifest path for legacy
or empty outputs, where the arrays lack a reference to the saved source list.

### Steps

1. **Acquire.** Every manifest source of a supported kind is fetched or read from a recording
   and captured under `cohorts/by-id/<encoded source id>/<kind>/<url>`
   (using `<tournament_id>/<year>` instead of `<url>` for past results) with
   `parser_version` `cohorts/3`. The response is cut down to the fields its kind's parser reads
   before it is parsed or stored; `value` keeps the disposition and `raw_sha256`, the hash of the
   payload as served. GraphQL errors make a retrieval unavailable. A kind with no adapter is
   reported `unsupported` and never fetched.
2. **Evidence.** Per source, `select_as_of` over its `observed` snapshots that parse picks the
   latest known at the run's retrieval time; a failed or malformed retrieval never displaces
   it. For an `entries` source only snapshots whose roster `known_on <= as_of` take part: the
   roster known at the cutoff decides, so one re-dated past it (an update in place) never erases
   the membership an earlier snapshot showed, and never adds to it either (the latest roster
   known by `as_of` is read, not a union). The view re-parses the chosen snapshot's response.
   Legacy keys without a source ID supply evidence only when a single source can claim them.
   For round snapshots without saved ownership, an observed capture under a stable source ID can
   identify the same event even after the cutoff. If no stable capture matches the event ID, the
   URL fallback considers only sources with no observed event at that URL. Scores, roster dates
   and links still come from snapshots available at the cutoff.
3. **View** as of the manifest's `as_of`, inclusive, dates compared as dates:
   - Members: every player the evidence of an `entries` source lists; one row per cohort and
     source player ID, the earliest `known_on` across the cohort's sources kept. Earnings, links
     and rounds never add or remove a member.
   - Links: `identity` links with `known_on <= as_of`. Exactly one distinct confirmed PGA TOUR ID
     makes a member `linked`; several confirmed IDs, or only candidates, `ambiguous`; none,
     `unlinked`. A member listed by a `pgatour:` ID, with no link at all, is `linked` to that ID
     (the source is pgatour.com itself). `pgatour_id` is null unless `linked`.
   - Rounds: every round a `rounds` or `pgatour_past_results` source lists dated on or before
     `as_of`, members or not. Repeated listings of the same source player, event and round
     collapse to one row, with disagreements between observed scores flagged. Past results date
     every round on the source's `known_on`, the event's closing date, so an event enters the
     view only once it is over.
4. **Write** `members.json`, `rounds.json` and `coverage.json` under `output_root`, each replaced
   atomically.

### Normalized round (`rounds.json`)

| field | meaning |
|---|---|
| `source_player_id` | the player's ID in the source, e.g. `ncaa:1001`; `pgatour:<id>` for past results |
| `circuit` | the source's manifest `circuit` |
| `event_id`, `course` | from the payload's `event`; for past results the response `id` (the edition, e.g. `R1995014`) and null |
| `round`, `date` | the round number and its ISO date; for past results the 1-based position in the player's `rounds` and the source's `known_on` |
| `score` | the integer score, or null when missing or conflicting |
| `state` | `observed` for a usable score, `unavailable` for a listing without a score, or `conflict` for disagreeing scores |
| `source_hash`, `snapshot_hashes` | the representative snapshot and all snapshots for the round |

A round no source lists has no row: missing evidence is never a zero or an invented round.
These rows are keyed by the player's source ID. `members.json` holds the canonical link.

### Dated transfer view

Both output arrays carry `view_hash`, a reference to the manifest cutoff and ordered list of
roster, results and identity sources saved on one acquisition snapshot. This reference scopes
the replay. It does not establish availability of any observation. The replay selects versions
with `select_as_of` at the offset-aware `decision_at`. Evidence is available from retrieval or
an independently verified publication time. Roster, link and round dates must also be on or
before the earlier of the manifest `as_of` and the UTC day of `decision_at`. Past-results
snapshots carry their edition closing dates, with the manifest date used for older snapshots.
Use the retrieval instant for a retrospective analysis or the historical decision instant for
a historical fold. `fit_before` independently excludes rounds dated on or after the training
cutoff.

The frame carries `cohort`, roster `source_player_id`, canonical `player_id`, `resolved`,
`circuit`, `event_id`, `round`, `course`, `round_date` (datetime), `score`, `state` and
`snapshot_hashes`. `snapshot_hashes` contains available evidence for the roster, round listing
and confirmed link, when a separate link established the ID. A member can join results by its
source ID or a confirmed canonical ID. Each cohort has one row per resolved player, event and
round. Conflicting scores for that player, event and round across listings or cohorts produce
`conflict` rows with null scores and all contributing evidence hashes. Unresolved members can
retain observed scores for coverage with a null canonical ID. Unavailable rounds also retain a
null score. Every roster entry remains in `members.json` and coverage.

### Minimal identity fields

`members.json` rows carry `cohort`, `source_player_id`, `name`, `circuit`, `known_on`,
`link_state`, `pgatour_id`, `observed_rounds`, `missing_rounds` and evidence hashes. `rounds.json` carries IDs, not
names; `coverage.json` carries aggregates only, no player ID or name. Nothing else a payload holds
reaches an output. The extreme-rookie selection changes only counts in `coverage.json`. The
snapshots hold each response minimized to the fields its parser reads (IDs, names on rosters,
dates, scores, links) plus the `raw_sha256` of the full payload. The stored score is an integer
or null. Remote error messages and malformed bodies stay out of newly captured snapshots. The
default client caches no full body. Both roots belong under ignored paths
(`data/raw/`, `reports/`): `members.json` is an identity review file and stays local.

### Coverage and gains

Per cohort, over its members as of `as_of`: `members`, `linked`, `ambiguous`, `unlinked`,
`members_with_rounds` (at least one observed round in that member's results), `observed_rounds`,
`missing_rounds` (including `conflicting_rounds`),
`extreme_rookies` (linked members whose `pgatour_id` is in the private selection) and
`entry_sources_without_evidence` (the cohort's entries sources with no observed snapshot at all,
so its membership is known to be incomplete). A source whose observed rosters are all dated after
`as_of` is not listed: it has evidence, its roster simply was not known yet (like a late entrant
list). A cohort whose entries source fails keeps the members an earlier snapshot holds.
Sources with a published `expected_players` count report their distinct roster count and
whether the counts match. Unsupported sources appear in the source dispositions.

Gains compare against the previous outputs in `output_root`, read before they are replaced:
`new_players` counts members whose cohort and source player ID `members.json` did not have,
`new_links` counts members newly linked or linked to a different confirmed ID, and
`new_rounds` counts observed member rounds absent from the previous `rounds.json`. The comparison
uses the same confirmed player IDs for both runs, with source IDs for unresolved players. Each
cohort counts a resolved player, event and round once.

## Circuit transfer (`fantasygolf.circuit_transfer`)

A 70 on the Korn Ferry Tour and a 70 on the PGA TOUR are different evidence. The module puts
rounds from every circuit on one scale with a per-circuit stroke adjustment, states how certain
each adjustment is, and refuses to invent one where no player links a circuit to the rest. It
also measures what a new source adds per player and cohort, so a gain in forecasts can be told
apart from a gain in input volume. It changes no incumbent prior and selects no model.

### Public interface

| function | does |
|---|---|
| `fit_transfer(rounds, *, fit_before: str, held_out_cohorts=()) -> TransferModel` | Fits one partially pooled adjustment per circuit from the training rows below. `TransferModel.circuits` lists every circuit seen in the fit with `offset`, `adjustment_sd`, `overlap_status` and `shared_players`; `anchor`, `covariance` (of the offsets) and `round_sd` (the residual sd of a round) complete it. |
| `transform(rounds, model) -> DataFrame` | The input rows, in input order, every one of them, with `adjusted_score`, `adjustment_sd` and `overlap_status` added. |
| `audit_added_inputs(base_rounds, new_rounds, *, fit_before, held_out_cohorts=()) -> InputAudit` | Fits and transforms the base-input variant (`base_rounds`) and the added-input variant (`base_rounds` plus `new_rounds`) each on its own, with the same `fit_before` and `held_out_cohorts`, and compares them in `.players` and `.cohorts`. |

Input rows have `player_id`, `resolved`, `circuit`, `event_id`, `round`, `round_date`, `score`,
`state` and `cohort`. `cohort_rounds` supplies this schema directly. A frame with the shared schema's `circuits` list and
no `circuit` column is accepted: a co-sanctioned event becomes its own circuit, its circuits
sorted and joined with `+` (`DPWT+SUN`), never one round counted on both. A missing `state` is
`observed` and a missing `cohort` is null.

### Frozen training rules

- Only rows that are `resolved` with a `player_id`, `state` `observed` with a score, dated
  strictly before `fit_before` (`YYYY-MM-DD`; a round with no date is not before anything), and
  whose `cohort` is not in `held_out_cohorts` take part. An unresolved row or a candidate link
  never fits an offset; an `unavailable` row is never a zero.
- Holding out a cohort removes all of its rows from the fit, so an entire graduating cohort can be
  scored by a model that never saw those rounds. Copies of the same canonical player, event and
  round with the same score fit once. Conflicting eligible scores exclude the entire round. If an
  eligible copy belongs to a held-out cohort, all copies are excluded. Rows with partial round
  keys are filtered individually. `transform` still returns every row for cohort comparison.
- The model is additive: `score = player effect + circuit offset + noise`. Player effects are
  absorbed by demeaning within player, so only shared players (seen on more than one circuit in
  the training rows) identify offsets; single-circuit players identify nothing and do not take
  part. Raw circuit means, which mix skill with difficulty, are never compared.
- Offsets are ridge estimates with prior sd `PRIOR_SD` (3 strokes) around the anchor: the ridge
  weight is the residual variance over `PRIOR_SD`², the residual variance coming from the
  unpooled least-squares fit (`DEFAULT_ROUND_SD`, 3 strokes, when it leaves no degrees of
  freedom).

### Overlap rules

- The graph links each shared player to the circuits they played. The anchor is the circuit with
  the most shared players (ties by name); its offset is 0 and its `adjustment_sd` 0.
- `overlap_status` is `connected` for a circuit in the anchor's component with at least
  `MIN_SHARED_PLAYERS` (10, the international manifest's `min_shared_players`) shared players;
  `weak` for one in the component with fewer; `disconnected` for one with no shared-player path
  to the anchor, or never seen in the fit.
- `adjustment_sd` is the square root of the offset's posterior variance,
  `round_sd² · (XᵀX + ridge·I)⁻¹`: it grows as overlap shrinks and never exceeds `PRIOR_SD`.
- A disconnected circuit gets the pooled fallback: offset 0 (the anchor's scale) and
  `adjustment_sd` `PRIOR_SD`, not an offset estimated from its own scores.
- `adjusted_score` is `score − offset`: a circuit that plays `d` strokes harder than the anchor
  has its scores lowered by `d`, so a player's expected adjusted score is equal on every circuit.
  It is null for an `unavailable` row.

### Added-input audit

`.players` has one row per (`cohort`, `player_id`) among the resolved rows of either variant:
`base_observed`, `added_observed`, `gained_observed` (observed rounds and their difference),
`base_score`, `added_score` (mean `adjusted_score` over the player's observed rounds, null with
none), `score_change` and `base_sd`, `added_sd`. The sd of a mean of `n` rounds is
`sqrt(round_sd² / n + wᵀ Σ w)`, `w` the player's share of rounds per circuit and `Σ` the offsets'
covariance (a disconnected circuit adds `(w · PRIOR_SD)²`); it is null with no observed round, so
a listed-but-missing round is never a zero or a precise score. `.cohorts` has one row per cohort:
`players`, `base_observed`, `added_observed`, `gained_observed`, `players_gaining`,
`mean_abs_score_change`, `mean_base_sd` and `mean_added_sd`. The audit is a local report for the
paired evaluation; examples use synthetic ids.

For international acquisition, compare the original and expanded cutoff reports first. Read a
report's `rounds` with `pd.read_json(StringIO(json.dumps(report["rounds"])), orient="table")`.
Combine the retained baseline with available dated, resolved reference rounds at the same cutoff,
deduplicating any co-sanctioned observations shared with the reference by verified event and player
IDs. Call `audit_added_inputs(base_rounds, new_rounds, fit_before=fit_day)` with only genuinely new
round keys as `new_rounds`. Report removed and revised keys from the coverage comparison, separately
from the additions audit. Save `.players`, `.cohorts` and the before-and-after `fit_transfer(...).circuits`
tables locally so weak and disconnected groups remain visible. The audit compares scores and
observation counts. International earnings never contribute league points.

## Round skill (`fantasygolf.round_skill`)

A player's skill drifts, a course can play two strokes harder than another, and a player seen
once says little. The module fits one skill path per player through time on the circuit
transfer's common scale, adjusts for the course, pools sparse histories toward a population prior
fitted from the same rows, and carries the transfer's uncertainty into every skill. It exposes the
posterior and seeded forward draws for the joint simulator. It uses numpy and pandas only and
makes no accuracy claim: held-out accuracy is measured separately.

### Public interface

| function | does |
|---|---|
| `fit_round_skill(rounds, transfer, *, fit_before: str, config: dict) -> SkillFit` | Fits the model below on the training rows. `config={}` takes the defaults; an unknown key raises `ValueError`, as does a `transfer` whose `fit_before` is later than `fit_before` (it would carry later rounds into the fit). |
| `draw_skill_paths(fit, calendar, *, seed: int, draws: int) -> DataFrame` | For a calendar with `player_id` and `date` (other columns kept), returns every calendar row once per draw with `draw_id` (0 to `draws − 1`) and `skill`. Same seed, same frame. Raises `ValueError` on an `empty` fit, which has no population prior. |

`SkillFit` holds `fit_before`, `skills` (`player_id`, `date`, `mean`, `sd`: one row per player
per date with an observed training round, `mean` the posterior skill on that date given every
training row, in strokes on the common scale on an average course, lower is better),
`course_effects` (indexed by `course`: `effect`, strokes the course plays harder than the
average course of its group, its `sd`, and `rounds`), `hyperparameters` (`population_mean`,
`population_sd`, `drift_sd`, `round_sd`) and `diagnostics` (below).

Input rows use the Circuit transfer schema (`player_id`, `resolved`, `circuit` or `circuits`,
`event_id`, `round`, `round_date`, `score`, `state`, `cohort`) plus `course`.

### Model

- The adjusted score `y = score − offset(circuit)` of a round of player `j` on date `t` is
  `y = s_j(t) + β_course + δ_j,circuit + ε`, `ε ~ N(0, round_sd²)`.
- Skill is a random walk from a population prior: `s_j ~ N(population_mean, population_sd²)` on
  the player's first training date, then `s_j(t') − s_j(t) ~ N(0, drift_sd² · (t' − t))`, `t` in
  years. Every player shares the three hyperparameters, so a sparse history is pulled toward the
  population and keeps its width; a long one is believed.
- `δ_j,c` is the circuit transfer's error, drawn once per player and circuit and persistent
  across that player's rounds there: prior covariance from `transfer.covariance` between linked
  circuits, `adjustment_sd²` otherwise (a disconnected or unknown circuit gets the pooled fallback,
  `PRIOR_SD` 3), none on the anchor. It is per player, never per round, so more rounds on a
  disconnected circuit cannot shrink it away, and no player's level is learned from the rest of a
  disconnected circuit. A KFT round with `adjustment_sd` 0.6 widens the skill; an ASIA history
  stays wide however long.
- Course effects are fixed effects within course groups. A group is a connected component of the
  graph that links each course to every circuit that played it in the training rows; a circuit
  here is the transfer's node, so a co-sanctioned event's `A+B` is its own and does not merge
  `A`'s courses with `B`'s. Within a group, the effects are compared through players who play
  several of its courses; the strength of each round's field enters through the jointly fitted
  skills of the players in it. A round without a `course` gets effect 0 and joins no group.
  Per-round conditions are not modelled.
- Centering: the course effects average to zero over each group's training rounds
  (round-weighted), one constraint per group. A circuit's level on the common scale is then its
  transfer offset, give or take its circuit error `δ`, and never something its courses absorb.
  With one global constraint, the population prior would set the level of a circuit that plays
  only its own courses (cohort and feeder rows) by comparing its players' raw scores with
  everyone else's: the circuit's gap would move into its courses, and from there into the
  anchor's skills and course effects. Per group, such a circuit leaves the anchor as it is
  without it, and its shared players' rounds there inform their `δ`, not its courses' level. A
  constant added to every score still moves every skill and no course effect; a course alone in
  its group has effect 0, its level being its circuits'. A circuit that plays even one event on
  another group's course joins that group, and its own courses' level then rests on the players
  who play both, with the population prior's pull; the course sds carry that.

### Fit and cutoff

- Training rows are those of the Circuit transfer's frozen rules: `resolved` with a `player_id`,
  `state` `observed` with a score, `round_date` strictly before `fit_before`. An `unavailable` row
  is a missing observation, never a zero. Players, courses, the course groups, the centering
  weights, start values and every hyperparameter come from these rows only, so a row on or after
  the cutoff changes nothing.
- Estimation is expectation conditional maximization. The E-step is a Kalman filter and
  Rauch-Tung-Striebel smoother per player (state: skill plus the player's circuit errors),
  vectorized across players. The M-step sets the course effects (mean residual per course, then
  centered within its group), `population_mean` and `population_sd` (moments of the smoothed first-date skills), `round_sd`
  (residual moments) and `drift_sd` (smoothed squared steps per year). Start: `population_mean` the
  mean adjusted score, effects 0, sds from `config`. It stops when no parameter moves by `tol`.
- A final smoother pass adds each course effect's variance to its rounds' noise (treated as
  independent per round, so a player returning to one poorly linked course is slightly
  understated) and yields `skills`. Course `sd` is the posterior sd of the effects under the fit's
  own constraints, one per group, with each player's skill and circuit error as one random effect
  (`population_sd²` plus the player's mean `adjustment_sd²`), ignoring drift. It measures a
  course against the others of its group; a group's level is no course parameter, and its
  uncertainty is the circuit error's.

### Diagnostics

`diagnostics` has `model_version`, `status`, `observed_rounds` (training rounds used), `players`
(players with at least one), `courses`, `iterations` and `log_likelihood` (of the training rows
at the last E-step). `status` is `ok` when the rows are enough to choose the hyperparameters
(`min_rounds` rounds and `min_players` players seen on two or more dates) and the fit converged
within `max_iter`; `not_converged` when they are enough but it did not (the last iterate is
returned); `sparse` when they are not (the three sds stay at their `config` values, the mean and
course effects are still fitted); `empty` with no training row (empty tables, zero counts,
`population_mean` null). No status raises or yields NaN skills.

### Skill paths

`draw_skill_paths` gives each calendar player one path per draw, independent across players:
the first calendar date draws from the player's last fitted state (`mean`, `sd` at the last
training date) widened by the drift since, each later date adds an independent drift step, so the
skill, circuit error included, persists along the path and its sd never shrinks with the horizon.
A player with no training round starts from `N(population_mean, population_sd²)` on its first
calendar date. A calendar date before the player's last fitted date adds no drift.

### Defaults (`round-skill-1`)

Reversible rulings, recorded with the model version `round-skill-1`:

| key | default | role |
|---|---|---|
| `round_sd` | 3.0 strokes | sparse-fit value and start (as `DEFAULT_ROUND_SD`) |
| `drift_sd` | 1.0 stroke per √year | sparse-fit value and start |
| `population_sd` | 3.0 strokes | sparse-fit value and start (as `PRIOR_SD`), wide on purpose |
| `min_rounds` | 200 | rounds needed to estimate the sds |
| `min_players` | 10 | players seen on two or more dates needed to estimate them |
| `max_iter` | 1000 | iterations before `not_converged` |
| `tol` | 1e-6 strokes | largest parameter change counted as converged |

## Event scoring (`fantasygolf.event_scoring`)

One pure kernel settles every event the same way. It is meant to be the single place where
projections, backtests and trade checks score money; wiring them to it is follow-up work. It takes
data frames and returns data frames: no I/O, no network, no local analytics imports. The rule
values in the test fixture (`tests/fixtures/scoring/payouts.json`) are synthetic: the actual KFGL
missed-cut treatment and the regular and playoff weights are not yet sourced. Only the major
(0.75) and Signature (0.60) weights follow the league example (100 eligible dollars make 75 major
or 60 Signature points).

### Rules

`EventRules(version, event_class, weights, format, tours, missed_cut)` holds the versioned league
rules and the event's facts. `version` is copied onto every settled row as `rule_version`, so two
treatments of an open question (missed-cut payments, say) are two rule versions side by side,
never one silently chosen. `weights` maps event class (`regular`, `signature`, `major`,
`playoff`, ...) to KFGL points per eligible dollar; there are no built-in weights.

### Settlement: `settle_event(finishes, paid_schedule, rules)`

The paid schedule is the documented one (`kind` `position` | `missed_cut` | `bonus`, `amount_usd`,
`evidence`), not a percentage table applied to the advertised purse. The result has one or more
rows per player:

| column | meaning |
|---|---|
| `player_id` | the player |
| `kind` | `position`, `missed_cut` or `bonus`; None on an unsupported event |
| `position` | the (tied) finishing position, NaN for missed cuts and bonuses |
| `official_usd` | money paid, whatever its eligibility |
| `eligible_usd` | the KFGL-eligible part |
| `points` | `eligible_usd * weights[event_class]` |
| `available` | False when the row cannot be scored as is |
| `reason` | why a row is unavailable; empty otherwise |
| `rule_version` | `rules.version` |
| `evidence` | the schedule documents behind a paid amount |

- Ties: n players (or teams) tied at position p occupy p .. p+n-1; they pool the documented
  amounts of those positions and split them evenly. Positions past the end of the schedule pool
  as 0.
- Teams: the documented amounts are per partner. A tie is counted in teams, and each partner
  receives the per-partner share once; the amount is never divided between partners again.
- Bonuses (payments outside the purse, by `player_id`) keep their paid amount in `official_usd`
  and earn no eligible dollars.
- Missed cuts follow `rules.missed_cut`: `eligible` counts the payment, `ineligible` makes it 0
  eligible. With no documented rule (None) a paid missed-cut row stays unresolved
  (`available=False`, NaN `eligible_usd` and `points`, a `reason` naming the rule version); an
  unpaid missed cut settles at 0.
- Unavailable events, one rule for common comparison filtering (drop `available=False`):
  an unsupported format (anything but `individual` and `team`, e.g. match play) returns a row per
  finisher with NaN money and points; an event class without a weight keeps the money and has NaN
  points; an event whose tours exclude `pga` (DP World Tour only) keeps the money with 0
  eligible dollars and 0 points. Each carries a `reason` naming the format, class or tours. None
  of them raises, and none returns silent zeros as if scored.

### Reconciliation: `audit_payouts(results, documented_total)`

Returns `Audit(ok, paid_usd, documented_usd, difference_usd, unexplained, unsettled)`. `paid_usd`
sums `official_usd`; `difference_usd` is paid minus documented. `ok` needs the paid total to equal
the documented paid total to the cent, every non-zero paid row to carry evidence (`unexplained`
lists the player_ids that do not) and every row to have known money (`unsettled`). There is no
percentage tolerance and no comparison with the advertised purse: payments outside the canonical
purse (extra finishers paid, bonus pools) are fine when the documented total includes them.

### Purses as of a decision: `purse_as_of(schedule, history, decision_at)`

Publications with `published_at` after `decision_at` (both ISO 8601 with an offset; equal counts)
and publications without a purse are dropped first, so no later or realized purse reaches any
value. Each event then keeps its latest remaining publication. One row per target event:
`event_id`, `purse_usd`, `source` and `basis` (the event_ids the value came from), taking the
first that applies:

1. `published`: the target event's own latest publication.
2. `prior_event`: the same `event_key` in the same `event_class`, latest earlier season.
3. `prior_class_mean`: the mean purse of the class's events in the latest earlier season that
   has any. Only that season: purses move season to season (Signature events were created and
   re-priced), so older seasons would bias the mean toward a superseded level.
4. `unavailable`: NaN, never 0.

An event that changed class (a regular event promoted to Signature) does not reuse its own prior
purse; it takes the class mean.

## Roster transitions (`fantasygolf.roster`)

A pure state machine for one season's roster: the regular contest, then the separate playoff
contest. No I/O, no network, no analytics imports; player and event ids are opaque strings. Every
call returns a new `RosterState` and never mutates its inputs, so a rejected action leaves the
caller's state exactly as it was.

### Rules

`RosterRules(version, groups, duplicates)` is the versioned rule input. `groups` maps entry-form
group 1..20 to its eligible player_ids; slot N holds the group-N golfer. The allowances the
supplied rules settle are the defaults: two regular same-group swaps; three playoff same-group
swaps plus one playoff wildcard (any player, on or off the entry form) whose outgoing slot is not
19. Unused regular swaps do not carry into the playoffs.

### State

`RosterState` has:

| field | meaning |
|---|---|
| `phase` | `regular` or `playoff` |
| `roster` | slot -> player_id, the latest holder, including a change that takes effect later |
| `remaining` | `{"swap": n, "wildcard": n}` left in the phase |
| `earned` | locked points, `Earned(slot, player_id, event_id, points)` |
| `actions` | applied actions, `Applied(action, decision_at)` |
| `regular` | None in the regular phase; the final regular state in the playoffs |

It also keeps each slot's tenure (who held it from when), so points go to whoever held a slot
when an event started. `roster_at(at)` gives the effective holders at an offset-aware datetime.

### Actions: `apply_action(state, action, *, rules, decision_at)`

`Action(kind, effective_at, slot, incoming, event_id, points)`, where `effective_at` is an ISO
8601 timestamp with an offset and is required (None or a naive time is rejected), and
`decision_at`, recorded with the action, is when it was decided.

- `swap`: `incoming` must be eligible in `slot`'s group; it uses one swap.
- `wildcard`: playoffs only, any incoming player, never out of slot 19; it uses the wildcard. The
  restriction is on the outgoing slot: a Group 19 player may come in to another slot.
- `score`: a completed event `event_id` starting at `effective_at`, `points` by player_id. Each
  slot locks the points of the player holding it at `effective_at`; other players' points are
  ignored, and an event is scored once per phase.

Points are never transferred: a swap or wildcard changes who holds the slot from `effective_at`
on, so the outgoing player keeps what he earned and the replacement earns only later events. A
change must take effect strictly after every already-scored event (in the playoffs, the regular
season's too) and strictly after the slot's previous change, so it can never rewrite a locked
interval. A scored event that starts before a pending change still credits the incumbent; one
starting exactly when a change takes effect credits the replacement. An invalid action raises
`RosterError`.

### Playoffs: `begin_playoffs(state, rules, *, starts_at=None)`

Only from the regular phase. The playoff state starts with fresh playoff allowances, no earned
points and no actions. The regular state is kept as `.regular`, so its result stays as scored.
With `starts_at` (an ISO 8601 timestamp with an offset), it carries the effective roster at the
boundary and preserves the dates of changes due at or after the boundary. Calls without a date
start from the latest holders, including pending changes.

### Unresolved rules

A rule the supplied league rules do not settle is an explicit, versioned input, never a guessed
default. `duplicates` says whether an action may bring in a player already rostered in another
slot during any overlapping tenure: `allowed`, `rejected`, or None when undocumented. With None,
such an action raises `UnresolvedRule` (a `RosterError`) only when the undocumented rule is the
sole blocker:
every other check runs first. Answering it means publishing a new rule version, not changing the
code.

## Portable baseline inputs (`fantasygolf.research_inputs`, `fantasygolf.entry_form`)

The baseline must reproduce from a clean checkout, without the reference checkout's untracked
modules and without writing into its data. `load_inputs` reads an input root laid out like
`data/` (docs/data-source.md, Portable baseline inputs), normalizes it into feature and label
tables, and records what it read and what it could not find before any forecasting starts. The
modules import nothing local beyond each other: the standard library, pandas, numpy and duckdb.

### Public interface

| function | does |
|---|---|
| `load_inputs(input_root: Path, *, output_root: Path \| None = None, decision_date: str \| None = None) -> InputBundle` | Reads the input root without writing to it and returns the bundle. `decision_date` is an ISO calendar date used for form identities. With `output_root` it also writes `inventory.csv`, `coverage.csv`, `groups.csv`, `features/<name>.csv` and `labels/<name>.csv` there. An output root equal to or inside the input root (both resolved) raises `ValueError` before anything is read. |
| `read_groups(path: Path) -> DataFrame` | The entry form's candidates: `group` (int) and `entry_name` (the cell text, stripped), one row per candidate, ordered by group. Raises `ValueError` unless the groups are exactly 1..20, no candidate repeats within a group and every group's dropdown is a single-column absolute range on the first sheet. |
| `name_key(name: str) -> str` | The spelling-insensitive key names are compared by: case, accents, spaces and punctuation ignored (`Ólafur Brekke` and `Olafur Brekke` match). |

`InputBundle` is a frozen dataclass: `features` and `labels` (name -> DataFrame), `groups`,
`coverage` and `inventory`. Every table has its columns even when it has no rows.

### Entry form

`read_groups` reads the workbook with zip and XML (no spreadsheet library): `xl/sharedStrings.xml`
and `xl/worksheets/sheet1.xml`. A roster slot is a cell `E<row>` with a `list` data validation;
its `formula1` names the candidate pool (`$H$30:$H$32`) and `D<row>` holds the group number, a
number or text ending in `*` (`7*`). Other validations (other cells, other types) are ignored and
blank pool cells are skipped. A named range, an inline list, a two-column range or a range on
another sheet raises `ValueError`.

### Features

Inputs known before an outcome. No feature table carries `money`.

| table | columns | rows |
|---|---|---|
| `schedules` | `year` (the season the file was fetched for), `event_id` (tournament id, `R2016010`), `name`, `start_date`, `end_date`, `status`, `purse`, `purse_source`, `fedex_points`, `source` (the file) | one per schedule entry; an event id in two files keeps the first |
| `skill` | `player_id`, `year`, `ott`, `approach`, `around_green`, `putting`, `total`, `rounds` | one per player and season with a strokes-gained average |
| `players` | `player_id`, `full_name`, `country`, `birth_date`, `turned_pro` | the player directory |
| `identity` | `evidence` (`xref`, `override`, `field_correction`), `name`, `player_id`, `source`, `source_player_id`, `event_id`, `effective_from`, `effective_to`, `evidence_url` | one per identity link the inputs hold |
| `status` | `player_id`, `name`, `known_on`, `effective_on`, `event`, `evidence`, `url` | one per tour departure |
| `graduates` | `season`, `known_on`, `player_id`, `name`, `class_rank`, `url` | one per Korn Ferry graduate |
| `developmental` | `event_id`, `event_name`, `known_on`, `route` (`kft`, `kft_qschool`), `player_id`, `name`, `pos`, `finish`, `rounds`, `relative_strokes`, `field` | one per scored finisher of a verified Korn Ferry board |

- `schedules`: dates come from `displayDate` (`Mar 5 - 8`, `Feb 27 - Mar 2`, `Dec 30 - Jan 2`) in
  the entry's own calendar `year`, so a wraparound season's fall events keep their real dates; an
  unreadable date is missing. `purse` is the reviewed edition's purse when
  `historical_payout_editions.csv` has one, else the published purse; an absent, unreadable or
  `$0` purse is missing, never 0, and `purse_source` (`reviewed edition`, `schedule`) is then
  missing too. `fedex_points` is the published points text (`500 pts`). No KFGL eligibility,
  event weight or playoff cut is applied: that is the model's choice, not the input's.
- `skill`: the `AVG` of stats 02567 (`ott`), 02568 (`approach`), 02569 (`around_green`), 02564
  (`putting`) and 02675 (`total`), and `rounds` from 02675 `MEASURED ROUNDS`. A component that is
  unpublished or published without a value is missing, never 0.
- `players` leaves out the directory's career earnings and current amateur flag: they are
  snapshots of the scrape date, not facts about a past season.
- `developmental`: `known_on` is the event's closing date, when the result became public.
  `player_id` is `pgatour:` plus the board id zero-padded to five digits. `finish` is the numeric
  place (`T2` -> 2) and missing for anything else; `rounds` counts scored rounds (45 to 110
  strokes); `relative_strokes` sums, over the player's rounds, the field's mean score minus his;
  `field` counts the scored finishers. A board counts only if it has at least 20 players, a
  winner who is among the schedule's champions, and 20 scored finishers with distinct ids.

### Labels

Realized outcomes, kept apart from the features: no name is in both.

| table | columns | rows |
|---|---|---|
| `payouts` | `year` (season), `event_id`, `player_id`, `name`, `pos`, `money`, `source` (`archive`, `reviewed board`, `verified backfill`, `results`), `resolution` | one per player and event |
| `fields` | `event_id`, `player_id`, `pos` | the entrants of payout events whose every entrant is resolved |

- Reviewed boards take priority and reconcile to the cent against their editions' `official_total`.
  A verified backfill replaces an absent, failed or incomplete archive board as a whole.
  An archive board with a passing audit and resolved IDs covering the
  documented field stays selected, and a disagreement with the repair is reported as a conflict.
  An exact match on season, player IDs, positions and amounts lets an independent cent audit verify
  the retained archive board.
  Other `pga_archive.tournament_results` rows require `check_status` of `winner and payout match`.
  `main.results` supplies events outside the archive and selected boards. Any archive presence blocks that
  fallback, including a failed audit followed by a rejected repair.
- The repair must match a completed individually played edition, its season and dates, and the
  corroborated field. Rows must have unique canonical IDs, valid finishes and finite nonnegative
  USD amounts. The investigation path checks competition ranks, including skipped places after
  ties, and allows a singleton tie label. The historical path checks positions against the
  published Tour and OWGR records. A zero-paid winner needs corroboration. Every available
  independent documented total must reconcile to the cent, including totals in historical editions
  without their player file. With purse evidence alone, the positive advertised purse has a
  separate 97–103% check.
- `resolution` says how `player_id` was found: `source_id` (the source carried it),
  `field_correction`, `override` or `name_match` (see Identity resolution); missing when
  unresolved. A consumer that trusts only dated evidence drops `name_match` rows.
- `fields` leaves out `DNS` rows, which are not entrants, before checking an event is complete.

### Groups, coverage and inventory

- `groups`: `group`, `entry_name`, `player_id`, `resolution` for every entry-form candidate.
- `coverage`: one row per source. `kind` is `file` (`source` a path relative to the input root,
  `/`-separated), `table` (`<schema>.<table>`) or `identity` (`source` the name as published);
  `status` is `present`, `missing` or `unresolved`. `rows` is a table's row count (0 when it is
  empty), a file's parsed rows or entries (a developmental board's usable results), or an
  unresolved name's row count; missing for a missing source, never 0. `detail` says why where it
  helps: an unverified board, boards not applied, or `<table>: <reason>` for an unresolved name.
  A file family with no file at all (no schedules) gets one `missing` row named by its pattern.
- `payout_backfill` coverage rows identify the repair by path and report `accepted`, `rejected`,
  `superseded` or `conflict`, with the basis or reason, source URL, retrieval time and evidence paths
  where available. The inventory hashes the original bytes, including those of rejected envelopes.
- `archive_payout_verification` coverage rows use the edition ID as `source` and `verified` as
  `status`. They record the independent cent audit of an identical retained archive board and link
  to its repair and evidence in `detail`.
- `inventory`: `path` and `sha256` of every input file read, the database included. Unread files
  under the input root are not listed.

### Read-only rules

- The database is opened with `read_only=True` and only after the file is found, so it is never
  created; files are only opened for reading. Nothing is written under the input root, and only
  with an explicit `output_root` outside it is anything written at all.
- A missing database, table or file is reported in `coverage` and contributes no rows: never
  zeros, never an exception.
- Hand-maintained data that contradicts itself raises `ValueError`: a reviewed board that does not
  reconcile with its edition (player count, paid players, official total, winners), an edition
  listed twice, a field correction that does not match exactly one archive row, an override
  without a name, player id or `effective_from`, or a malformed entry form.

### Identity resolution

A row whose source carries a player id keeps it. Otherwise a name resolves only to the one player
it can mean, in this order:

1. A field correction resolves the one archive row it names (event, archive name, archive
   finish), and its `finish` replaces the archive's.
2. Overrides (`identity_overrides.csv`) whose window covers the row, `effective_from` to
   `effective_to` inclusive, a blank `effective_to` open-ended. A payout row is dated by its
   event's schedule start date, else by its whole season (1 January to 31 December of `year`
   must lie inside the window). An entry-form name is dated by `decision_date`, with both ends
   of the span set to that date. When `decision_date` is omitted, only an open-ended override
   reaches the form. Exactly one covering player id resolves the row. Covering overrides for
   different ids leave it unresolved.
3. A name that has overrides, none of which covers the row, stays unresolved: the override is
   evidence the name has meant different players over time.
4. A name matching exactly one player in `main.players` (by `name_key`) resolves to that player.
5. Anything else, a name matching no player or several, keeps a missing `player_id` and gets an
   `unresolved` coverage row. A name is never guessed.

The contemporary overrides the reference reader kept in code live in `identity_overrides.csv`, so
they need dated evidence and cannot reach a historical namesake.

## Baseline features (`fantasygolf.baseline_features`)

A better model is measured against the incumbent, so the incumbent's preseason rows must rebuild
from a clean checkout. `build_features` rebuilds the reference checkout's panel
(`analytics.make_panel`, `annual_outcomes`, `schedules`, `payout_audit`) and pathway design
(`pathways.pathway_features`, `design`) from the portable inputs as of a decision date, and keeps
what was observed apart from what the incumbent imputed. The module imports nothing local beyond
`fantasygolf.research_inputs`: the standard library, pandas and numpy.

### Public interface

| name | does |
|---|---|
| `build_features(bundle: InputBundle, *, decision_at: str, mode: str = "incumbent-v1", target_season: int \| None = None) -> FeatureBundle` | One row per cohort member and season, from the earliest season the inputs name through the decision season. Accepts `incumbent-v1`, `strict-as-of` or `complete-coverage`. `decision_at` is an ISO date for legacy calls and an ISO timestamp with a UTC offset when `target_season` is supplied. |
| `FeatureBundle` | Frozen dataclass with `features`, `labels` and `evidence` keyed by `year` (the season forecast) and `player_id`. `mode` names the feature rules used. An explicit target carries both `target_season` and the original `decision_at` timestamp. |
| `event_coverage(bundle: InputBundle, *, season: int, event_ids=None) -> DataFrame` | One row per expected regular-season edition, or per distinct id in an explicit scope. Includes editions without payouts. |

- `features`: what is known before the season (below). No outcome is a feature, and no column is
  in both `features` and `labels`.
- `labels`: `exposure`, `share_bps`, `starts`, `major_starts`, `points`, `conditional_bps` and
  `target_sg` (the season's strokes-gained total).
- `evidence`: one boolean column per feature, named like it. True where the value rests on
  observed inputs (a documented zero included), False where it was imputed or its input is
  unavailable. `incumbent-v1` and `strict-as-of` share masks. `complete-coverage` also masks
  lags whose season fails the corresponding coverage check.

### Seasons, cutoffs and cohorts

- The last feature season is `target_season` when supplied. Legacy calls build through the
  year after `decision_at`, including when the date falls on January 1.
- Historical folds and legacy rows use min(January 1 of season `Y`, `decision_at`) as their
  `known_on` limit. Their status changes must be effective by January 1 of `Y`. For the explicit
  target row, graduates, status changes and eligible feeder results use `decision_at` as their
  inclusive availability limit. Target-row status changes must also be effective by that cutoff.
  The latest status by `effective_on`, then `known_on`, wins. Korn Ferry and Q-school results
  retain their prior-calendar-year lags.
- Offset-aware evidence is compared as instants after conversion to the cutoff's offset (UTC for
  legacy date-only calls). Date-only evidence uses its calendar date, inclusive through the
  cutoff's local day. January 1 historical boundaries use midnight at that same offset.
- Annual payout and skill features for `Y` read only seasons before `Y`. Realized payouts and
  skill for `Y` remain available as labels.
- The cohort of `Y` is chosen before its outcomes: players with a start at a counted event or a
  strokes-gained season in `Y-3..Y-1`, graduates of `Y` known by the cutoff, and in the decision
  season only the entry-form candidates with a `player_id`. Appending annual payouts or skill
  for season `Y` or later leaves row `Y`'s features, evidence and cohort unchanged.

### Event calendar and weights

- The regular scope starts from the season's schedule. Editions must start in the season's
  calendar year and have published FedEx points. Series 027, 028 and 060 and 2027 events named
  `Additional Event` are exempt from the points requirement. The first series-027 playoff
  start ends the scope. A missing, undated, conflicting or otherwise unsupported playoff
  boundary leaves regular-season eligibility unknown. The boundary must be `COMPLETED`.
- `event_coverage` uses the cached `raw/analytics-schedules/<year>.json` and
  `raw/pgatour-public/<year>/schedule.json` calendars. It retains expected editions with missing
  or unsupported evidence, including unfinished and undated editions. A documented cancellation
  in a supported calendar drops out of the default scope, as do wraparound starts from another
  calendar year and events at or after the playoff boundary.
- The loader retains the first schedule row, with analytics schedules ahead of public schedules.
  It reports conflicts before deduplication. A name difference is a calendar conflict when it
  changes whether an otherwise unpointed 2027 edition qualifies as an `Additional Event`.
  `event_coverage` applies the same check to direct schedule rows and keeps the disputed edition
  ineligible even when its board reconciles. The frozen calculation uses the retained row.
- `event_ids` defines the scope directly, including fall or playoff editions if requested.
  Unknown and canceled editions get their own ineligible rows. The edition must still appear in
  the requested season's supported calendar with valid dates and completed status.
- Weight 0.75 for a major (series 014, 026, 033, 100), 0.6 for THE PLAYERS (011), the 2023
  designated events and from 2024 a `700 pts` event, and 1.0 otherwise. The 2020–21
  second-staging ids map to their historical series.

### Event coverage columns

| column | evidence |
|---|---|
| `year`, `event_id`, `series` | Requested season, edition id and historical series after aliasing. |
| `start_date`, `end_date`, `calendar_source` | Scheduled dates and the retained calendar file. A conflicting calendar still fails the audit. |
| `weight`, `purse`, `purse_source` | League weight, available purse used for the budget and its source (`reviewed edition` or `schedule`). |
| `source`, `paid_total` | Payout board source or conflicting source names, and the sum of available numeric money before league adjustments. A partial sum can appear for an incomplete board. |
| `reconciliation_basis`, `reconciled` | The basis (`purse`, `reviewed total`, `backfill audit` or `verified total`) and whether the money total clears that check. |
| `payout_complete` | Supported, dated, completed edition with a positive purse, a supported reconciled board, no unresolved payout conflict, valid money, unique payouts and every positive payment resolved to a player. |
| `field_complete` | Complete payout evidence and a matching `fields` roster with every starter resolved. `DNS` rows are excluded. An unresolved zero-dollar starter can leave the payout complete. |
| `eligible` | Complete payout evidence and an established playoff boundary for the default scope. An explicit scope needs no playoff boundary. |
| `reason` | First calendar, payout, boundary or entrant gap. Empty when all checks pass. |

Ordinary `archive` and `results` boards reconcile when their total is 97–103% of the purse.
A `reviewed board` carries the loader's cent-level check of the independently declared
`official_total`. A `verified backfill` carries its loader audit, which uses independent totals
when available and the advertised purse otherwise. A retained archive with an
`archive_payout_verification` record carries the independent cent check. Strict coverage accepts
these audits and still requires a positive purse and valid, unique payouts with every positive
payment resolved. The historical 2026 exemption applies only to the frozen calculation.

A `payout_backfill` coverage row with status `conflict` for `raw/payout-backfill/<event_id>.json`
records an unresolved disagreement with the retained archive. Strict coverage marks the payout
and field incomplete and the edition ineligible, even if both totals equal the purse. The report
keeps the retained source, paid sum and reconciliation result. A `superseded` or `rejected`
alternative alone leaves the retained board subject to the usual completeness checks.

### Annual labels and `complete-coverage` features

The budget is the sum of purse x weight over counted editions. A missed cut (`CUT`, `MC`,
`MISSED CUT`) earns 0 KFGL money. A `DNS` row is excluded from starts. `points` = money x weight,
`share_bps` = 1e4 x points / budget,
`exposure` = entered weighted purse / budget and `conditional_bps` = 1e4 x points / entered
weighted purse.

- `complete-coverage` requires a nonempty regular scope with every edition eligible and ended
  by `decision_at` before producing annual `points`, `share_bps` or earnings lags. A missing
  edition leaves the whole season's earnings unknown. Complete payout evidence gives a
  documented non-earner zero even when an unresolved non-earner leaves the entrant roster
  incomplete.
- `exposure`, `starts`, `major_starts`, `conditional_bps` and the exposure and starts lags also
  require complete fields for every edition. A documented non-starter has zero starts and
  exposure. Its conditional share is missing because it has no entered purse. `target_sg`
  comes from the published season total independently of payout and entrant coverage.
- Missing season inputs stay missing in the features and their evidence masks are False. An
  unknown earnings lag leaves its derived shares unknown, including `rolling_share_bps` if any
  of the three seasons is missing. Documented zeroes retain True evidence masks.

### Frozen event and label calculation

`incumbent-v1` and `strict-as-of` count the completed, calendar-year editions before the
completed series-027 boundary that pass the points rule and reconciliation. The frozen check
accepts reviewed boards, verified backfills and independently verified archive editions. The
2026 total-check exemption applies to legacy archive and results boards. The rules require a
positive purse, known money on every row, unique player payouts and resolved positive payments.
At least one counted edition establishes the season budget and labels. An absent past player
has zero earnings and starts, with conditional share missing. Published `target_sg` is independent
of the payout labels.

### Features: `incumbent-v1`

| columns | formula |
|---|---|
| `lag{1,2}_{exposure,share_bps,starts,major_starts,unweighted_money}` | the outcome of `Y-1`, `Y-2` (`unweighted_money` is KFGL money before weights) |
| `rolling_share_bps` | (4 x lag1 + 2 x lag2 + lag3) / 7 of `share_bps` |
| `prior_{ott,approach,around_green,putting,total}` | sum(value x n) / (sum n + 25) over the seasons in `Y-3..Y-1` publishing the component, n = rounds x 0.5^(Y-1-season) |
| `evidence_rounds`, `last_sg`, `sg_observed` | sum n; the `Y-1` total; whether it exists |
| `ranked_seasons`, `ranked_seasons_capped`, `established` | seasons before `Y` with a total; capped at 8; at least 2 |
| `prior_activity`, `known_graduate` | a start or skill season in `Y-3..Y-1`; a graduate of `Y` |
| `age`, `age_missing`, `age_centered`, `age_after_36` | years of 365.2425 days on 1 January `Y`; whether missing; age - 32; max(age - 36, 0) |
| `last_status`, `restricted` | the latest status change; whether it is a departure (suspended, resigned, removed, other tour, retired, left full-time touring, deceased) |
| `kft_starts`, `kft_rounds`, `kft_top10s`, `kft_schedule_fraction` | Korn Ferry results in `Y-1`: starts, rounds, top tens, starts / events held |
| `kft_scoring`, `kft_top10`, `kft_finish` | relative strokes / (rounds + 20); top tens / (starts + 3); mean of 1 - (finish - 1) / (field - 1), 0 without a numeric finish |
| `previous_kft_scoring` | the same scoring over `Y-2` |
| `kft_qschool`, `pga_qschool`, `q_finish`, `q_card` | the route and finish of the latest Q-school in `Y-1`; a PGA TOUR card below 5th, or at 5th (in 2026 only `pgatour:54783`, the playoff winner) |
| `graduate_strength`, `college_strength` | clip((31 - class rank) / 30, 0, 1); no input, so 0 |
| `recent_feeder`, `cohort` | a Korn Ferry result in `Y-1` or a graduate; `established`, else `limited with feeder`, else `limited other` |
| `recent_share`, `older_share`, `recent_rounds`, `kft_starts_log` | log1p of lag1 and lag2 `share_bps`, `evidence_rounds`, `kft_starts` |
| `limited_<column>` | column x (1 - established) for the nine interaction columns of the reference |

Missing values follow the reference: lags and lag3 are 0, the age terms take a missing age as 32,
and the reference's core and feeder model columns are 0 where missing. `kft_starts`, `kft_rounds`,
`kft_top10s`, `evidence_rounds`, `last_sg`, `age`, `last_status` and the component priors other
than `prior_total` stay missing, as they did.

### Features: `strict-as-of`

The same rows, columns, cutoffs and formulas, with nothing filled: a value whose input season or
source is unavailable is missing, and so is anything derived from it (`rolling_share_bps` with one
unknown season is missing, never reweighted). A documented zero stays 0: the lag of a season with
counted events in which the player did not start, a count or flag over a register
(`ranked_seasons`, `known_graduate`, `restricted`) and the indicators (`sg_observed`,
`age_missing`, `prior_activity`, `recent_feeder`, `established`, `cohort`). Missing: priors
without a published season, the age terms without a birth date, the Korn Ferry columns without a
result, `previous_kft_scoring` without a `Y-2` result, the Q-school columns without a Q-school,
`graduate_strength` without a class rank, and for everyone the unsourced `college_strength`,
`pga_qschool` and `q_card`.

### Compatibility assumptions

- Both paths use the payout boards and identity resolution selected by `load_inputs`. The frozen
  participation history checks entrant IDs directly in payouts. `complete-coverage` also checks
  the normalized `fields`.
- The bundle has no college classes, no PGA TOUR Q-school route (`load_inputs` labels every
  Q-school `kft_qschool`), no historical tour-card list and no entry-form ages. So
  `college_strength`, `pga_qschool` and `q_card` come out 0, pre-ranking card holders are not
  graduates, and every age comes from `birth_date`.
- The cohort is `make_panel`'s as `analytics.run` called it; the career analysis also added every
  player with a Korn Ferry result in `Y-1`. Here such a player joins once he graduates or starts.
- The year-specific rules (2023 designated events, `700 pts` from 2024, the 2026 audit exemption,
  the 2026 fifth card, the 2027 additional events) are part of `incumbent-v1`; changing one makes
  a new version.
- Rows begin at the earliest season the inputs name rather than the reference's fixed 2014;
  seasons with an empty cohort have no rows. `recent_feeder` is 0 rather than missing for a
  non-feeder (no model column reads it and `cohort` is unchanged). The descriptive `q_event`,
  `q_position`, `q_completed`, `college_rank` and `college_class` are not carried. Two graduate
  rows for one player and season known by the cutoff keep the later; the reference raised.
- Annual payout and skill sources have season precision. The annual boundary treats the prior
  seasons as complete at the fold. The reference's decision was in December after every counted
  event.

### Rulings

- `strict-as-of` uses `incumbent-v1`'s per-season cutoff, min(1 January `Y`, `decision_at`), for
  past seasons; a decision-date offset for training rows would be a later mode.
- The decision season's labels follow the reference: taken from the bundle where an outcome
  exists, never zero-filled, since an in-progress season is no evidence of no starts. Its events
  must be completed like any other season's; the reference left the season out of its audit.
- A season with no series-027 event counts no event, as in the reference: without the playoff cut
  the counted events are unknown, so its outcomes are unknown rather than guessed.

## Baseline models (`fantasygolf.baseline_models`)

A challenger is judged against the incumbent and against simple benchmarks, so every benchmark
forecasts through one interface, from the same candidates, events, weights and purses.
`forecast` ports only the reference's fit and predict slices: the season models of
`pathways.compare` (`purse_estimator`), the selection in `career_analysis.run`, the base event
model of `event_forecast.event_frames` and `run_events`, and the weekly cap of
`opportunity.simultaneous_events`. Reporting, backtest tables, intervals, dashboards and the
attempt model stay behind. The frozen benchmarks import only the feature and input bundles
from the package. The opt-in earnings share challengers load their models on demand.

### Public interface

| name | does |
|---|---|
| `forecast(features: FeatureBundle, *, method: str, fit_before: str, seed: int, inputs: InputBundle, scope: ForecastScope) -> ForecastBundle` | Fits `method` on the seasons before the forecast season and returns every candidate and scope event. An unknown method or a `fit_before` that is not an ISO date raises `ValueError`. `seed` controls the boosted fit. |
| `ForecastScope` | Frozen dataclass: `candidates` (tuple of player ids, the rows of every output) and `events` (DataFrame of the forecast season's events: `event_id`, `start_date`, `purse`, the purse assumption, and `weight`, the KFGL weight). |
| `ForecastBundle` | Frozen dataclass: `method`, `season` (int), `selected` (incumbent-v1's season model, `None` for other methods), `players`, `events`, `unavailable` (below). |
| `event_points(p_start, conditional_share, purse, weight)` | p_start x conditional_share x purse x weight, on scalars or aligned Series. |
| `cap_week(rows)` | `rows` has `player_id`, `start_date`, `p_start`; returns `p_start` aligned to `rows.index`, each player's probabilities in one Monday-Sunday week (`W-SUN`) divided by max(1, their sum). |

### Models and their settings

| method | fit | expected points |
|---|---|---|
| `incumbent-v1` | the selected season model (below) on `share_bps` | share x budget / 1e4 |
| `event-base-v1` | a start model and a payout model on event rows (below) | sum over scope events of p_start x points_if_started |
| `opportunity-capped-v1` | event-base-v1's fit; its `p_start` through `cap_week` | the same sum with the capped p_start |
| `earnings-lag1` | none: last season's `lag1_share_bps` | lag1 share x budget / 1e4 |
| `earnings-rolling` | none: `rolling_share_bps`, (4 x lag1 + 2 x lag2 + lag3) / 7 | rolling share x budget / 1e4 |
| `pooled-share-v1` | shared ridge on complete earlier-season `share_bps`, plus shrunken pathway deviations | share x budget / 1e4 |
| `boosted-share-v1` | shallow histogram gradient boosting with Poisson loss on the same labels | share x budget / 1e4 |
| `blend-share-v1` | equal weights on `pooled-share-v1` and `boosted-share-v1` | arithmetic mean of the two priced season expectations |

The budget is sum(purse x weight) over `scope.events`, the same for every method.

- incumbent-v1's season models are StandardScaler then TweedieRegressor(power=1, alpha=0.35,
  max_iter=400) on `share_bps`: `shared_core` reads `CORE`, `shared_pathways` `CORE` and
  `FEEDER`, `interactions` those plus the nine `limited_<column>` interactions, and `separate`
  fits `CORE` and `FEEDER` apart for established and limited players. A candidate whose
  `last_status` is `deceased` gets a share of 0.
- event-base-v1 has one row per cohort member of a season and event. The start model is
  StandardScaler then LogisticRegression(C=0.5, max_iter=250) on whether he entered; the payout
  model is StandardScaler then TweedieRegressor(power=1, alpha=0.5, max_iter=400) on
  `purse_share_bps` = 1e4 x KFGL money / purse over the rows that entered, reading
  `history_access_proxy` in place of `access_evidence`. `conditional_share` is its prediction
  / 1e4 (the reference's `conditional_purse_bps`). A deceased candidate's `p_start` is 0. Both
  read `CORE`, `FEEDER` and the event features:

| event feature | formula, over the entries of `Y-3..Y-1` |
|---|---|
| `previous_class_rate` | the player's entries at events of this class / max(1, events of this class held) |
| `previous_field_size` | the identified field of the series' earliest edition when it was the same class, else the class median, else 120 |
| `previous_event` | an entry at this series |
| `event_history_available` | the series was held |
| `major`, `signature`, `additional` | the event's class |
| `access_evidence`, `history_access_proxy` | a major, and the player won a major (`1`, `T1`) or finished in the top five (`T?n`, n <= 5) at this series in `Y-1` |
| `restricted_major`, `graduate_regular`, `experienced_signature` | `restricted` at a major; min(`known_graduate` + `q_card`, 1) at an event neither major nor signature; `sg_observed` at a signature event |

An event's class is `major` by series (014, 026, 033, 100), `signature_or_players` by KFGL weight
0.6 (THE PLAYERS, the 2023 designated events, a `700 pts` event from 2024), `additional` when its
schedule row has `300 pts` or "Additional Event" in its name, else `regular`. Past events take
their weight from the counted-event rules of Baseline features; scope events from the scope.

### Fit cutoffs and folds

- `fit_before` is an ISO date; the forecast season is the first season starting on or after it:
  its year when it is 1 January, else the next (2023-12-01 and 2024-01-01 forecast 2024,
  2023-01-01 forecasts 2023).
- Every fit reads only seasons before the forecast season. The season model trains on rows
  with known `share_bps`. Event features read the preceding three seasons. The forecast
  season supplies preseason features and the forecast scope supplies its events.
- incumbent-v1 scores folds `Y` = 2018 to season - 2, each fitted on the seasons before `Y` with
  known labels, then refits the selected model on every season before the forecast season. A
  fold without labelled rows or training rows is skipped; with no fold left it raises
  `ValueError`.
- In `complete-coverage`, event-base-v1 and the capped event benchmark use eligible past
  editions with `field_complete` and an end date by the cutoff. These editions can supply
  participation and conditional payout observations even if other boards in their season are
  missing. For season `Y`, a verified start in such an edition or a strokes-gained season in
  `Y-3..Y-1` qualifies a player for the event training cohort. Graduates of `Y` known by the
  preseason cutoff also qualify. The fit treats an absent cohort member as a non-starter at a
  complete edition. Payout-complete editions with incomplete fields can still supply earnings
  evidence to the preseason feature panel. Frozen fits use the reference's preseason cohort
  and counted events with ids for every non-`DNS` entrant.
- Each `complete-coverage` regression or classifier fits its own median fills and missingness
  indicators on its training rows before scaling. Each season validation fold fits preprocessing
  afresh, and the event payout fit uses only training starters. An entirely missing training
  column uses a numeric zero placeholder with a missingness indicator. Validation and forecast
  rows use the fitted transforms. Labels, raw lags and evidence masks retain their missingness.

### Selection

incumbent-v1 chooses its season model before the forecast and before reading any forecast-season
label: the lowest mean MAE (bps) over every fold and cohort pair of the folds 2018 to season - 2
and the cohorts `established` and `limited with feeder`, each pair weighed equally as in the
reference. The choice is `selected`. A method is never chosen for the caller: `forecast` runs the
method it is given.

### Input and output contract

- Use `build_features(inputs, ...)` in `incumbent-v1` for the filled frozen design or in
  `complete-coverage` for research fits with training-only imputation. `strict-as-of` exposes
  the unfilled legacy panel. `inputs` is the bundle the features were built from.
- The direct earnings benchmarks use the available lag or rolling share as-is. An unavailable
  share gives a missing forecast with a reason. Research fits with insufficient complete training
  evidence also report an unavailable forecast.
- `players`: one row per candidate, in `scope.candidates` order: `player_id`, `expected_points`,
  `expected_starts` (the sum of `p_start`), `reason`.
- `events`: one row per candidate and scope event: `player_id`, `event_id`, `purse` and `weight`
  as supplied, `p_start`, `conditional_share`, `points_if_started` = conditional_share x purse x
  weight, `expected_points` = p_start x points_if_started, `reason`.
- The purse only prices points: no probability or share reads it.
- A candidate without a feature row in the forecast season (not in its cohort) has every value
  missing and a `reason` saying so, never 0. `reason` is empty where nothing else is missing.

### Unavailable metrics

`unavailable` maps `<table>.<column>` to why, for every value column the method never fills, and
`draws` for every method:

- the season methods (`incumbent-v1`, `earnings-lag1`, `earnings-rolling`): `events.p_start`,
  `events.conditional_share`, `events.points_if_started`, `events.expected_points` and
  `players.expected_starts`, which stay missing, never 0;
- every method: `draws`. No benchmark makes joint draws, and none reports a distribution (the
  reference's `payout_intervals` quantiles are not ported).

### The capped benchmark's limits

`opportunity-capped-v1` retains the reference's capped playing-time calculation as a benchmark,
on event-base-v1's probabilities instead of the reference's attempt model (the bundle has no
entry lists). It caps marginal per-week probabilities and is not a joint draw: two events in one
week keep separate probabilities summing to at most one, but nothing says which one a player
plays or that he plays neither, and no dependence across events, weeks or players is modelled.
Its expected points and starts are sums of marginals; it gives no variance or quantile.
`conditional_share` and `points_if_started` are event-base-v1's.

### Compatibility assumptions

- The bundle has no qualifier list, so no candidate is `listed_qualified`: `access_evidence`
  equals `history_access_proxy` in every season (the reference added listed qualifications in
  the forecast season only).
- The bundle has no field-strength forecast: the reference's `field_purse_bps`,
  `after_cut_purse_bps` and `has_cut` are not ported. The base model never read them.
- The reference read event classes from its schedule JSON; here a scope event's class comes from
  its series and supplied weight, with `additional` from the inputs' schedule row when present.
- A season's event rows are the feature bundle's cohort of that season (the reference's panel),
  and only the forecast season's fit is ported, not the reference's backtest folds 2024 onward.

### Rulings

- `earnings-lag1` and `earnings-rolling` give a deceased candidate 0 points, as `incumbent-v1`
  and the event models do: a death known by the decision date is shared knowledge, not an
  earnings signal.
- `selected` is `None` for every method but `incumbent-v1`; the others choose no season model.
- `previous_field_size` keeps the reference's earliest edition in `Y-3..Y-1` (it sorts by year
  and keeps the first row, although it names the result `latest_sizes`): this is the frozen
  benchmark.
- An exact selection tie goes to the first of `shared_core`, `shared_pathways`, `interactions`,
  `separate`; the reference's order on a tie was unspecified.
- The event models count past events with `baseline_features`' counted-event rules, so the
  benchmarks and the features read the same events.

### Pooled earnings shares

`pooled-share-v1` fits on the finite, nonnegative labels of earlier seasons in a
`complete-coverage` bundle. The shared ridge has an unpenalized intercept and alpha 20.
It reads `CORE` and `FEEDER`, masks unobserved inputs using the bundle's evidence, and learns
median fills, missingness indicators and standardization from labeled training rows. For each
`features.cohort`, add the sum of shared-fit residuals divided by the group's count plus 20.
A sparse pathway is pulled toward the shared prediction. An unseen pathway gets the shared
prediction. Floor the share at zero before pricing it with the weighted scope purse.

An eligible candidate needs a season row and prior activity, recent feeder or graduate evidence,
or observed round skill. A known death forces zero when the fit is available. Missing earnings
training or candidate evidence leaves an explained gap. The model supplies season points only.

Optional `InputBundle.features["rounds"]` uses the normalized Circuit transfer and Round skill
schema. Refit both models for each row season and take the last player posterior, with drift
variance through the decision. The panel's explicit timestamp controls skill for its declared
target season. An older bundle with a timestamp alone uses its last panel season as the target.
Other folds use the earliest of January 1 of the fold, `fit_before`, and any panel timestamp.
Round dates are calendar days strictly before the decision day. Availability stamps
(`available_at`, `published_at`, `known_on`) must be at or before the decision when supplied.
Offset-bearing dates use the decision zone and naive dates use that zone (UTC for legacy dates).
The held class consists of known graduate IDs and IDs tagged `graduates-YYYY` in eligible rounds
for that fold. Exclude all their rounds from January 1 onward before fitting transfer and skill,
including untagged outcomes. Their eligible earlier rounds still inform their predictions.

Optional `round_skill` rows carry `player_id`, `season`, `mean`, `sd` and `evidence_cutoff`.
Use the latest valid version by that row's decision, ahead of a raw-round estimate. The provider
must use the common stroke scale and attest that its inputs, including fitted adjustments, were
available by its evidence cutoff and excluded the held class's in-season outcomes for every
estimate. Date normalized inputs with their verified availability when it differs from the round
date. Give a skill contrast weight `1 / (1 + (sd / 2)²)` around a center learned from training
with those weights. Missing skill has neutral contrast and its own observation flag.

The forecast's `diagnostics` and the registered `pooled-evidence.json` show training seasons and
counts, the shared fit and pathway counts, weights and deviations.

### Boosted earnings shares and equal-weight blend

`boosted-share-v1` shares the pooled model's eligible labels, evidence masking, decision-time
skill inputs and candidate support rules. Histogram boosting drops inputs with no training
observations and learns bin edges and missing-value routing from eligible training rows.
The fixed settings use Poisson loss, 100 iterations, learning rate 0.05, depth 2, up to four
leaves per tree, at least 15 rows per leaf, L2 regularization 10 and 64 bins. The fit has early
stopping disabled and takes the registered seed modulo 2³².
A fold with only zero labels predicts zero for supported candidates.

`blend-share-v1` prices each component for the same scope and averages the two finite results
with weights 0.5 and 0.5. For candidates with a feature row, the forecast reason identifies
any component that lacks support.
Both challengers output season-point expectations. Start probabilities, event payouts, intervals
and draws are unavailable. Their diagnostics record training seasons, row and skill counts,
the boosting configuration and, for the blend, both component fits and weights. Register either
challenger explicitly through its method name.

## Research runs (`fantasygolf.research`)

A forecast is evidence only when it can be traced to its inputs and reproduced. A research run
registers one method's forecast of one season, from one input root, under a `run_id`, and writes
its per-player forecasts and one pick per entry-form group. `fantasygolf predict` and
`fantasygolf backtest` drive it offline from the input root and any frozen draft selection.
They write the registry and, for `backtest`, the ledger or the evaluation report.

### Public interface

| name | does |
|---|---|
| `run(manifest: Path, output_dir: Path, *, offline: bool) -> dict` | Registers the spec in the file `manifest` in the registry `output_dir` as `output_dir/<run_id>/`, or replays it when it is registered, and returns the run's manifest. `offline=False` raises `ValueError`: runs never fetch. |
| `register_run(spec: dict, root: Path) -> Path` | Registers a spec (its `input_root` absolute) without forecasting: `root/<run_id>/manifest.json` with empty `outputs`, which the first `run` fills. Returns the directory. |
| `reproduce(manifest, output_dir, reference, ledger, *, offline) -> dict` | Runs every spec in `manifest` (one spec or a list) as `run` does and compares each run with the frozen reports in `reference` (below). |
| `evaluate_runs(manifest, output_dir, report, *, offline) -> dict` | Runs every spec in `manifest` as `run` does and scores the runs against their seasons' outcomes with `research_evaluation.evaluate` (Backtest evaluation). |
| `register_draws(draws, root, name) -> Path` | Registers either full-field simulator's draws as `root/<name>/` (Season simulation, Registration). |

### Run spec (`run.json`)

| key | holds |
|---|---|
| `run_id` | the run's name in its registry: letters, digits, `.`, `_`, `-` |
| `input_root` | an input root laid out like `data/` (Portable baseline inputs), read with `load_inputs` and never written to; a relative path resolves against the spec file's folder, never the working directory |
| `method` | a `baseline_models` method, which names its version (`incumbent-v1`, `earnings-lag1`, ...) |
| `cutoff` | ISO date for legacy specs, or an ISO timestamp with a UTC offset when `target_season` is supplied. The cutoff's calendar date resolves form identities. |
| `target_season` | Optional integer. January 1 of this season selects the forecast season via `fit_before`. The declared cutoff controls the target row's dated evidence and the local date limit for complete event history. With a legacy date-only spec, `fit_before` is `cutoff` and the forecast season is the first starting on or after that date. |
| `seed` | integer, passed to `forecast` |
| `scope` | `{"events": [{"event_id", "start_date", "purse", "weight"}, ...]}`: the season's events, purse assumptions and KFGL weights, the `ForecastScope` events |
| `draft_evidence` | Optional path to a snapshot store's `manifests/` selection JSON, relative to the spec when given as a relative path. Requires `target_season`. Each supplied event has `event_id`, `start_date`, `weight` and optionally `event_class` (`major`, `signature_or_players`, `additional` or `regular`). |
| `status` | optional: `prospective` or `exploratory` asks for that status (below) |
| `timing` | optional: `preseason` (default), a forecast made at the cutoff, or `diagnostic`, one made with hindsight (realized purses, a declared field) |
| `evidence` | optional: `proxy` (default) or `real`, when the input root's entry form is the season's actual form |

Any other key, a missing key or an unknown method raises `ValueError` before anything is read.
The candidates are the entry form's names that resolve to a `player_id`, sorted by id.
In a legacy January 1 spec, the model forecasts that calendar year and the feature builder
adds the form candidates to the following year's cohort, as before. An explicit target adds
them to the forecast season itself.

The provisional 2027 draft spec uses `"target_season": 2027` and
`"cutoff": "2027-01-17T12:00:00-05:00"`. The annual fit reads pre-2027 payouts and skill, and
the spec supplies the remaining-event scope while the league's treatment of events underway
is unconfirmed. Private retrospective form checks use the January 17 heuristic for 2024–2026.
Those draft dates are unverified, and the 2024 workbook's December 2026 save date limits what
it establishes about the original draft.

### Outputs (`<output-dir>/<run_id>/`)

- `forecasts.csv`: one row per candidate, sorted by `player_id`: `player_id`, `expected_points`,
  `expected_starts`, `reason` (`forecast`'s `players`; a missing value has its reason).
- `event_forecasts.csv` for event methods records player, event, start probability, conditional
  payout and expected points. `weekly_choices.csv` records each player-week's probabilities
  across events and `NO_START` for `weekly-choice-v1`.
- `picks.csv`: one row per group 1..20: `group`, `entry_name` (the form's spelling), `player_id`,
  `expected_points`. The pick is the group's candidate with the highest expected points; equal
  forecasts go to the lower `player_id` (string order), whatever the form's order, through
  `picks.rank_tiers` on the candidates sorted by id. A name that resolves to no player is never
  picked; a group with no forecast candidate keeps its row with the other columns blank.
- `manifest.json` records `run_id`, `method`, `feature_mode`, `cutoff`, `season`, `seed`, `scope`,
  `status`, `timing`, `evidence`, `hashes`, `comparison_key`, `outputs` (file name -> sha256)
  and `spec` (the spec as given).
- `comparison_key`: sha256 of the canonical JSON of what methods must share to be compared: the
  season, the scope events sorted by `event_id` (purse assumptions and weights included), the
  entry form's resolved `(group, player_id)` pairs and the scoring and availability rules.
  It includes the cutoff as supplied, with time and offset for explicit targets. The key stays
  independent of method, seed, `run_id` and labels. Backtest recomputes it on replay.

Frozen runs compare on their resolved scope, purse provenance, cutoff and mapped access claims.
Replay checks the selection's decision instant, each referenced snapshot's hash and selected
row, and the registered CSV hashes against regenerated and persisted files. Input identity
includes the selection bytes. Events dated on or before the cutoff's local date are listed as
`already_started`. A declared class from the decision calendar sets the class for purse fallback
and forecasts and is part of the registered scope, rules hash and comparison key. For events
without a declaration, class inference uses the earlier series history, known major series and
the supplied weight. A remaining event uses its published purse, then the latest earlier matching
series and class, then the latest earlier season's class mean from completed regular-season events.
Prior prices come from the historical calendar, with eligible frozen observations taking
precedence. The manifest names the source and event IDs. An unresolved purse leaves event and
season points blank while keeping supported start probabilities.

To reproduce locally, use the offline `predict` command in the README with your frozen selection
and explicit calendar. Inspect `draft_evidence` for selected snapshot hashes, access coverage,
purse fallback counts and unresolved events. Register `event-base-v1` with the same spec under a
different run ID to compare start and points coverage on matching rows. Where complete outcomes
exist, use `weekly_choice.compare_participation` on the covered rows with the same conditional
payouts. A prospective run reports forecast coverage while outcomes are pending.

CSVs are UTF-8 with `\n` line ends and pandas' shortest round-trip floats, so identical forecasts
give identical bytes.

| hash | sha256 of (canonical JSON, sorted keys) |
|---|---|
| `inputs` | every file `load_inputs` read, path -> sha256 of its bytes (its `inventory`) |
| `model` | the method, feature mode and model sources, including the share fit, round-skill and circuit-transfer sources for the earnings share methods |
| `rules` | the season, the scope and the pick rule |
| `code` | every `.py` file of the installed `fantasygolf` package |
| `environment` | the Python implementation and version, platform and the versions of duckdb, numpy, pandas, scikit-learn and scipy |

### Registration and replay

New research registrations use `complete-coverage` for every method, including a run of the
`incumbent-v1` model. `backtest --reference` selects the frozen `incumbent-v1` feature mode and
its 2026 exemption. The manifest's `feature_mode` identifies which path ran and contributes to
the model hash. The two modes require separate run ids or registries.

A registered run never changes. Running its `run_id` again compares the spec and the `inputs`,
`model` and `rules` hashes with the registered ones: any difference raises `ValueError` (the
CLI exits 1) naming what changed, and the change registers only under a new `run_id`. With all
equal the run replays: it forecasts again and must reproduce the registered output hashes byte
for byte, else `ValueError`; it rewrites nothing either way. `code` and `environment` record the
provenance and do not block a replay: a run reproduces across code and environment changes only
when its outputs come out identical.

### Exploratory and prospective status

A run is `exploratory` when its season was already inspected: the input root holds payouts of
that season, or a run in the same registry registered the season as `exploratory`. Otherwise it
is `prospective`, a forecast made before its outcomes could be seen. Asking for `prospective` on
an inspected season raises `ValueError` and registers nothing, so a replay from inputs without
the outcomes cannot relabel an inspected season. A registered run keeps the status it registered
with. Asking for `exploratory` registers a trial even for an uninspected season, which marks the
season inspected in that registry.

### Reproduction ledger (`fantasygolf backtest`)

`backtest` runs every spec of its `--manifest` and compares each run with the frozen reports in
`--reference` (`kfgl_form_player_forecasts.csv`, `kfgl_form_picks.csv`, read only; local and
private, never fixtures). It writes `ledger.csv` and `summary.json` to `--ledger` (default
`reports/reproduction`, ignored); it never changes the reports or a registered run to make them
agree.

- Each frozen forecast row of the run's season is compared with the run's forecast of its
  `player_id`, in the reference column's unit: `earnings-lag1` against
  `lag1_share_bps_forecast_purse_bps`, `earnings-rolling` against
  `rolling_share_bps_forecast_purse_bps`, `incumbent-v1` against the column of the season model
  the reference selected that season (`season_model_selected_before_draft`), each a share of the
  scope budget in basis points (expected points x 1e4 / sum(purse x weight)), and
  `event-base-v1` against `event_base_forecast_points` in points. A method without a reference
  column compares nothing.
- Each frozen pick of that season and reference method is compared with the run's pick of the
  group by entry name.
- `ledger.csv` has a row per comparison: `run_id`, `season`, `method`, `kind` (`forecast` or
  `pick`), `group`, `entry_name`, `player_id`, `reference`, `reproduced`, `difference`, `status`:
  `match` within tolerance (|difference| <= 1e-6 + 1e-6 x |reference|; picks: the same name),
  `discrepancy`, or `missing` when the run has no value.
- `summary.json` gives the tolerance, the frozen rows and how many were checked, per-run counts
  and the largest difference, and the reference columns no run compared.

The reports forecast each season's own entry form, so a reproduction spec per season points at
an input root whose `manual/entry_form.xlsx` is that season's form.

### Archived training profile

From a clean checkout, stage the owner’s offline package under `data/private/`. Put each form’s
input tree in `archive/2024`, `archive/2025` or `archive/2026`. Stage the read-only DuckDB,
form, reviewed form overrides, graduate, card and status CSVs, raw college classes, feeder
player directories and finals, calendars, and original payout boards and field corrections at
their input paths. Use `raw/pgatour-public/2026/schedule.json` for the 2026 calendar.
[Input paths and capture formats](data-source.md#portable-baseline-inputs)

The owner supplies one `archived-sources.json` in each input tree. Create and retain the
coverage and disposition entries when reviewing the original source package, before staging
the files in the checkout. The manifest uses these keys.

| Key | JSON value and source |
|---|---|
| `expected_sources` | Array of relative paths exported from the reviewed source package. Include the whole benchmark inventory, especially standalone sources such as `manual/tour_graduates.csv`, player directories, field corrections and selected payout repairs. Keep this list when a staging copy is incomplete. |
| `required` | Array of relative paths staged for the run, normally the same list. The loader hashes each file and requires the database, form, cards and a college CSV. Retained feeder finals and payouts must have calendar entries even if a calendar is omitted from this list. An early year with no observed payouts needs no substitute calendar or synthetic results. |
| `excluded_editions` | Array of PGA edition IDs excluded from annual scope. Use the owner’s reviewed early-edition dispositions, identified by comparing the historical calendars with the retained payout boards and auditing paid identities and totals against the purse or official total. The benchmark excludes 37 editions lacking payout boards, 16 with unreconciled payouts and eight with unresolved paid identities. |
| `unlinked_unpaid_editions` | Array of retained edition IDs with reconciled money and unresolved unpaid entrants, identified from the original boards after applying reviewed identity and finish corrections. The 43 benchmark editions supply annual counts for identified players. The event fit still requires complete fields. |
| `paid_totals` | Object mapping edition IDs to the relative paths of raw Official Money leaderboards. The owner supplies the three 2026 checks from the archive's payout review. The loader reconciles each board to its recorded total to the cent. |
| `retrospective_closes` | Object mapping feeder-final paths to lowercase SHA-256 digests of the original JSON envelopes. For this diagnostic replay, the owner reviews finals captured after the last benchmark cutoff whose calendar close was in an earlier year. Use the calendar and envelope `downloaded` timestamp to identify those finals and `shasum -a 256` on each original file. The loader records the assumed close and verifies the digest. |

The date of a recorded feeder observation controls its availability by default. Its event
close determines the season it describes. The digest-bound exception assumes the designated
retrospective finals were observable at close. Raw college links use archived directory
identities and feeder names observable by the class evidence date. A form override establishes
the identity of a form entry. The dated replay leaves one 2021 class link unresolved because
the first matching feeder result closed in 2022. This changes forecasts from fits that use
college strength. The profile requires diagnostic timing.

In `data/private/archive-runs.json`, use the owner’s archived prior-purse scope and each
corresponding input tree (for example, `"input_root": "archive/2024"`). Set
`"input_profile": "archived-v1"`, `"evidence": "real"`, seed 11, the target season and its
January 1 UTC cutoff. Fit from 2014 onward. Earlier payouts supply lags and earlier skill
seasons count toward experience. The first rolling share is unavailable if its third payout
lag predates the archive.

Use the README backtest command for lagged earnings, rolling earnings, event-base and five
incumbent specs per form. Set `season_estimator` to `shared_core`, `shared_pathways`,
`interactions` or `separate` in the four fixed fits and omit it for automatic selection.
Use the frozen forecast and pick CSVs only as ledger references. The existing-field,
world-top-50 and combined event columns require separate access evidence. For challenger
scoring, use the same archive bytes and scope and run backtest without `--reference`.
Report portable-profile comparisons in a separate registry and ledger.

### Rulings

- `code` and `environment` are provenance, not identity: a replay under changed code or
  packages passes only when its outputs reproduce byte for byte.
- A registered run keeps its status; status is decided once, at registration.
- `register_run` refuses a relative `input_root`: a spec object has no folder to resolve it
  against.
- `backtest --reference` is the reproduction check against frozen reports; without
  `--reference`, `backtest` is the evaluation (Backtest evaluation).
- `timing` and `evidence` are optional with conservative-for-claims defaults: `preseason`,
  because a run's features and fits are as of its cutoff by construction, and `proxy`, because
  claiming the season's actual entry form must be explicit. They are kept out of the spec when
  absent, so specs and runs registered before the labels existed replay unchanged.

## Registered model comparison

This synthetic manifest names fictional registrations. Paths resolve relative to the manifest.

```json
{
  "analysis": "model_comparison", "version": 1, "trial_id": "fictional-trial",
  "protocol": {"top_k_ties": "inclusive_position", "interval_level": 0.8},
  "variants": ["baseline", "challenger"],
  "cohorts": {"extreme_rookie": "rookies.csv"}, "outcomes": "outcomes.csv",
  "inspected_seasons": [2030],
  "comparison_sets": [{
    "id": "fictional-fold", "season": 2031, "timing": "preseason", "evidence": "real",
    "population": "archived", "validation": "reserved", "groups": "groups.csv",
    "runs": {"baseline": "registry/fold-base", "challenger": "registry/fold-challenger"}
  }],
  "source_ablations": {
    "fictional-fold": {"base_rounds": "base-rounds.csv", "added_rounds": "added-rounds.csv"}
  },
  "adoption": {"incumbent": "baseline", "challenger": "challenger", "timing": "preseason",
    "evidence": "real", "population": "archived", "min_reserved_seasons": 1, "min_points_gain": 10}
}
```

Run `fantasygolf backtest --manifest demo/comparison.json --output-dir demo/registry --report demo/report --offline`.
Each registration supplies `manifest.json` and hashed outputs, including `forecasts.csv` for
season forecasts and optional `event_forecasts.csv` for event forecasts. Use null for an
unavailable run. Groups contain `group,player_id`. Cohorts contain `season,player_id`, with
`all` implicit. The outcome ledger requires `season`, `event_id`, `player_id`, `outcome_date`
(ISO `YYYY-MM-DD`), `entered`, `made_cut`, `finish` and `points`, with one row per season,
event and player. Include optional `official_usd` where known for matched payout errors.

Runs in a comparison set share a comparison key, scope and decision cutoff. For explicit
`target_season` runs, the cutoff must carry a UTC offset and is compared as an instant. Legacy
runs use date-only cutoffs. For a reserved set, the cutoff's calendar date in its stated offset
must be strictly before the first scoped event date.

Coverage treats an event as complete as soon as it has a dated row. Supply all results for
the full field together, and include rows for forecast non-starters with `entered=false`,
`made_cut=false`, a blank `finish` and zero `points`. Withhold incomplete events by omitting
their rows or leaving every `outcome_date` blank. Event targets match event/player keys across
methods that forecast that target. Season points use the supplied KFGL-weighted event points
and wait for every scoped event. Picks within each cohort use the common legal candidates in
each group. `event_coverage.csv` lists pending events, and `common_set.csv` explains unavailable
candidates. Season summaries and paired standard errors use complete group totals, one block
per season. Timing, form evidence, population and validation define separate strata.

`payout_errors.csv` scores event MAE and RMSE from explicit `expected_official_usd` forecasts
against dated `official_usd` results. `interval_coverage.csv` measures how often realized season
points fall within forecast bounds at the optional `protocol.interval_level` (a fraction between
zero and one). Season bounds become eligible once every scoped event has dated results.
Each metric matches keys across methods that support it before applying the cohort filter.
`support_n` counts usable forecast rows before matching, and `n` counts scored rows. Both files
give reasons for unsupported rows, including unavailable variants. Legacy bounds without a
registered level still contribute to the empirical `points` coverage metric in `scores.csv`.

Register a reserved-only trial with a header-only ledger. Its events start pending and contribute
no scored picks or adoption evidence. `trial.json` pins the definition and registered inputs.
Later dated outcomes can be appended without fitting. The registration documents what the local
ledger contained and relies on the declared inspection history.
`adoption.json` records the criteria, complete paired inspected and reserved seasons, reserved
points gain and eligibility. A losing or inconclusive challenger still yields a decision record.
Changing the production default requires a documented ruling based on those criteria.

Optional `source_ablations` map comparison set IDs to a base history and a file of added rounds.
Both CSVs are hashed in `trial.json` and use `player_id`, `resolved`, `circuit`, `round_date`,
`score` and `state`. Usable scores require verified links and the `observed` state. Provide
`event_id` and `round` to deduplicate verified rounds. Restrict both CSVs to the same training
window as the registered round models. The loader only enforces the end cutoff, keeping rounds
strictly before the registered cutoff's local calendar date. Trim earlier rounds to match the
training start so the audit describes the fitted population. `source_players.csv` and
`source_cohorts.csv` count rounds and players gaining usable evidence. `source_circuits.csv`
records shared-player counts and transfer uncertainty, including weak overlap. For a
preregistered extreme-rookie cohort, read its calibration in `reliability.csv`. The source
tables describe input evidence, while historical metrics and adoption score the frozen forecasts.

An optional `sensitivity` object names an existing `comparison_set`, `simulator` (`plackett-luce-v1`),
`seed`, `draws`, `no_start_weight`, `choice_weights` (`player_id,event_id,weight`) and `strengths`
(`player_id,strength`). Each base `events` entry supplies `event_id`, `week`, `capacity`,
`purse_usd`, `rules` and `paid_schedule`.
Its `scenarios` include `"base": {}` and can override an event's `week` or `purse_usd` by event ID.
Both CSV inputs are hashed in `trial.json`. `sensitivity_draws.csv` records simulated starts and
payouts on aligned draw IDs. `sensitivity_picks.csv` compares each scenario's legal picks with
holding the base picks. Historical scores and adoption use realized outcomes only.

## Backtest evaluation (`fantasygolf.research_evaluation`)

A backtest scores frozen forecasts against what happened, on matched comparison sets, with the
season as the unit of variation. `evaluate` is a pure function of its frames; `fantasygolf
backtest` (without `--reference`) feeds it the registered runs through `research.evaluate_runs`.

### Public interface

| name | does |
|---|---|
| `evaluate(forecasts, outcomes, groups, *, protocol: dict) -> EvaluationReport` | Scores the forecasts' probabilities and season points and every method's pick per group; ValueError on an unknown tie rule, kind or probability outside [0, 1], forecasts declaring another tie rule, or methods of one timing, evidence and season under different `comparison_key`s. |
| `EvaluationReport` | dataclass: `protocol`, `scores`, `probabilities`, `reliability`, `decisions`, `common_set`, `summary`, `pairs` (below). |

### Inputs

- `forecasts`: one row per `method`, `timing`, `evidence`, `season`, `event_id`, `player_id`,
  with `comparison_key`; `kind` is `learned` (default) or `uniform_rank`. A season row (no
  `event_id`) has `expected_points` and optionally `points_lo`, `points_hi`; an event row has
  `p_entry`, `p_cut`, `p_win`, `p_top5`, `p_top10`. A missing value or column is unsupported and
  never scored; 0 is a forecast and is scored. An optional `top_k_ties` declares the rule the
  method's top-k probabilities target.
- `outcomes`: one row per `season`, `event_id`, `player_id`: `entered`, `made_cut`, `finish`
  (tied players share the tie's best position; missing when he did not finish) and `points`. A
  player's realized season value is the sum of his `points` over the season's events, 0 when he
  has none. Seasons and events without outcome rows are not scored.
- `groups`: `season`, `evidence`, `group`, `player_id`: the entry form of that label. A
  candidate listed twice is one candidate; rows without a `player_id` are ignored.

### Protocol and top-k targets

`protocol["top_k_ties"]` is required: `inclusive_position` or `fractional_slot`. Win is top 1.
Inclusive: the top-k label is 1 when `finish <= k`. Fractional: the `t` players tied at `finish`
share the slots of the top k they occupy, label = min(max(k - finish + 1, 0), t) / t (three tied
for 4th each get 2/3 of a top-5). Entry and cut labels are `entered` and `made_cut`. A player
forecast at an event with outcomes but without his own row did not enter.

### Rules

- Uniform rank: a `uniform_rank` method's event rows declare each event's field; each of its n
  distinct entrants gets p_win = 1/n, p_top5 = min(5, n)/n, p_top10 = min(10, n)/n. Its p_entry
  and p_cut are unsupported: ranking uniformly within a declared field is conditional on that
  field, not a participation model.
- Labels: rows with different `timing` or `evidence` are never pooled; every table keys on both.
  `preseason` is made at the draft cutoff, `diagnostic` conditional on hindsight; `real` scores
  the season's actual entry form, `proxy` another one.
- Common set: in each timing, evidence and season, the methods with season rows are compared on
  group candidates with finite forecasts from every method, including methods with only missing
  forecasts. Each excluded candidate is listed with the methods that lack a finite forecast.
- Decision: per method and group, the kept candidate with the highest `expected_points`, equal
  forecasts to the lower `player_id`; `points` is his realized season value, `best` the highest
  among the kept candidates and `regret` = best - points. On one common set `best` is shared, so
  a regret difference is minus the points difference.
- Season blocks: a method's season total sums its decisions of the season. Means and standard
  errors are over season totals: se = sample standard deviation (ddof 1) / sqrt(seasons), NaN
  for one season. Groups and candidates are never units: twenty picks of one season are one
  draw, so a few seasons give wide errors whatever the candidate count.

### Report

- `scores`: `method`, `kind`, `timing`, `evidence`, `target`, `metric`, `value`, `n`, `status`.
  Probability targets have `brier` (mean (p - y)^2) and `log_loss` (mean -(y ln p + (1 - y)
  ln(1 - p)), infinite for a 0 or 1 that missed); `points` has `mae`, `rmse` (the season rows of
  the common set's included candidates against the realized value) and `coverage` (share of those
  rows with an interval holding it), so every method's points metrics and `n` cover the same
  players; a forecast of a player in no group is not scored. With no value `status` is
  `unsupported`, `value` NaN and `n` 0.
- `probabilities`: every scored probability with its `forecast` and `label`.
- `reliability`: per method, labels and target, the forecasts binned by tenths (`bin_low` 0.0 to
  0.9, 1.0 in the top bin): `n`, `forecast_mean`, `label_mean`.
- `decisions`: `method`, `timing`, `evidence`, `season`, `group`, `player_id`, `points`, `best`,
  `regret`, `candidates` (kept).
- `common_set`: `timing`, `evidence`, `season`, `group`, `player_id`, `included`, `reason`.
- `summary`: per method and labels, `seasons`, `points_mean`, `points_se`, `regret_mean`,
  `regret_se`.
- `pairs`: per labels and ordered pair `method` != `versus`, their common `seasons`,
  `points_diff_mean`, `points_diff_se`, `regret_diff_mean` and `regret_diff_se` of the paired
  season-total differences.
- `cohort_scores.csv` gives season-point MAE, RMSE and sample counts on the common candidates
  whenever a scored share-method run supplies membership. The overlapping groups are defined
  before outcomes. Limited history means fewer than two ranked seasons. Feeder means recent
  feeder or known graduate evidence. Extreme input means prior share of at least 500 bps or age
  below 20 or at least 50. For extreme inputs, `overprediction` averages the positive part of
  forecast minus realized points, counting undershoots as zero. Empty cohorts have status
  `unsupported`, count zero and a blank value.

### `fantasygolf backtest`

`research.evaluate_runs` runs every spec of `--manifest` as `run` does (registering or
replaying), then builds the frames from the registry and each run's input root:

- forecasts: the run's `forecasts.csv` as season rows, `kind` `learned`, with the run's `method`,
  `season`, `timing`, `evidence` and `comparison_key`. Registered runs carry no event rows, so
  every probability target is reported `unsupported`.
- The outcomes use payouts from the explicitly requested scope when every edition passes
  payout coverage. Duplicate edition keys are refused at registration. `points` is KFGL
  money multiplied by the scope weight. DNS and `CUT`, `MC` and `MISSED CUT` earn zero points.
  Starter-based outcomes require `field_complete` even when `payout_complete` is true.
  `entered` excludes DNS, and both `finish` and `made_cut` use numbered positions.
- groups: the input root's entry form, resolved candidates only, under the run's `evidence`.

A run with incomplete scope payouts is listed with `scored: false` and contributes no evaluation
rows or samples. `coverage.csv` includes the event audit and its reason for every requested
edition, keyed by run ID and event ID. If all runs are unscored, the metric tables contain just
their headers and `season_blocks` is empty. The command refuses (exit 1) two scored runs of one
method, season and labels. Scored runs in one season must share scope events, weights and
every outcome keyed by edition and player, regardless of input snapshot or evidence label.
Runs under the same evidence label must also share the entry form. The command writes CSV tables
and `evaluation.json` (`protocol`, `runs`: each run's `run_id`,
`method`, `cutoff`, `season`, `timing`, `evidence`, `comparison_key`, `status`, `events`,
`events_with_outcomes` and `scored`; `season_blocks`: the seasons decided per timing and evidence)
to `--report` (default `reports/backtest`). The protocol is `inclusive_position`.

For a local expanding-window comparison, give the incumbent, pooled, boosted and blend runs
the same decision cutoff, candidate form, event scope, purse assumptions, weights and evidence
labels in each season. Run `fantasygolf backtest --offline` with the comparison manifest and
private output directories. Review the registered fit evidence (`pooled-evidence.json`,
`boosted-evidence.json`, `blend-evidence.json`), `coverage.csv` for missing payouts,
`common_set.csv` for exclusions and `cohort_scores.csv` for rookie and extreme-input support.
Use `pairs.csv` for season-block uncertainty and `scores.csv` for error and calibration support.

`research_inputs.load_inputs` supplies neither `rounds` nor `round_skill`, so use the registry
above for the baseline-only comparison and run the added-rounds comparison in Python.

1. For each frozen decision, build the panel with `baseline_features.build_features`, using
   `mode="complete-coverage"` and the same decision cutoff and target season. Normalize the
   base and genuinely new rounds to the Circuit transfer and Round skill schema. Use an empty
   frame with that schema if there are no base rounds. Preserve `InputBundle.inventory` and
   record the round source hashes privately. Apply each feature fold's round-date and source
   availability cutoffs from Pooled earnings shares before calling
   `circuit_transfer.audit_added_inputs(base_rounds, new_rounds, fit_before=fit_day)`, where
   `fit_day` is the fold's cutoff date. The audit summarizes the supplied rows.
2. To repeat the comparison as a whole graduating-class holdout, freeze the resolved class IDs
   from evidence available at the decision, such as the target panel's `known_graduate` rows.
   Remove all their round observations by `player_id` from both variants before any transfer or
   skill fit, including fits for earlier feature folds. In a copy of `FeatureBundle.labels`, set
   their earlier `share_bps` to missing. Keep their candidate and prediction rows in both variants.
3. For each variant, use `dataclasses.replace` on the `InputBundle` with a copy of its `features`
   mapping plus `rounds` (base or base plus additions). The share methods call
   `circuit_transfer.fit_transfer` and `round_skill.fit_round_skill` on eligible rounds for
   each feature fold. To supply estimates yourself, call those functions in that order on the
   same eligible fold rows and add `round_skill` instead, using the latest player posterior
   with drift through the decision and the dated schema above. Call `baseline_models.forecast`
   with the panel and each variant's bundle, holding the method, `fit_before`, seed and
   `ForecastScope` fixed.
4. Feed both `ForecastBundle.players` tables to `research_evaluation.evaluate` as season rows
   with distinct `method` labels for the variants and the same `timing`, `evidence` and
   `comparison_key` per season. Use `protocol={"top_k_ties": "inclusive_position"}` and the same
   groups and weighted outcomes. Pass the diagnostics' `evaluation_cohorts` as a `cohorts` frame
   with `timing`, `evidence`, `season`, `cohort` and `player_id`. Use
   `baseline_features.event_coverage` to check the frozen scope's payouts. Score only folds with
   complete payouts and eligible added evidence. Retain missing forecasts so `common_set` records
   their exclusions. If the added snapshots were unavailable at every historical cutoff, report
   no historical accuracy support. At a later decision, compare forecast support and expected
   points. Score accuracy once eligible outcomes are available.

### Local reproduction

1. Prepare an offline input snapshot and record its inventory. For each fold, use the real
   form dated to the draft when available. Explicitly label substitute forms `proxy` and
   inventory the listed, resolved and unresolved candidates by form and group.
2. Audit historical editions separately with `baseline_features.event_coverage`. Check both
   coverage flags and record each repair candidate's disposition. Compare eligible KFGL point
   outcomes on matched season, edition and player keys before comparing forecasts or picks.
   Check unmatched keys on both sides and reconcile eligible totals by edition and season. Keep
   the outcome, forecast and pick comparisons separate in the local ledger.
3. For each fold, compare the first training season, training and prediction panel membership,
   earlier history coverage, feeder-tour inclusion and date cutoffs against the frozen run. Hold
   the estimator, settings and seed fixed. Run the reference training and prediction panels
   together, then swap in the repaired training panel with the reference prediction panel and
   swap in the repaired prediction panel with the reference training panel. Compare both controls
   on common prediction keys and record membership changes separately.
4. Reproduce event forecasts using the original prior-season purse assumptions and league weights
   by edition, with complete historical fields for fitting and for any historical-field control.
   Check the weighted budget. Run `backtest --offline --reference` against read-only frozen
   reports and write the forecast and pick ledger to a separate directory. Record the explanation
   or outstanding gap for each discrepancy, including candidate differences. Keep the inputs and
   detailed ledgers local. Building a new portable archive profile is tracked in #88.
5. Run `backtest --offline` with a separate evaluation registry and review `coverage.csv`
   before comparing scores. Use fresh run IDs when input files, scope or model change. Repeat
   each command on unchanged inputs and compare report bytes, including those of the ledger.

### Frozen folds and evidence limits

- Each run is scored on its forecast season and fits on earlier seasons (Baseline models, Fit
  cutoffs and folds). A list of runs for consecutive seasons is an expanding-window backtest
  whose folds were frozen when they registered.
- A season whose payouts are in the input root registers `exploratory`, so a backtest is a trial
  on inspected seasons, not prospective validation. A `prospective` run's input root lacks its
  season's outcomes, so it is listed unscored.
- Only seasons with an actual entry form can be `real`; the rest are proxies. The number of
  seasons in `summary` and `season_blocks` bounds every claim: with two or three real seasons a
  standard error is a rough guide and a pair's sign is not established.

### Rulings

- The evaluation is the default mode of `backtest`; `--reference` selects the reproduction
  ledger, so one command does not run every spec twice.
- The protocol of the registered runs is `inclusive_position`, the convention of the frozen
  benchmarks (`T1` wins, `pos <= 5`); none of them forecasts a top-k probability yet.
- Methods are compared per timing, evidence and season, so a method missing one season drops out
  of that season only; `pairs` use the seasons both methods have.
- Seasons and events without outcome rows are skipped rather than scored as zeros, and a
  candidate without an outcome row in a scored season realized 0.

## Matched payout and interval metrics (`fantasygolf.comparison_metrics`)

`evaluate_comparison_metrics(forecasts, outcomes, *, interval_level, timing, population,
players=None)` reads one registered comparison set and one eligible cohort. `players=None`
includes all players in the supplied frames. For #49, the caller supplies the scoped outcome
ledger, filters season forecasts to eligible entry-form candidates, withholds season forecasts
while any scoped event is pending, and attaches comparison and cohort labels to the returned
tables. Event forecasts can still score against the outcomes available so far.

Forecasts use `method`, `season`, `event_id` and `player_id` as their key. A null `event_id`
identifies a season forecast, and a row with only `method` can declare a missing run. Outcomes
have one row per `season`, `event_id` and `player_id`. The helper rejects duplicate keys, mixed
seasons and mixed declared comparison sets. For each metric, it intersects the keys of every
method with usable forecasts before filtering to the cohort and usable outcomes. A method
without usable forecasts stays visible and leaves the other methods' shared keys intact. If
only one method supports a metric, its score is an unpaired result.

- `payout_errors` reports `mae` and `rmse` in dollars for finite `expected_official_usd`
  forecasts against finite, separately sourced `official_usd` outcomes. Official money here
  consists of position payouts and missed-cut payments. Bonuses and league weights are excluded.
  An explicit zero can score. Both the forecast and the outcome must be known for that key.
- `interval_coverage` reports the fraction of weighted season `points` totals within finite,
  ordered `points_lo` and `points_hi` bounds, including both endpoints. Supply a sourced
  `interval_level` strictly between 0 and 1, or `None` when the level is unknown. A row with a
  declared level must match it. Legacy bounds without a row-level declaration can participate
  when the caller establishes their level. In a nonempty completed points ledger, a player
  without a result realizes zero. A missing or nonfinite points value on any of their results
  leaves their total unknown. Season point MAE and RMSE remain in the existing evaluator.

Both tables carry `timing`, `population`, the number of usable forecast keys per method before
matching (`support_n`), and the number actually scored (`n`). An empty score has `status`
`unsupported`, `n` zero, a blank `value` and a `reason` distinguishing unavailable forecasts
or levels, disjoint support, an empty eligible intersection and unusable outcomes. The score
counts describe the matched sample and can differ between the two tables.

For #49, use an explicit forecast with known official-purse semantics, or derive
`expected_official_usd` from matching registered PL or round-score draws whose settlement follows
the purse-only `official_usd` convention. Average over the complete draw population for the
event and player under the registered scope and mode. Draw rows describe starts, so use zero for
an omitted start only when coverage and the simulated field establish a known non-start in that
draw. Leave the expectation blank if any required draw or its official settlement is unknown or
unsupported. A draw can have known official dollars even when its weighted points are
unavailable. Legacy `event-base-v1` fits KFGL-eligible money and emits `expected_points`. Those
points and the conditional share scaled by the purse do not establish an official-dollar
expectation. Existing registered files remain valid without the optional metric fields.

## League intake (`fantasygolf.league_intake`)

The league's own records (entry forms, roster states, dated swaps, playoff rosters, rules, prize
schedules, standings) hold participants' names, contact and payment details. The intake reads
them through an explicit allowlist, replaces every participant with a pseudonymous entrant id
and says, per season and artifact kind, what exists, what is missing and what did not reconcile,
so a historical evaluation knows which seasons support which analysis. docs/data-source.md
(League records) describes the manifest, the record shapes and the search ledger. The module
imports nothing local beyond `fantasygolf.entry_form`.

### Public interface

| function | does |
|---|---|
| `intake_league(input_manifest: Path, *, output_root: Path) -> LeagueBundle` | Reads the records the manifest lists, without writing beside them, and writes the bundle to `output_root`. Raises `ValueError` before anything is written for a malformed manifest, an unknown artifact or record key, a mapping field outside the artifact's allowlist, a record or season listed twice, an `output_root` equal to or inside the manifest's directory (resolved, so `..` cannot hide it), a private root equal to or inside `output_root`, a record inside `output_root`, or a malformed `entrants.csv`. |
| `python -m fantasygolf.league_intake --manifest PATH --output-root PATH` | The same, printing per-season availability counts only. |

`LeagueBundle` is a frozen dataclass; every table has its columns even with no rows:

| field | columns |
|---|---|
| `tables` | artifact -> DataFrame for every kind but `standings`: `entry_form` (`season`, `version`, `group`, `entry_name`), `roster` and `playoff_roster` (`season`, `entrant_id`, `slot`, `player`), `action` (`season`, `entrant_id`, `slot`, `outgoing`, `incoming`, `effective_on`), `rules` (`season`, `rule`, `value`), `prizes` (`season`, `phase`, `place`, `amount`), each row with its provenance: `source` (the record's path as listed), `source_sha256`, `locator` (`row N`, the header being row 1, or `group G #K` for a form's K-th candidate in group G) and `source_date` |
| `coverage` | `season`, `artifact`, `availability`, `rows` (imported rows; missing, never 0, when `unavailable`), `records` (records listed), `detail`: one row per manifest season and artifact kind |
| `exceptions` | `season`, `artifact`, `source`, `locator`, `reason`: every record or row that did not import |
| `analyses` | `season`, `analysis`, `supported` (bool), `reason` |
| `inventory` | `path`, `sha256` of every listed file that exists, unreadable ones included |

The output root gets `tables/<artifact>.csv`, `coverage.csv`, `exceptions.csv`, `inventory.csv`
and `manifest.json` (`seasons`, `analyses`, `coverage`). Reruns over the same records and
mapping write identical files.

### Availability

| `availability` | meaning |
|---|---|
| `imported` | every listed record read and every row imported |
| `partial` | rows imported, but some rows or records became exceptions |
| `unresolved` | competing records: two entry forms for one season import no form rows, whichever is later dated; each is an exception |
| `unsupported` | the records cannot be read: a form `read_groups` rejects, a CSV record whose file is not `.csv`, not UTF-8, or lacks a mapped header, or a mapping that leaves a field out; and every `standings` record, which is hashed into the inventory and never imported |
| `unavailable` | no record is listed, or the listed file does not exist |

Row exceptions: a blank field; a slot that is not a group 1..20 as the form prints it (`7`,
`20*`); an action whose `effective_on` is not an ISO 8601 date (blank, `mid-June`), which is
never dated from its record or guessed, one exception per action; a prize amount that is not a
number; a second pick for one entrant's slot; and a regular-roster pick that is not in its slot's
group on the season's imported form. Playoff rosters are not checked against the form, since a
wildcard may bring in any player. `effective_on` keeps the source's text.

### Analyses

| `analysis` | supported when |
|---|---|
| `points_only` | always: scores fixed teams on public results and needs no league record |
| `sensitivity` | always: varies missing league evidence as stated assumptions |
| `roster_policy` | the season's `entry_form`, `roster` and `action` are all `imported` with rows |
| `prize_estimate` | the season's `prizes` and `roster` are both `imported` with rows |

An unsupported analysis names the kinds it lacks. Missing prize, tie or swap evidence stays
missing: nothing is filled from another season or a default.

### Pseudonymization

A record's `columns` maps a closed set of fields per artifact to the file's headers; only those
columns' cells are kept as each row is read, so any other column reaches no table, mapping,
exception or log. Each
`entrant` value becomes an `entrant_id`, `E` plus digits, from `<private_root>/entrants.csv`
(`entrant_id`, `name`): an existing row is honoured, names match by `name_key` (case, accents,
spacing and punctuation ignored), and a new person gets the next unused id, appended to the file;
an unchanged mapping is not rewritten. That file is the only output holding names. Its documented
home is `data/private/league/`, under `data/private/`, which git ignores. Exception reasons,
coverage details and printed output name sources by path and locator, never by a value from a
record. Two people with one name share one id; split them by hand in `entrants.csv`.

### Rulings

- `standings` are inventoried, not imported: the workbooks pair owner names with points and no
  allowlisted mapping exists, so their coverage is `unsupported` with a `detail`, not an
  exception.
- A record path may climb out of the manifest's directory (`../../manual/...`), so a local-only
  manifest under `data/private/league/` can list workbooks in place; the output root still may
  not lie in the manifest's directory or hold a record.

## Season simulation (`fantasygolf.season_simulation`)

A season draw plays every sampled start once: one joint field per draw
(`weekly_choice.sample_fields`), one persistent skill trajectory per player and draw
(`round_skill.draw_skill_paths`) and one coherent result per event and draw, settled through the
shared payout kernel (`event_scoring.settle_event`). The module allocates no fields and fits no
skill; it takes both as inputs. The calendar, field capacities (already applied in the fields),
purses and payout rules are explicit inputs, never inferred from outcomes. The functions are pure:
no I/O. Both simulators return `fantasygolf.event_draws.EventDraws`, also importable from either
simulator module. `research.SIMULATORS` lists both by their respective `ORDERING_VERSION`.

### Public interface

| name | does |
|---|---|
| `Cut(after_round, top)` | A "top N and ties" cut: after `after_round` rounds, the `top` lowest totals over those rounds and every entrant tied with the `top`-th make it. ValueError when either is below 1. |
| `EventSpec(...)` | One calendar event's explicit inputs, keyword only (below). ValueError on `rounds` below 1, a cut at or after the last round, a `withdrawal_rate` outside [0, 1] or a negative sd. |
| `finish_event(scores, event) -> DataFrame` | The event kernel on exact round scores: `scores` has `player_id`, `round` (1..`rounds`), `strokes`, and `team_id` at a team event. One row per entrant with the kernel columns (Draw schemas). ValueError on two scores for one player and round, or a round outside 1..`rounds`. |
| `simulate_season(fields, skill_paths, event_rules, *, seed: int, mode="preseason") -> EventDraws` | Plays and settles every start of every draw. `fields`: `sample_fields`' starts (`draw_id`, `week`, `event_id`, `player_id`), plus `team_id` on a team event's rows. `skill_paths`: `draw_skill_paths`' frame (`draw_id`, `player_id`, `date`, `skill`; other columns ignored). `event_rules`: `EventSpec`s in any order. |
| `EventDraws(results, coverage, mode, seed)` | The draws: the two frames below, the mode label and the seed. |
| `research.register_draws(draws, root, name) -> Path` | Registers draws under their identity (Registration). |

`simulate_season` raises ValueError on a start at an event without a spec, two specs for one
event, a start without a skill-path value at its event's date in its draw (unsupported formats
included), a player starting two events of one week in one draw, a team-event start without a
`team_id`, a repeated draw/event/player key, or a `mode` other than `preseason` and `actual_field`.

### Event inputs: `EventSpec`

| field | holds |
|---|---|
| `event_id`, `date` | the calendar event and the date (`YYYY-MM-DD`) whose skill-path value its entrants play at |
| `rules` | an `EventRules`: rule version, event class, weights, `format`, missed-cut rule |
| `paid_schedule` | the documented paid schedule in `settle_event`'s form; a team event's amounts are per partner |
| `purse_usd` | the advertised purse: reported, never used to scale a payment |
| `rounds`, `cut` | the number of rounds, and a `Cut` or None (no cut: every entrant who completes the rounds finishes) |
| `course_effect`, `course_sd`, `event_sd`, `round_sd` | strokes: the course's mean effect and the sds of the course, form and round shocks |
| `withdrawal_rate` | the probability that an entrant withdraws before completing the event |
| `format_version` | the competition format's version, copied onto every result row |

### Strokes and shared randomness

A round's strokes are whole: x rounded half up, where x is the sum of

- the skill: the player's skill-path value in the draw at the event's `date`, one trajectory per
  player and draw shared by every event he starts;
- `course_effect`;
- a course shock N(0, `course_sd`²), drawn once per draw and event and shared by every entrant
  and round;
- a form shock N(0, `event_sd`²), drawn once per draw, event and player and shared by his rounds;
- round noise N(0, `round_sd`²), one per round.

Withdrawal: one uniform per draw, event and player decides whether he withdraws (below
`withdrawal_rate`), a second how many rounds he completes, uniform on 0 .. `rounds` - 1; the
rounds after are never played.

Every number is drawn from a generator keyed by identity, never by row order: the seed and the
BLAKE2b hashes of (`course`, `draw_id`, `event_id`) or (`player`, `draw_id`, `event_id`,
`player_id`). The same seed returns the same frames; reordering `fields`, `skill_paths` or the
specs changes nothing; extra paths (a roster alternative's candidates who do not start) change
nothing; an entrant added to one event leaves every other player's strokes unchanged (the finishes
and money at that event may move, as its field changed). A player's scenario in a draw is
therefore the same in every request with the same seed, inputs and start, so picks, uncertainty
and policy comparisons join draws on (`seed`, `draw_id`, `event_id`, `player_id`).

### Cuts, ties and withdrawals: `finish_event`

- A player's rounds count from round 1 up to the first round without strokes.
- Cut: only entrants who completed `after_round` rounds are counted and ranked; the line is the
  `top`-th lowest of their totals through that round, and every entrant at or under it makes the
  cut. `cut_strokes` is that total for every entrant who completed the cut round (NaN otherwise,
  and at a no-cut event).
- `status`: `cut` (completed the cut round outside the line: his later rounds are never played,
  even when supplied, so a cut entrant who later withdraws is `cut`), `withdrawn` (stopped before
  the cut round, or made the cut and did not complete the rounds) or `finished`. A no-cut event
  keeps every entrant: those who complete the rounds finish.
- `position`: finishers only, 1 + the finishers with strictly fewer strokes, so ties share the
  best position; NaN otherwise. A withdrawn entrant never occupies a position.
- `order` is a consecutive ordinal per competition unit. Finishers are ordered by final strokes,
  then cut entrants by cut-round total. Equal scores within either group are ordered by the unit's
  ID as text. This keeps tied finishers consecutive without changing their shared position or
  payout. Withdrawn entrants have no order.
- `rounds_played` and `strokes` (over the rounds played, NaN for none).

### Teams

At a `team` event the unit is the team (`team_id`): its round score is the best ball, the lowest
of its partners' strokes in the round, each partner's strokes drawn under his own identity. The
team completes the rounds every partner completed, so a partner's withdrawal withdraws the team.
Partners share one score, status, order and position; the cut and ties count teams, and `settle_event`
pays each partner the documented per-partner amount once.

### Money

`finish_event` settles each event and draw with `settle_event`, passing `position` and `status`
(withdrawn entrants as unplaced finishers):

- a tie of n at position p pools the documented amounts of p .. p+n-1 and splits them evenly, and
  positions past the schedule pay 0;
- a cut entrant gets the missed-cut payment under the rule's eligibility. A withdrawn entrant
  receives zero purse money, including zero missed-cut payment;
- `official_usd` is purse money only (position or missed cut); a documented bonus is paid to an
  entrant, whatever his status, in `bonus_usd`, and never in `official_usd`, `eligible_usd` or
  `points`;
- `points` = `eligible_usd` x `weights[event_class]`; `available` and `reason` are
  `settle_event`'s (a paid missed cut without a documented rule is unavailable, say).

The paid total of an event and draw is therefore the documented amounts of the positions its
finishers occupy, plus a missed-cut payment per cut entrant, plus its entrants' bonuses, to the
cent; it may exceed `purse_usd` when the schedule pays more, as documented.

### Draw schemas

Both models return one `results` row per `fields` start, in input order, and carry the supplied
`seed` and `mode` on `EventDraws`. The common result columns are below.

| column | holds |
|---|---|
| `draw_id`, `event_id`, `player_id`, `week` | the start, with `week` present when supplied (required by the season simulator) |
| `status`, `order`, `position` | `status` is `finished`, `cut`, `withdrawn` or null for an unsupported format. `order` runs from 1 through the number of finishers and cuts, per competition unit. `position` is the best occupied order in a finisher's tie block and is null for cuts and withdrawals. |
| `official_usd`, `bonus_usd`, `eligible_usd`, `points`, `available`, `reason` | purse money, separate bonus payments, KFGL-eligible money, points and the kernel's availability and reason |
| `rule_version`, `mechanism_version`, `ordering_version` | settlement rules, the simulator's cut/tie/withdrawal mechanisms and its ordering algorithm, respectively |

Season results add `team_id` (NaN when absent), `skill`, `rounds_played` (float), `strokes`,
`cut_strokes` and the input `format_version`. Their `mechanism_version` is
`round-score-mechanisms-v1`, which identifies the score-based cut and ties, best-ball team handling
and withdrawal timing. Their `ordering_version` is `round-score-v1`. `finish_event` returns
`player_id` and the finish and settlement columns, including `order`.

`coverage` has one row per configured event, sorted by `event_id`, with `event_id`, `format`,
`disposition` (`simulated` or `unsupported_format`) and `reason` (empty for `simulated`). It
includes events with zero starts. `simulated` indicates format support. Settlement availability
is reported per result row. Unsupported events keep every start with `available=False`, missing
status, ranks, scores and money, and a reason naming the format. Season supports individual and
team stroke play. PL supports individual stroke play.

### Modes

`mode` labels the fields' provenance for both simulators. Both default to `preseason` for sampled
fields based on information known at the decision. Use `actual_field` for diagnostics on a
realized field. The label leaves simulation numbers unchanged. Other values raise ValueError.

### Registration (`research.register_draws`)

`register_draws(draws, root, name)` writes `root/<name>/` (`name` as a `run_id`): `draws.csv`, the
results with a leading `seed` column sorted by the identity `DRAW_KEY` (`seed`, `draw_id`,
`event_id`, `player_id`), `coverage.csv`, and `manifest.json`. The manifest records `name`, `mode`,
`seed`, `key`, `rule_versions`, `mechanism_versions`, `ordering_versions`, `format_versions` when
applicable, and `outputs` (file name to SHA-256 digest). Registering the same draws again rewrites
nothing. Other draws under a registered name raise ValueError.

### Simulator limits

- Fields: positions rank the starts in `fields` only. A field of league candidates ranks them
  among themselves; real positions need every entrant of the event in `fields`.
- No team pairing for preseason fields: `sample_fields` writes no `team_id`, and the simulator never
  invents pairs, so a team event needs the caller to pair partners. Team rounds are best ball
  throughout; alternate-shot (foursomes) rounds are not modeled separately.
- Withdrawal timing: uniform over the rounds completed, independent of score, skill and the cut;
  a withdrawal before round 1 keeps its start (unpaid, unranked) rather than handing the spot to
  an alternate. There are no disqualifications.
- One cut per event: no second cut (made cut, did not finish) and no playoff, so a tie for first
  shares position 1 and pools the first two amounts instead of paying a playoff winner.
- Unsupported formats (match play and any other non-stroke format) carry the
  `unsupported_format` disposition instead of a result.
- Skill is constant within an event (the form shock is the event-level deviation) and the course
  effect is the same for every player: no per-player course fit.
- Cost: `settle_event` runs once per draw and event (about 2 ms), so a run costs about 2 ms x
  draws x events on top of the draws themselves.

### Rulings

- Team score: best ball, each partner's rounds drawn under his own identity, the team withdrawn
  with its first partner to withdraw.
- Withdrawal timing is uniform on 0 .. `rounds` - 1 completed rounds.
- Strokes round half up (`floor(x + 0.5)`).
- A documented bonus is paid to an entrant whatever his status, withdrawn included.
- A team-event start without a `team_id` raises ValueError rather than being paired or dropped.
- `results.rounds_played` is a float so that unsupported events (NaN) keep one dtype.

## Weekly choice (`fantasygolf.weekly_choice`)

A player plays at most one event a week, and a week he skips is a choice too. The module fits that
weekly choice over his possible events plus no start, turns it into one probability vector per
player and week, samples joint fields that respect weekly exclusivity, field capacities and
conditional qualification routes, and compares the learned participation with the base and capped
benchmarks under one conditional performance forecast. It imports `baseline_models.cap_week` and
`research_evaluation.evaluate` and otherwise only numpy and pandas.

### Public interface

| name | does |
|---|---|
| `NO_START` | `"NO_START"`: the `event_id` of the no-start outcome in every probability frame. |
| `fit_choice(history, *, fit_before: str) -> ChoiceModel` | Fits the model below on the `history` rows whose `week` is strictly before `fit_before`. ValueError on an event class outside `major`, `signature`, `regular` or a player-week with two starts. |
| `predict_choices(model, candidates, evidence) -> DataFrame` | One row per `candidates` row (`player_id`, `week`, `event_id`, `event_class`) plus one `NO_START` row per player and week: `player_id`, `week` (as given), `event_id`, `probability`; each player-week sums to one. `evidence` is `player_id`, `event_id`, `status` (as `access/<cutoff>.csv`); a missing row is unknown access. |
| `sample_fields(probabilities, capacities, *, seed: int, draws: int) -> DataFrame` | The starts of every draw: `draw_id` (0 to `draws - 1`), `week`, `event_id`, `player_id`, at most one row per draw, week and player and at most `capacity` players per event (`capacities`: `event_id`, `capacity`; an event without a row is uncapped). Same seed, same frame. |
| `compare_participation(base, learned, performance, outcomes, groups, cohorts, *, season: int) -> ParticipationReport` | Scores the `base`, `capped` and `learned` variants (below); ValueError on a participation row without a `performance` row. |

`ChoiceModel` holds `fit_before`, `intercept`, `classes` and `statuses` (name -> effect),
`players` (player_id -> pooled effect) and `player_weeks` (the training player-weeks).
`ParticipationReport` holds `forecasts`, `count_calibration` and `evaluation` (an
`EvaluationReport`).

### Model

A multinomial logit per player-week. No start has utility 0; a possible event `e` of player `j`
has `u = intercept + class(e) + status(j, e) + player(j)`, and its probability is `exp(u) / (1 +
sum of exp(u) over his open events)`, no start taking `1 / (1 + ...)`. Adding an event to a week
draws probability from no start and from the week's other events alike, so a week with a major
and its opposite field has a higher start probability than a week with one event.

- `class`: `major`, `signature` or `regular`, each a deviation from the intercept, so a class
  without training rows gets the intercept.
- `status`: the access status known at the decision, `listed`, `alternate` or `possible`; no row
  and any other status (`started` included) are unknown access with effect 0.
- `player`: the partial pooling. Every player effect has the prior N(0, 1): a short history is
  pulled toward the population, a long one is believed, and a player without history gets 0,
  the population's choice. With the test fixture, one start in one week moves a player's effect
  to 0.40, while 11 starts in 12 weeks give 1.31.

Registered fits use each prior season's preseason cohort at audited events whose fields closed
before the decision date. A dated week with an incomplete field is omitted so absence can label
no start. A player-week with two starts is omitted in full. Historical access status is unknown.
Forecasts map frozen fields and routes through the player crosswalk, which includes canonical
PGA Tour IDs resolved from the draft form. Ambiguous IDs and conflicts between a listing and an
exclusion stay unknown. General availability notices are informational.
Documented event exclusions zero the corresponding choice. The weekly fit groups opposite-field
events with regular events and shares conditional earnings with `event-base-v1`.

The fit is the posterior mode (MAP) under the priors below: Newton's method with step halving on
the log posterior, which is concave. A week holds one player, so the player block of the Hessian
is diagonal and each step solves only the seven global effects through their Schur complement.
It stops when no parameter moves by more than `TOL` or after `MAX_ITER` steps.

| constant | default | role |
|---|---|---|
| `PRIOR_SD["player"]` | 1.0 logit | the pooling: a player's start propensity around the population |
| `PRIOR_SD["class"]` | 1.0 logit | a class around the intercept |
| `PRIOR_SD["status"]` | 1.0 logit | a status around unknown access |
| `PRIOR_SD["intercept"]` | 10.0 logit | nearly free |
| `MAX_ITER` | 100 | Newton steps |
| `TOL` | 1e-10 | largest parameter change counted as converged |

### Fit and cutoff

- `history` has one row per player, week (`YYYY-MM-DD`, the Monday of the Monday-Sunday week) and
  event he could have played (his choice set), with `event_class`, `status` (optional) and
  `started`. A player-week without a start is a no start.
- Only rows with `week` strictly before `fit_before` are read, before anything else is derived,
  so a row on or after the cutoff changes nothing.
- An `excluded` row is no choice and leaves the choice set (unless he started there anyway); a
  player-week left without rows says nothing and drops out.

### Access evidence

Only an `excluded` row sets an event's probability to exactly 0, and only for that player at that
event: its weight is removed and the rest of his week renormalizes. Missing tour membership,
absence from a published field, a `possible` route and an `alternate` (an unconfirmed commitment)
never do, so a major keeps a positive probability for a player the evidence does not exclude.

### Field sampler

`sample_fields` walks the weeks in date order, every draw at once:

1. Routes: a row with a `route_event` is open only in a draw where its player started
   `route_event` in an earlier week and that start earned the route. One uniform per draw, player
   and route event is the simulated result; it earns a row's route when below the row's
   `p_route` (missing: 1), so two rows routed through one start share the result. A route event
   in the same or a later week is not decided yet and never opens the row. A closed row's weight
   is 0 in that draw.
2. Choice: each player-week draws one row from its open weights and its no-start weight (the
   `NO_START` row's probability, or 1 minus the event rows' sum when there is none), renormalized.
   A row's `probability` is therefore his choice given that its route is open.
3. Capacity: when more players choose a capped event than it has room for, a random priority per
   draw seats as many as fit, so who gets the slots varies between draws, never by player order.
   The event is then full in that draw, and the players it turned away choose again from their
   other open options, no start included, until no event is oversubscribed.

The frame holds starts only; a player-week without a row did not start. Without capacities or
routes each player-week is one draw from its vector, so a row's sampled share approaches its
probability. With them the sampled marginals differ from the predicted probabilities, and by
design: a full field seats fewer players than chose it and pushes the rest to their opposite
field or to no start (the capped event's share falls, the others' rise), and a routed row's
sampled share is its probability times the share of draws that opened the route (P(start at the
route event earlier) x `p_route`). Players are otherwise independent within a draw.

### Variant comparison

`compare_participation` holds the conditional performance, the rules and the comparison set fixed
and changes only participation:

- `base`: event-base-v1's marginal starts (`player_id`, `week`, `event_id`, `p_start`), events
  independent, so a week may sum above one.
- `capped`: `base` through `cap_week` (Baseline models), the opportunity-capped-v1 rule. It
  keeps the reference `opportunity.py` rescaling of marginal starts as a benchmark only: the
  rescaled probabilities say nothing about which event a player chose and carry no dated
  commitment evidence (The capped benchmark's limits).
- `learned`: `predict_choices`' frame; an event row's `probability` is its `p_start`, its
  `NO_START` rows are no start and never appear in the report.

The report:

- `forecasts`: one row per `method`, `player_id`, `week` and `event_id`: `season`, `p_start`,
  `points_if_started` (the `performance` frame's), `expected_points` = p_start x
  points_if_started, and `comparison_key`: a SHA-256 of the season, the performance events,
  the season's entry-form groups (`evidence`, `group`, `player_id`) and the conditional
  performance. The participation frames are never in it, so the three variants of a report share
  one key and a change of payout or groups changes it.
- `count_calibration`: one row per `method` and `cohort` (the `cohorts` frame's `player_id`,
  `cohort`; a player may sit in several): `players` (members with forecasts), `expected_starts`
  (their summed `p_start`) and `realized_starts` (their `outcomes` rows of the season with
  `entered`; a DNS is no start).
- `evaluation`: `evaluate` on each method's season rows (a player's `expected_points` summed over
  events) and event rows (`p_entry` = `p_start`, so the evaluator's Brier score, log loss and
  reliability measure participation), `timing` `preseason`, once per `evidence` label of the
  season's groups (`real` when there are none), under `inclusive_position`. Its `decisions`,
  `common_set` and `pairs` are the group picks and the paired season-total differences of the
  variants.

### Rulings

- `NO_START` is the string `"NO_START"`; `sample_fields` writes no `NO_START` rows.
- Status is an effect in the learned model, not a filter: `listed` raises a start's odds and
  `possible` may lower them, but only `excluded` removes an event.
- A player turned away by a full field chooses again rather than defaulting to no start, and
  seating within an oversubscribed field is a uniform random priority: the sampler has no
  ranking of alternates.
- Two rows routed through one start share its simulated result; `p_route` defaults to 1.
- The evaluation's season rows are `preseason`, the participation forecasts being made at the
  cutoff; the `capped` rule is `cap_week` itself, imported rather than restated.

## Fixed-team replay (`fantasygolf.league_replay`)

A fixed-team replay scores a frozen team (a registered run's picks, or an anonymous roster) under
an explicit, versioned rule set, and checks it against observed league totals without fitting
the replay to them. Missing evidence gives coverage gaps and bounds, never invented totals or
ranks. The functions are pure; `fantasygolf backtest` runs them on registered runs.

### Public interface

| name | does |
|---|---|
| `ReplayRules(version, basis, calendar, weights, missed_cut=None)` | A rule set: `basis` `historical` or `harmonized` (anything else raises ValueError), `calendar` event_id -> (phase `regular` \| `playoff`, event_class), `weights` KFGL points per eligible dollar by class (finite, >= 0; every calendar class needs one), `missed_cut` as `EventRules`. |
| `FixedTeam(team_id, evidence, slots)` | An anonymous `team_id`, its `evidence` label (`real` \| `proxy`) and `slots` (slot -> player_id, or `None` for an unfilled required slot). |
| `ReplayCoverage(opponents=None, field_size=None, payout_gaps=None)` | The opponent totals and field size for ranking. When supplied, `payout_gaps` maps editions that failed the payout audit to their reasons. The other calendar editions passed the audit. |
| `replay_fixed_team(team, event_outcomes, *, rules, coverage) -> ReplayResult` | The team's points per phase, coverage per calendar event and, when justified, its rank. |
| `compare_replays(results) -> DataFrame` | Per phase and ordered pair of teams with the same `evidence`, `basis`, `rule_version` and `scope`: `team_id`, `versus`, `evidence`, `basis`, `rule_version`, `phase`, `diff` (points - versus points). |
| `reconcile_envelope(result, observed: ObservedEnvelope) -> Reconciliation` | Checks a replay against an observed phase total and names every exception. |
| `replay_runs(manifest, output_dir, report, *, offline)` | The `fixed_team_replay` analysis of `fantasygolf backtest` (below). |

### Scoring: `replay_fixed_team`

- `event_outcomes`: `event_id`, `player_id`, `kind` (`position` | `missed_cut` | `bonus`),
  `official_usd` (NaN: unknown).
- The same slots play both phases. A slot earns its player's eligible money at each calendar
  event x the weight of the event's class, into the event's phase. Bonuses and events off the
  calendar earn nothing; missed-cut money is eligible, ineligible, or (no rule, `None`) unknown
  when paid. A rostered player absent from a complete board earned zero there. Without a payout
  audit, direct replays infer that an edition with outcome rows has a board.
- `ReplayResult`: `team_id`, `evidence`, `basis`, `rule_version`, `scope` (always `weighted`:
  the weighted league total over the calendar), `totals` (one row per calendar phase: `phase`,
  `points`, `points_lo`, `points_hi`, `complete`, `rank`, `rank_reason`), `coverage` (one row per
  calendar event: `phase`, `event_id`, `available`, `reason`), `slots` (`slot`, `player_id`,
  `phase`, `points`) and `payments` (the rostered players' rows: `phase`, `event_id`,
  `player_id`, `points`).
- Bounds: a calendar event without outcome rows, or a rostered player's unknown payment there,
  makes the event unavailable and its phase incomplete: `points` NaN, `points_lo` the known
  points (money and weights are never negative), `points_hi` inf. A slot's points are NaN when
  its phase lacks an event or its player's payment is unknown. Required slots 1–20 appear in
  each phase. An omitted or explicitly vacant slot has blank points, is named in `rank_reason`
  and leaves the phase incomplete with a lower bound from the filled slots.
- `rank` = 1 + the opponents with strictly more points in the phase, only when the phase is
  complete, `field_size` is known and `opponents` holds exactly that many distinct teams with
  known points in that phase. Otherwise `rank` is NaN and `rank_reason` says why (an incomplete
  total, no opponent records, field size unknown, unknown or missing opponent totals). Regular
  totals never rank the playoff contest.
- `compare_replays` never pairs results across evidence labels, rule bases, rule versions or
  scopes, and never pairs a team with itself: the same team under two labels is two results.
  A phase difference is available only when both totals are exact.

### Reconciliation: `reconcile_envelope`

`ObservedEnvelope(phase, scope, rule_version, window, points_lo, points_hi, payments=None,
actions_complete=True)`: `scope` is `weighted` (a league total) or `pga_only` (a PGA-only
subtotal), `window` the observed event_ids and `payments` itemized `event_id`, `player_id`,
`points`. The `Reconciliation` has `points` (the replay's phase points, never adjusted),
`within` and `exceptions` (`exception`, `event_id`, `player_id`, `detail`):

| exception | when |
|---|---|
| `scope_mismatch` | the envelope's scope is not the replay's `weighted`: a PGA-only subtotal is never compared with a weighted league total, even when the numbers agree |
| `rule_mismatch` | the envelope was observed under another rule version |
| `window_mismatch` | an event is in the window but not in the phase's calendar, or the reverse (one row per event) |
| `actions_missing` | the team's lineup actions are not all recorded, so the observed total may count players the frozen slots do not hold |
| `unexplained_payment` | an itemized payment the replay values otherwise (to the cent), lacks, or cannot value; or a replay payment the itemization lacks (a missing item is 0) |
| `outside_envelope` | the replay's bounds `points_lo`..`points_hi` lie outside the envelope |

Assumptions: under a scope or rule mismatch nothing is compared by value (no payment or envelope
check) and `within` is None, no verdict. Otherwise `within` is False with any exception, None
when the replay is incomplete but its bounds overlap the envelope, and True only when nothing is
excepted and the exact points lie in it.

### `fantasygolf backtest` with `fixed_team_replay`

A manifest object `{"analysis": "fixed_team_replay", "rules": [...], "runs": [...]}` selects the
replay instead of the evaluation; run specs and their hashes are unchanged, so the runs register
and replay as in Research runs. Each rule object has exactly `version`, `basis`, `calendar`
(event_id -> `[phase, event_class]`), `weights` and `missed_cut`; versions and run_ids are
distinct. `--reference` refuses an analysis manifest. For every run, `replay_runs` reads its
registered `picks.csv` and audits the payout evidence for each edition in the rule calendar.
Only complete boards contribute to the replay. DNS earns zero. The rule set decides whether
`CUT`, `MC` and `MISSED CUT` money is eligible. A phase with a failed audit or an unfilled
required slot has a blank total, its known lower bound and an infinite upper bound. An
unfilled slot appears with blank points and regret. The replay writes to `--report`:

- `fixed_team.csv`: `run_id`, `rule_version`, `basis`, `evidence`, `phase`, `group`, `player_id`,
  `points`, `best` (the highest points among the group's resolved entry-form candidates under
  the same rules, NaN when one is unknown) and `regret` = best - points.
- `totals.csv`: `run_id`, `rule_version`, `basis`, `evidence`, `scope` and the `totals` columns.
- `coverage.csv`: `run_id`, `rule_version`, `phase`, `event_id`, `available`, `reason`.

Running it again reproduces the report byte for byte.

### Output limits

- The replay has no historical field: `rank` is always NaN in the backtest report, and a rank
  needs every opponent's complete total under the same rules.
- A playoff calendar event without payouts in the input root leaves the playoff phase incomplete;
  its points are NaN with a lower bound, never zero.
- A frozen team plays the same slots all season: no swaps, injuries or lineup actions. An
  observed total with actions is reconciled with `actions_missing` when they are not recorded.
- Rosters are anonymous `team_id`s; the replay reads and writes no participant identity.

### Rulings

- A replay is always `weighted`; a `pga_only` envelope is `scope_mismatch` with no verdict.
- An incomplete phase reports `points_hi` as inf, not NaN: no justified upper bound exists.
- A replay payment missing from an itemized observation is also an `unexplained_payment`, so a
  partial itemization cannot reconcile.
- The backtest replays each run under its own season's payouts only; an event of another season
  in a rule calendar has no outcome rows and is unavailable.
- Groups the registered run did not pick are left out of `fixed_team.csv`.

## Plackett-Luce challenger (`fantasygolf.pl_forecast`)

A cheap full-field challenger: each draw of an event is one Plackett-Luce (PL) finishing order
over its entrants from frozen prior-only strengths, turned into finishes by explicit withdrawal,
tie and cut approximations and settled by the shared kernel (`event_scoring.settle_event`). Rank
and earnings distributions come from the same draws, so they agree by construction. The module is
pure; `research.SIMULATORS` registers `simulate_pl` under `ORDERING_VERSION` for comparisons.

### Public interface

| name | does |
|---|---|
| `ORDERING_VERSION` | `"plackett-luce-v1"`: the version of the PL ordering, written on every row as `ordering_version`; never a mechanism version. |
| `EventSetup(*, rules, paid_schedule, cut=None, p_withdraw=0.0, p_tie=0.0, mechanism_version)` | One event: the kernel's `EventRules` and paid schedule, `cut` (the top `cut` positions and ties make it; None for a no-cut event), `p_withdraw` (each entrant withdraws independently), `p_tie` (each adjacent pair of the PL order is declared tied) and `mechanism_version`, the version of those three approximations. ValueError on a cut that is not a positive integer, a probability outside [0, 1] or an empty version. |
| `simulate_pl(fields, strengths, event_rules, *, seed: int, mode="preseason") -> EventDraws` | Simulates every draw and event of `fields` (below). ValueError on a repeated `draw_id`, `event_id`, `player_id` row, a field player without a strength, a strength that is not finite and positive, an event without an `EventSetup`, or an unknown `mode`. |
| `EventDraws` | Holds `results`, `coverage`, `mode` and `seed` (Season simulation, Draw schemas). |

`fields` holds `draw_id`, `event_id`, `player_id` (and `week`, carried over, when it comes from
`weekly_choice.sample_fields`). An `actual_field` diagnostic repeats the event's real field in every
draw. A `preseason` run passes `sample_fields`' joint fields. Either way only those entrants are
simulated, under their own `draw_id`, so a draw's scenario key (`draw_id`, `event_id`,
`player_id`) is shared with every other model run on the same fields. `strengths` holds
`player_id`, `strength`: PL worths fitted by the caller on observations before the forecast's
cutoff only, as are each event's `p_withdraw` and `p_tie`. `event_rules` maps event_id to
`EventSetup`.

### Per draw and event

1. Withdrawals: each entrant withdraws with `p_withdraw`. A withdrawn entrant has no order, no
   position and no money.
2. Ordering: one PL order over the active entrants, `order` 1 .. n_active with no repeats. A
   player is next with probability strength / (sum of the remaining strengths); the sampler is
   the exponential race (each active entrant's time is Exp(1) / strength, earliest first), which
   is exactly PL. Equal strengths give every order the same probability.
3. Ties: each adjacent pair of the order is declared tied with `p_tie`. Ties merge adjacent orders
   into blocks; every member's `position` is the block's best order, so a tie of c players at p
   occupies orders p .. p+c-1, as the kernel pools it.
4. Cut: blocks whose position is at most `cut` finish; the rest are `cut`. A tie across the cut
   line makes the cut (top `cut` and ties). No cut keeps every active entrant.
5. Settlement: the draw's finishes (`player_id`, `position`, `status`) go through `settle_event`
   with the event's paid schedule and rules: pooled tie payouts, missed-cut payments and their
   rule, bonuses and weights all come from the kernel. No player's payout is sampled on its own.

Each row draws its withdrawal, race time and tie numbers from one generator seeded by `seed`, in
`draw_id`, `event_id`, `player_id` order, whatever the mechanisms: the same seed and inputs give
the same results, and the paid schedules consume no randomness, so a purse change keeps every
draw's finishes.

### Results

`EventDraws.results` has `draw_id`, `event_id`, `player_id` (`week` when given), `status`
(`finished` | `cut` | `withdrawn`), `order` (NaN when withdrawn), `position` (finished players
only, else NaN), `official_usd`, `bonus_usd`, `eligible_usd`, `points`, `available` (all of the
player's kernel rows), `reason`, `rule_version`, `mechanism_version` and `ordering_version`.
Rows keep the order of `fields`, and empty results retain these columns.

`official_usd` sums finish payouts and missed-cut payments. `bonus_usd` sums bonus payments and
is zero for a supported player with no bonus. `eligible_usd` and `points` sum their respective
values over the player's kernel rows. Each total is NaN if any of its contributing values is
unknown. For a withdrawn entrant, known dollar and point totals are zero and unknown totals
remain NaN.

Unsupported formats such as match play keep a row per entrant with `available` False, NaN for
all dollar and point totals, and the kernel's reason. PL also reports `team` events as
unavailable with a reason naming `ORDERING_VERSION`, since partners must share one finish. An
unresolved scoring rule, such as a missing event-class weight, preserves known dollars along
with the kernel's `available` flag, reason and unknown values.

### Not a round-score simulator

PL draws finishing orders directly from one strength per player; it simulates no scores. So it
has no course, round or weather effects and no score-based cut line or ties: the cut is a fixed
count of positions plus ties, and ties are a per-pair chance, both approximations versioned by
`mechanism_version`, apart from the ordering. A round-score simulator (#47) derives order, ties
and the cut from simulated round scores and carries player form across a season; this challenger
draws every event independently given the strengths. Both return `EventDraws` keyed the same way
and settle through `settle_event`, so they compare on identical keys.

PL records match play, team and other unsupported formats as `unsupported_format` in `coverage`.
Their result rows have missing status, order and position. Events with supported formats keep
their simulated ranks when a scoring rule is unresolved. Use `research.register_draws` to register
PL draws, coverage and version metadata.

### Rulings

- Withdrawals come before the order and the cut; ties are declared over the active order before
  the cut, so a tie across the cut line makes the cut.
- A withdrawn entrant goes to the kernel as a finisher without a position (0 money), so the
  kernel decides whether the event is supported even when every entrant withdrew; a bonus paid
  to a withdrawn entrant is not counted.
- The challenger fits nothing: strengths, `p_withdraw` and `p_tie` are inputs the caller fits
  before the cutoff.
- The kernel runs once per draw and event; its cost (about 2 ms a call) dominates a run.

## Policy replay (`fantasygolf.policy_replay`)

Roster policies replayed through a season without future information, on shared scenario draws,
and the `fantasygolf trade-check` command. Every action goes through the roster state machine
(`roster.apply_action`), so allowances are the rules', and points stay locked to whoever held a
slot when an event started. Nothing here acts on a live league or reads the network.

### Public interface

| name | does |
|---|---|
| `replay_policy(initial_state, observations, scenario_provider, *, policy, rules, seed) -> PolicyResult` | Replays `policy` (`hold`, `immediate`, `wait`; anything else raises ValueError) from a `RosterState` through the provider's calendar. `rules` is the `RosterRules`; None runs points-only. |
| `PolicyResult` | `state` (the final `RosterState`; `.regular` once playoffs begin), `draws` (the first decision's forecast), `event_draws` (each event's draws at its start), `modelled` (`draw_id`, `phase`, `points` from `event_draws`), `label` and `sparse` (whether omitted draw rows represent zero). |
| `RunScenarios(events, means, draws=DRAWS)` | The scenario provider of a registered run (below). |
| `check_trade(manifest, output_dir, report, *, offline) -> dict` | `fantasygolf trade-check`. |
| `backtest_policies(manifest, output_dir, report, *, offline) -> dict` | The `policy_replay` analysis of `fantasygolf backtest`. |

### Replay: `replay_policy`

- Provider: `events` (`event_id`, `phase` `regular` \| `playoff`, `starts_at` ISO 8601 with
  offset) and `forecast(revealed, *, decision_at, seed)`, returning draws `draw_id`, `event_id`,
  `player_id`, `points` of the events starting at or after `decision_at`. It forecasts from the
  information revealed by then, never a realized path; `seed` is the replay's, so every policy
  of one seed sees the same draws. A missing forecast is represented by NaN. Direct providers
  may omit rows for zero points. Registered-run scenarios require explicit forecasts.
- `observations` has `revealed_at`, `kind`, `event_id`, `player_id` and `points`. A `result`
  records realized KFGL points. `injury` and `withdrawal` start an absence and `return` ends it.
  An availability observation may also carry `effective_from`, which defaults to `revealed_at`
  in the direct Python API. The manifest requires both times.
- One decision point at each event not already scored in `initial_state`, at its start, in
  start order. It sees only the rows with `revealed_at` at or before then and the forecast asked
  at that time. A swap takes effect at the decision point, so it counts from that event on. The
  first playoff event calls `begin_playoffs` first: the roster carries, allowances are fresh and
  points are separate. Each event is then scored from its `result` rows (`score`, decided when
  the last row was revealed); an event without results is not scored.
- `hold` makes only the recorded changes. `immediate` considers same-group swaps at the first
  decision, in decreasing order of expected gain over the remaining events. It needs coverage
  for both players and takes positive gains, at most one per slot, while swaps remain. At each
  decision `wait` can replace an absent incumbent with the eligible same-group player with the
  highest positive expected points, with complete coverage and no active absence. Both policies
  use the current phase's swap allowance and skip swaps the roster rules refuse.

### Availability evidence

Each manifest accepts an optional `availability` list. Every notice contains `player_id` (a
PGA TOUR ID string, with or without the `pgatour:` prefix), `kind` (`injury`, `withdrawal` or
`return`), `revealed_at` and `effective_from` (ISO 8601 with UTC offsets).

Use the observed rows in each decision's frozen selection, as described in
[Availability notices and replay](#availability-notices-and-replay). Join the selected hash to the
archived record. Take the player and normalized kind from the selected value and the effective
time from the notice. Use the record's `retrieved_at` for a captured notice and its verified
`published_at` for reconstructed evidence. Keep the selection and hashes with the run's evidence
so the source can be recovered. The replay manifest takes normalized rows. The caller performs
the archive join and excludes unresolved, unavailable and retrospective records.

Both times must be at or before the decision. Among applicable notices, the latest effective
time wins, with reveal time as the tiebreaker. An applicable return restores the base forecast
where available. A subsequent applicable injury or withdrawal starts a new absence. A known
future effective date leaves the current status in force until then. Each decision uses the
active status across its remaining forecast horizon.

### Run scenarios

`RunScenarios` uses a run's registered `event_forecasts.csv` where supplied, preserving each
player's expected points for each event. For season-only runs it allocates the `forecasts.csv`
means in proportion to each priced event's purse times weight and labels this approximation in
the limits. Unpriced events have unavailable allocations. Without a positive, finite total
weighted purse, all allocations are unavailable. A missing or unavailable event forecast stays
unavailable. An explicit forecast of zero is usable where forecast coverage exists.

Each draw multiplies the event mean by an independent gamma multiplier (shape 0.5), rescaled
to preserve that mean across the 400 draws. Both workflows generate these draws with the run's
seed over the full scope before slicing to remaining events. An active absence zeros available
forecasts. A return restores the same seeded draws, and results only score realized points.
Replay combines each event's draws at its own decision time. Trade check uses the one forecast
at the proposed decision time. Both require a run cutoff at or before their first decision.

Only scope events are modelled. The independent multipliers do not simulate a full field, common
event shocks, finishing positions or live forecast updates. Scope events start at midnight on
their start date at fixed offset `-05:00`. The playoffs start at that time on the season's first
series-027 event in the scope or cached schedule.

### Recorded actions

An action changes the holder at the later of `decision_at` and `effective_at`. That time also
determines which phase's allowance the action spends. A Jan 8 decision effective Jan 12 reserves
an allowance on Jan 8 and changes the holder on Jan 12. A Jan 12 decision marked effective Jan 8
reserves an allowance and changes the holder on Jan 12.

At each event start, backtest applies known commitments for the active phase in decision order,
using effective time to break ties. A commitment can spend an allowance before its incoming
player starts earning points. Before the first playoff decision, backtest applies any remaining
regular commitments, carries forward the regular roster and gives it fresh playoff allowances.
Already announced playoff commitments, including a wildcard declared before the opener, then
spend playoff allowances. The policy acts after these commitments are applied, and each event
credits its effective holders. If a policy's earlier swaps prevent a recorded action, it is
skipped and listed in the limits. Decisions announced after the last scope event are outside the
replay.

### `fantasygolf trade-check`

`--manifest TRADE_JSON --output-dir DIR --offline [--report DIR]`. The manifest has `run` (a run
spec, registered or replayed in `DIR` as `predict` does), `rules` (the `RosterRules` fields but
`groups`, which are the run's entry-form groups; optional), `roster` (`entry`: slot -> player_id,
and `actions`: prior actions) and `trade`. Actions and the trade carry `kind`, `slot`,
`incoming`, `effective_at` and `decision_at` (ISO 8601 with a UTC offset). Both sides include
regular actions announced through the proposed decision, including pending commitments and their
spent allowances. Holdings for each remaining event use the effective dates of those commitments
and, on the trade side, the proposed change. The check carries the regular roster through any
remaining playoff events. The report's limits state that the forecast excludes recorded playoff
actions, including those already announced.
`trade_check.json` (in `--report`, default
`reports/trade-check`) holds `run_id`, `label`, `trade`, `draws`, `expected_points` (holding, by
phase), `expected_gain`, `gain_sd` (ddof 1), `gain_lo` and `gain_hi` (the 5% and 95% quantiles)
of the per-draw gain over the remaining events, `expected_gain_by_phase`, `remaining` (the
allowances after the trade), `alternatives` (`slot`, `incoming`, `expected_gain` of every legal
same-group swap of the traded slot, the trade among them) and `limits`. Invalid timestamps and
illegal trades exit 1 with a reason on stderr and leave the trade report unwritten. The check
requires both trade timestamps before the playoffs and a decision by the last scope event start.
Playoff trades, including wildcard checks, are unsupported.

Absolute modeled totals require forecasts for every held player and event. Paired gains use the
same draws and cancel shared player holdings at each event. A missing forecast for a changed
holding leaves the affected gain unavailable. Trade reports show unavailable values as `null`.

### `fantasygolf backtest` with `policy_replay`

A manifest `{"analysis": "policy_replay", "seasons": [...]}`, each season a trade-check manifest
whose `trade` is optional and ignored, one per season. Each season's run is replayed under
`hold`, `immediate` and `wait` with the run's seed against `result` observations from its
audited payouts at the scope events (money x scope weight, revealed 4 days after the event
starts) and any supplied availability observations. The recorded path's actions are checked
against the roster rules before replay. Without dated availability observations, `wait` makes
the same changes as `hold`. Reports under `--report` include these files.

- `policy_backtest.csv`: per season, policy and phase, `season`, `policy`, `phase`, `realized`
  (the locked points), `realized_vs_hold` (minus hold's in the same season and phase),
  `modelled_gain` (the mean paired gain over the shared draws, blank if a changed holding has
  no forecast) and `label`. Regular and playoff points are reported separately.
- `policy_backtest_summary.csv`: per policy, phase and label, `seasons`, `mean_vs_hold` and
  `sd_vs_hold` (sample sd, ddof 1) of `realized_vs_hold` across complete phases.
- `policy_backtest_limits.csv`: `season`, `limit`, including failed payout audits by phase
  and event, forecast limits, skipped recorded actions and the `wait` note when evidence is absent.

Only events with complete payout evidence supply observations. Documented DNS and missed cuts
earn zero KFGL points. If any event fails coverage, that season's affected phase has blank
realized totals and paired gains for all policies.

A manifest without seasons exits 1 and writes nothing.

### Rules and labels

- `documented` uses supplied rules with the default `historical` basis and fully dated actions.
- `sensitivity` uses explicit `rules.basis: "harmonized"` or fills a missing action or proposal
  timestamp with the one supplied. When both are missing, it uses the first event start for both.
  The limits identify the assumed rules or the exact timestamp fields and value. Supply a
  fictional entry and actions in `roster` for a local sensitivity even when historical rosters
  are unavailable. Each label has separate summary rows.
- `points-only` applies when rules are omitted. For recorded actions, stand-in allowances cover
  the recorded counts with no barred wildcard slot. Policies make no additional swaps. Trade
  gains and `remaining` are null and alternatives are empty. Backtest reports the held roster's
  realized points, with zero differences from hold in complete phases.

## Prize forecasts (`fantasygolf.prize_forecast`)

Our entry's alternatives scored against the league's opponent field on common league-wide draws,
turned into finish and prize distributions only when the league evidence supports them. Points
and prizes are separate objectives: points are always returned; prize probabilities only behind
the evidence gate. It computes hypothetical awards only: no messages, entries or payments, and
never a realized or historical rank (no output frame carries a rank column).

### Public interface

| name | does |
|---|---|
| `evaluate_prizes(policy_results, opponent_rosters, *, prize_rules, tie_rules, coverage) -> PrizeResult` | Each policy result against the opponent field. Raises `ValueError` for differing league draws, an unknown coverage basis, or malformed opponent holdings. |
| `PrizeResult` | `mode` (`supported` \| `hypothetical` \| `points_only`), `reasons` (evidence kind -> why), `points`, `prizes`, `awards` (below). |

### Inputs

- `policy_results` maps names to `policy_replay.PolicyResult`. Each alternative competes against
  the opponent field on the same event draws. `modelled` supplies our points per draw and phase.
  Opponent scoring uses the common `event_draws`, falling back to `draws` for older results that
  supply only one forecast. This gives shared players the same points at each event, including
  any availability adjustment in force then.
- `opponent_rosters`: the anonymous opponent field, or None: one row per opponent, event and
  slot, `entrant_id`, `phase`, `event_id`, `slot`, `player_id` (who held the slot at that event's
  start, so dated opponent actions show as a change of holder). Rows of events outside the draws
  are ignored. An opponent's points in a draw are the draws' points of the players it held, from
  the same draws as ours, so a player two entrants share contributes identically to both and
  correlated scores are preserved. Converting the league intake bundle into this frame is out of
  scope here: callers supply it in this shape, without participant, contact or payment fields.
- `prize_rules`: `phase`, `place`, `amount`, `status` (`official` \| `approximate`), or None.
  Any place may carry a prize, so documented non-top-place prizes count.
- `tie_rules`: phase -> tie treatment, or None. `split`: n entrants tied at position p occupy
  places p .. p+n-1, pool those places' amounts (a place without a prize pools 0) and split
  them evenly. No other treatment is recognized.
- `coverage`: `field_size` (how many opponent entries the league had; None when unknown) and
  `basis` (`observed` \| `hypothetical`).

### The evidence gate

For every phase the policy results model (a regular-only replay needs no playoff evidence):

- `opponents`: `field_size` known, exactly that many opponents supplied, and each holding a full
  roster (as many slots as ours) at every modelled event of the phase. A phase's events are those
  the opponent rows place in it, and every event in the draws must have opponent rows: a drawn
  event without them (rosters known only up to an earlier week) is a gap that names the event.
- `prizes`: an `official` schedule for the phase with numeric amounts and distinct places from 1.
  Approximate (introductory) prize language is not a schedule.
- `ties`: a recognized tie treatment for the phase.
- `forecasts`: available modeled points for our entry and its opponents across the draws.
  Registered scenarios require a forecast for every held player and event. A missing forecast
  leaves the affected phase points unavailable, including for an off-form opponent wildcard.
  A direct provider may explicitly use sparse draws where omissions represent zero.

Modes:

- `supported`: every kind complete and `basis` `observed`; `reasons` describe the evidence.
- `hypothetical`: every kind complete but supplied as hypothetical: a local sensitivity on
  assumed opponents or rules. Every reason is labelled `hypothetical`. A sensitivity still
  supplies every rule it assumes, so a gap makes it `points_only` too.
- `points_only`: any kind missing for any evaluated phase. `reasons` holds exactly the missing
  kinds, naming the phase where one phase is short; `prizes` and `awards` are None (unavailable,
  not a zero probability), for every phase, and `points` stay usable.

The evidence `basis` applies to the opponent field and prize and tie rules. An entry labelled
`sensitivity` can be scored against complete `observed` league evidence. Use `hypothetical` for
assumed league evidence, including a supplied field when historical opponent rosters are missing.

### Outputs

- `points`: `entrant` (the policy name or the opponent's `entrant_id`), `draw_id`, `phase`,
  `points`, in every mode. Regular and playoff points are never summed.
- `prizes`: `policy`, `phase`, `place`, `probability`: our finish distribution over the draws,
  places 1 .. field size + 1, a tie taking the best position of the tie (1 + the entrants
  strictly ahead). Points within 1e-9 tie.
- `awards`: `policy`, `phase`, `expected_award` (the mean award over the draws) and `p_award`
  (the probability of a positive award).

### Rulings

- Any phase's missing evidence makes the whole result `points_only`, with no partial per-phase
  prize output.
- A `sensitivity`-labelled policy result can still be `supported`.
- `opponent_rosters` must be supplied in the shape above; building it from league intake is a
  separate step.
