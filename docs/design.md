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
dispositions and still exit 0. The only other failure is a passed cutoff whose frozen selection
the store no longer reproduces (exit 1, the frozen file and its reports untouched).

### Manifest

`{"sources": [...]}`; other top-level keys are ignored. Each source has a unique `source` name, a
`kind` (`field`, `leaderboard`, `membership`, `routes`, `purse`), a `url`, `event` (every kind but
membership) or `tour` (membership, with an optional integer `year`), and optionally `replay`: the
recorded responses, each `{retrieved_at, status (default 200), body | file, published_at,
publication_verified}`, `file` relative to the manifest. A source with `replay` never touches the
network, whatever the cutoff; `"replay": []` is configured with no recorded response; a source
without `replay` is fetched live and retrieved now (`docs/data-source.md`). Routes always need
`replay`. Two sources with the same key and URL are refused.

### Records

One evidence key per event and kind, whichever source reports it: `<event>/<kind>`, and
`tour:<tour>/membership`. Sources for one key that disagree make it `unresolved`. Each recorded
response becomes one snapshot with `source_url` the source's `url`, `request` `{method: GET,
url}`, `response` `{status, body}` (plus `error` for a live failure), the response's own
`retrieved_at`, `published_at` and `publication_verified`, no effective dates, and
`parser_version` `access/1`.

| kind | `value` when observed | `absent` when |
|---|---|---|
| `field` | `{listed, alternates}`: commitments, never starts | the page has no field for the event, or both lists are empty |
| `leaderboard` | `{started}`: outcomes | no player proved a start |
| `membership` | `{year, categories: [{name, players}]}` in ranking order | another tour or `year`, or no players |
| `routes` | `{routes: [{rule, players} or {rule, membership}], exclusions: [{rule, players}]}` | never |
| `purse` | whole dollars (`"$20,000,000"` is 20000000) | null, `"$0"`, no digits, or the event is not on the schedule |

A start needs a round-one score (45 to 120), a finishing position (`"T12"`, `"3"`), `"CUT"` or
`"MC"`; `"WD"` without a round-one score is no start. Player ids are strings, numeric ones padded
to five digits. A non-2xx status, an empty body or a body of the wrong shape is `unavailable`:
a failed retrieval, never a value. Bodies are the page's kept queries (`{"queries": [...]}`),
the bare data, or a cache file `{"url", "downloaded", "data"}` of the earlier collectors.

### Selection and freezing

Every refresh selects over the whole store with `select_as_of` and freezes only the keys
knowable at the cutoff (`unobserved` rows are left out), through `freeze_provisional_selection`.
Captures made after the cutoff therefore never change its frozen selection, whichever manifest
made them, and rerunning a cutoff that has passed reproduces it.

While the cutoff is still ahead of the wall clock at the run, its selection is provisional: a
run whose selection differs (a live capture ahead of a future cutoff, a late withdrawal, a newly
published purse) replaces the manifest and the cutoff's coverage and access reports, and exits
0. So the draft refresh runs now and again as often as needed before the cutoff; the last run
before it is the decision record. Once the cutoff has passed, evidence that would change the
selection (a verified backdated publication) is refused: the run exits 1, the manifest and the
reports stay as they were, and the decision needs a new cutoff. Snapshot records are never
replaced either way.

### Coverage (`coverage/<cutoff UTC>.csv`)

One row per manifest source for the cutoff, rewritten by each run at that cutoff, with
`decision_at, source, event, tour, kind, disposition, key, url, versions` (the source's records
in the store) and, for the selected record, `retrieved_at, published_at, availability,
http_status`. The disposition is the first that applies:

1. `missing`: no recorded response at all.
2. `retrospective`: captured only after the cutoff, without a verified earlier publication.
3. `not_found` (404) or `unavailable` (any other failure): the source's selected record failed.
4. `conflict`: the key is `unresolved` because sources disagree.
5. `observed` (also through a verified earlier publication) or `absent`.

The source's own record is chosen by the store's precedence applied to that source alone.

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

## Event scoring (`fantasygolf.event_scoring`)

One pure kernel settles every event the same way, so projections, backtests and trade checks
score money identically. It takes data frames and returns data frames: no I/O, no network, no
local analytics imports. The rule values in the test fixture (`tests/fixtures/scoring/
payouts.json`) are synthetic: the actual KFGL missed-cut treatment and the regular and playoff
weights are not yet sourced. Only the major (0.75) and Signature (0.60) weights follow the league
example (100 eligible dollars make 75 major or 60 Signature points).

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
