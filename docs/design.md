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

## Portable baseline inputs (`fantasygolf.research_inputs`, `fantasygolf.entry_form`)

The baseline must reproduce from a clean checkout, without the reference checkout's untracked
modules and without writing into its data. `load_inputs` reads an input root laid out like
`data/` (docs/data-source.md, Portable baseline inputs), normalizes it into feature and label
tables, and records what it read and what it could not find before any forecasting starts. The
modules import nothing local beyond each other: the standard library, pandas, numpy and duckdb.

### Public interface

| function | does |
|---|---|
| `load_inputs(input_root: Path, *, output_root: Path \| None = None) -> InputBundle` | Reads the input root without writing to it and returns the bundle. With `output_root` it also writes `inventory.csv`, `coverage.csv`, `groups.csv`, `features/<name>.csv` and `labels/<name>.csv` there; without one it writes nothing. An `output_root` equal to or inside `input_root` (both resolved) raises `ValueError` before anything is read. |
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
| `payouts` | `year` (season), `event_id`, `player_id`, `name`, `pos`, `money`, `source` (`archive`, `reviewed board`, `results`), `resolution` | one per player and event |
| `fields` | `event_id`, `player_id`, `pos` | the entrants of payout events whose every entrant is resolved |

- `payouts` takes `pga_archive.tournament_results` rows whose `check_status` is `winner and payout
  match`; the reviewed boards, which replace the archive for their event whatever its status; and
  `main.results` rows for events that neither the archive (any status) nor a board covers. An
  archive event that failed its audit is therefore left out rather than refilled. Unresolved rows
  stay, with a missing `player_id`. Event-level purse reconciliation is the model's step.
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
   must lie inside the window). An entry-form name is the current decision, so only an
   open-ended override reaches it. Exactly one covering player id resolves the row; overrides
   that disagree leave it unresolved.
3. A name that has overrides, none of which covers the row, stays unresolved: the override is
   evidence the name has meant different players over time.
4. A name matching exactly one player in `main.players` (by `name_key`) resolves to that player.
5. Anything else, a name matching no player or several, keeps a missing `player_id` and gets an
   `unresolved` coverage row. A name is never guessed.

The contemporary overrides the reference reader kept in code live in `identity_overrides.csv`, so
they need dated evidence and cannot reach a historical namesake.
