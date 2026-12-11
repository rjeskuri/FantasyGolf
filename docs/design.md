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
