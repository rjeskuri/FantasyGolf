# Data source: the pgatour.com API

Everything the pipeline ingests comes from the GraphQL API behind www.pgatour.com, except the
access evidence read from pgatour.com's public pages (see
[Access evidence](#access-evidence-public-pages)), the recorded international results (see
[International results](#international-results)), the amateur, college and feeder cohort
sources (see [Cohort sources](#cohort-sources)) and the league's own records (see [League
records](#league-records)). The API was probed on 2026-11-24; this page records what was found. `src/fantasygolf/sources/pgatour/endpoints.py`
holds the registry (`ENDPOINTS`, `OFFICIAL_MONEY_STAT_ID`, `ParseError`) and is the
authoritative copy of every GraphQL document.

**Terms of use.** This is an undocumented, internal API, and scraping it is against the site's
terms of use. The client must be polite: sequential requests, a fixed interval, backoff on
errors, an on-disk cache so nothing completed is fetched twice, and only the stats the model
needs.

## Transport

- One endpoint serves every family: `POST https://orchestrator.pgatour.com/graphql`
  (AWS AppSync behind CloudFront).
- Body: JSON `{"operationName": ..., "query": ..., "variables": {...}}`.
- No family paginates: each response holds every row (the OWGR stat returned 998 rows).
- GraphQL errors arrive as HTTP 200 with a top-level `errors` array; always check for it.
- Introspection (`__schema`, `__type`) is enabled, which helps when the site changes a field.

### Headers

The site's JavaScript (the graphql-request client in the `_app-*.js` chunk) sends:

| header | value |
|---|---|
| `x-api-key` | the AppSync API key, read from `PGATOUR_API_KEY` |
| `x-pgat-platform` | `web` |
| `Content-Type` | `application/json` |

Signed-in users also send `Authorization: Bearer <login token>`; nothing here needs it.
`Origin: https://www.pgatour.com` and `Referer: https://www.pgatour.com/` are harmless (the API
answers with `access-control-allow-origin: https://www.pgatour.com`). Send a generic User-Agent.

Without `x-api-key` the API returns a CloudFront `503` HTML page ("The request could not be
satisfied"), not JSON. A client should treat a non-JSON 403/5xx as "key missing or rotated",
not as a parse error of the data. (An invalid key still got a 200 for a cached `scheduleYears`
query once; do not rely on that.)

### Refreshing the key when it rotates

The key is an AppSync API key: it starts with `da2-` and is 30 characters long. It is public
in the site's JavaScript and changes when the site rotates it. To find the current one:

1. Fetch `https://www.pgatour.com/` and search the HTML for `/_next/static/chunks/pages/_app-`.
   That is the app chunk `https://www.pgatour.com/_next/static/chunks/pages/_app-<hash>.js`;
   the hash changes with every deploy.
2. Fetch that chunk and find the production config object, the one whose `"comment"` is
   `"production env, used by live site, prod staging site"`. It holds `"apiKey":"da2-..."`
   followed by `"queryEndpoint":"https://orchestrator.pgatour.com/graphql"`:

   ```sh
   grep -o '"production env, used by live site, prod staging site","apiKey":"[^"]*"' _app.js
   ```

   The same chunk has other config objects (uat, dev, IGF) with other keys: do not use them.
   The homepage also embeds Gigya `api-key` values starting `3_`: those belong to the login
   widget, not this API.
3. Put the value in `.env` as `PGATOUR_API_KEY=...` (see `.env.example`). Never commit it, log
   it or write it into a fixture.

## Rate limits and the recommended interval

- Observed: about 99 requests in total (30 to the GraphQL API, the rest to the site's HTML and
  JavaScript), each at least 2 s after the previous one. No 429s, no error status with a valid
  key, and no rate-limit headers at all. Response headers were only content-type,
  content-length, date, x-cache, via, x-amz-cf-pop, x-amz-cf-id and access-control-*. Responses
  took 0.5 to 4 s.
- Recommended: one request at a time, at least **2 s** between requests, exponential backoff on
  429 and 5xx (2, 4, 8 ... up to 60 s, at most about 5 tries), and every raw response cached on
  disk so a re-run does not refetch completed seasons.
- Cost of a full scrape: roughly seasons x (1 schedule + ~50 events + one request per stat).
  The catalog has ~476 stats per season, so scrape the stat ids the model uses, not all of them.

## Seasons

- **Wraparound vs calendar labelling.** Seasons up to 2023 wrap around: season 2019 is
  2018-19 and starts with the fall events of October 2018 (the Safeway Open, `R2019464`).
  From 2024 the season is the calendar year. The labels differ by query:

  | where | 2019 season | 2024 season |
  |---|---|---|
  | `schedule.seasonYear` | `"2018 - 2019"` (spaces) | `"2024"` |
  | `statDetails.displaySeason`, `yearPills` | `"2018-2019"` | `"2024"` |
  | `scheduleYears.displayValue` | `"2018-2019"` | `"2024"` |

- The 2023 schedule (61 events) also contains the Sept to Dec 2023 FedExCup Fall events, as
  `R20235xx` ids (`R2023543` Fortinet ... `R2023549` RSM), while the 2024 schedule starts with
  The Sentry in January 2024. A calendar-year feature must bucket events by `startDate`, not by
  schedule season.
- **The year argument differs per query:** `schedule(year:)` takes a String (`"2019"`);
  `statDetails` and `statOverview` take an Int season (`2019`); `tournamentPastResults(year:)`
  takes an Int encoded as **season x 10 + n** (`19950`, `20190`, `20240`). The digit `n`
  separates two editions in one season: the 2020-21 season has `20210` and `20211` (the
  November 2020 and April 2021 Masters). A plain `1995` silently returns the latest edition.
- Tournament ids are `R` + season + a three-digit permanent number (`R2024014` is the 2024
  Masters).
- Earliest seasons available, per family:

  | family | earliest | notes |
  |---|---|---|
  | schedule | 2012 | 2011 and earlier return an empty schedule, no error; `scheduleYears` lists 2012..2027 |
  | event_results | per tournament | `availableSeasons` lists every edition; the Masters goes back to 1934 (`19340`) |
  | money_list (109) | 1987 | |
  | owgr (186) | 1995 | |
  | fedex_bonus (02396) | 2007 | |
  | season_stat | per stat | `yearPills` lists every season; strokes gained (SG: Total, 02675) starts in **2004** |
  | stat_catalog | per season | categories can differ by season; query each season you need |
  | player_list, player_bio | current only | no season argument |

## Endpoint families

All families use `POST https://orchestrator.pgatour.com/graphql`. The GraphQL documents are in
the appendix and in `endpoints.py`; the table shows the variables, as recorded in the fixtures.

| family | operation | variables |
|---|---|---|
| `schedule` | `Schedule` | `{"tourCode": "R", "year": "2019"}` |
| `event_results` | `TournamentPastResults` | `{"tournamentPastResultsId": "R2024014", "year": 20240}` |
| `stat_catalog` | `StatOverview` | `{"tourCode": "R", "year": 2024}` |
| `season_stat` | `StatDetails` | `{"tourCode": "R", "statId": "02675", "year": 2024, "eventQuery": null}` |
| `money_list` | `StatDetails` | `{"tourCode": "R", "statId": "109", "year": 2024, "eventQuery": null}` |
| `fedex_bonus` | `StatDetails` | `{"tourCode": "R", "statId": "02396", "year": 2024, "eventQuery": null}` |
| `owgr` | `StatDetails` | `{"tourCode": "R", "statId": "186", "year": 2024, "eventQuery": null}` |
| `player_list` | `PlayerDirectory` | `{"tourCode": "R", "active": null}` |
| `player_bio` | `Player` | `{"playerId": "46046"}` |

None of them paginates.

### schedule

`completed[]` and `upcoming[]` are months, each with `tournaments[]`: `id`, `tournamentName`,
`startDate` (epoch ms), `purse` (`"$6,400,000"`; majors and the TOUR Championship are sometimes
`"$0"`), `champion` (team events: `"Rory McIlroy, Shane Lowry"`), `championEarnings` (per
player, may be null), `tourStandingValue` (`"500 pts"`, null for unofficial events such as the
Hero), and `tournamentCategoryInfo.type` (`SIGNATURE` or `PLAYOFF`, otherwise null; the 2023
"designated" events are not tagged). The documents deliberately leave out the tournament's
ticketing `*ApiKey` fields.

### event_results

Individual events: `players[]` with `position` (`"1"`, `"T5"`, `"CUT"`, `"W/D"` ...),
`rounds[]`, `total`, `parRelativeScore`, and `additionalData` aligned to
`additionalDataHeaders` = `["FedExCup Pts", "Official Money"]`, e.g.
`["500.000", "$1,152,000.00"]` (points before 2007 are `"0.000"`); `teams` is null. Team events
(the Zurich Classic): `players` is `[]`, `winner` is null, and `teams[]` holds `teamId`, two
`players` and per-player `additionalData` (each partner earns the listed amount). The `id`
argument is any id of the tournament; the response `id` is the edition id (`R1995014`).

### stat_catalog

`categories[].subCategories[].stats[]` gives `{statId, statTitle}`: in 2024, 9 categories, 592
entries and 476 unique stat ids (a stat appears under several subcategories, so dedupe by
`statId`). `stats[]` holds 8 headline stats with their top-3 leaders.

### season_stat

`rows[]` is a union: `StatDetailsPlayer` (`playerId`, `playerName`, `rank`,
`stats[] {statName, statValue}` aligned to `statHeaders`) or `StatDetailTourAvg`; guard on
`__typename`. Values are strings (`"2.496"`, `"$29,228,357"`, `"15.6000"`). `eventQuery:
{queryType: THROUGH_EVENT | EVENT_ONLY, tournamentId}` restricts a stat to one event or through
an event; the pipeline sends `null` for the season figure.

### money_list

The official money list is the stat **`OFFICIAL_MONEY_STAT_ID = "109"`** ("Official Money"),
served by `StatDetails`. `statHeaders` is `["Money", "YTD Victories"]`; 1987 onward. Confirmed
from the stat catalog (category `MONEY_FINISHES`, subcategory Money), from
`/stats/detail/109` being the site's money-list page, and from the values matching published
money lists (2024 Scheffler $29,228,357; 2019 Koepka $9,684,006; 1995 Norman $1,654,959).
Related money stats: 194 Total Money (Official and Unofficial), 139 Non-member Earnings, 154
Money per Event, 02444 Money Leaders - Fall Series, 02671 FedExCup Standings (points).

### fedex_bonus

Served through the stats query, not a dedicated one: `StatDetails` with stat id **02396**
(FedExCup Bonus Money), 2007 onward. Values have no `$` (`"25,000,000"`) and ties share a rank.
`tourCupSplit` (the /fedexcup page) has standings and points, not bonus money.

### owgr

Served through the stats query: `StatDetails` with stat id **186** (Official World Golf
Ranking, season end), 1995 onward. `statHeaders` is
`["Avg Points", "Total Points", "Points lost", "Points gained"]`. The current ranking is also
`player(id).owgr`. There is no dedicated OWGR query.

### player_list

Current members only: 219 players, all `isActive: true` (`active: false` returns the same
219), sorted by `alphaSort`. Historical players are reachable only through result and stat
rows (`playerId`).

### player_bio

`player(id)`: names, country, current `owgr`, `rank {rank, statName}`, and `playerBio` (born,
age, height, weight, turnedPro, school, careerEarnings, exemptions ...). The query deliberately
drops the bio's family, personal, birthplace, residence and playsFrom fields: they are personal
info the model does not need, so do not add them back.

## Access evidence: public pages

`fantasygolf.sources.access` (contracts in `docs/design.md`) reads www.pgatour.com's public
pages, not the GraphQL API, so it needs no API key. Each page embeds its data as a Next.js
`__NEXT_DATA__` script; the refresh takes `props.pageProps.dehydratedState.queries` and stores
only the queries the source's kind reads. Everything else on the page is dropped before capture,
including `requestMetadata` (the visitor's IP address) and the 1.8 MB `playerDirectory` on the
ranking page.

| kind | page | query kept | what it holds |
|---|---|---|---|
| `field` | `/tournaments/{season}/{slug}/{id}/field` | `field` | `players` (the published field) and `alternates`, `lastUpdated`, `message`; the slug is ignored by the site |
| `leaderboard` | the event's field page | `leaderboard` | `players[].scoringData` (`position`, `rounds[].display`); `null` before the event |
| `membership` | `/players/priority-rankings` | `priorityRankings` | `tourCode`, `year`, `throughText`, ordered `categories[].players[].playerId` |
| `purse` | `/schedule/{season}` | `schedule` | `tournaments[].purse`: `"$0"` until announced, which is `absent`, never 0 |

Record qualification routes and hard exclusions by hand from edition-specific public publications.
Use the actual document URL. Capture the published rule with `players` when their IDs are known,
or with `players: []` when the rule is published and the qualifying players are still unknown.
Use `membership` only for a route that applies to the entire selected tour ranking. Record an
exclusion only for players explicitly ineligible for that event. For example, a recorded body is
`{"routes": [{"rule": "Coastal Amateur champion exemption", "players": ["99101"]}], "exclusions": []}`.

Record public injury absences, withdrawals and returns as `availability` sources with a source
name, the notice URL and a `replay` list. Add one response per observation with a body such as
`{"player_id": "99101", "kind": "return", "effective_from": "2027-01-12T15:00:00Z"}`.
Use the actual retrieval timestamp in `retrieved_at` and the source's publication timestamp in
`published_at` when known. Set `publication_verified` only with independent corroboration of that
timestamp. Keep public playing status, player ID and effective time. Omit medical details, contact
information, page HTML and unrelated metadata from the local inputs.

Use `"replay": []` for an unchecked or unrecorded source. For a checked page that is inaccessible
or supplies no edition-specific fact, record its actual retrieval timestamp and HTTP status with
`body: null`. Coverage then shows `not_found` for a 404 and `unavailable` for other such checks.

**Politeness.** One request at a time, at least 2 s apart, each URL fetched once per run (the 36
purse sources share one schedule page), up to 3 tries with 2 and 4 s backoff on 429 and 5xx, and
the fetcher's generic User-Agent. A full draft refresh is 38 requests and about 80 s.

**Publication times.** A field page says: "The players have until 5 p.m. ET on the Friday of the
week preceding the tournament to officially commit to playing. The field is released and
published after 5 p.m. ET on that Friday." The deadline is not modelled: a capture before the
release is `absent`, and a capture is available from its `retrieved_at`. A `published_at` moves
evidence earlier only with `publication_verified` (an independent archive), never from this text.

### The draft manifest

`data/manual/access_sources.json` (tracked) holds 109 sources for the 2027 season, built from the
2027 schedule page: a live `field` and a live `purse` source for each of the 36 events, the live
PGA TOUR priority ranking (`tour` `R`, `year` 2027, so the 2026 ranking still on the page on
2026-12-11 is `absent` for 2027), and a `routes` source per event with `"replay": []`, its URL the
event's official site from the schedule (`tournamentSiteUrl`) or its pgatour.com page.

### Local captures (backfill)

`data/evidence/inputs/local_captures.json` (ignored, generated 2026-12-11) replays earlier local
captures read-only, each with its true retrieval time:

- `data/raw/entry-archive/R*.json`: 304 final field pages for 2018 to 2026 events (downloaded
  2026-12-03), already parsed into `listed`, `alternates` and `started`. One `field` and one
  `leaderboard` source per file, `url` the file's page URL, replay
  `[{"retrieved_at": <downloaded>, "status": 200, "file": "../../raw/entry-archive/<id>.json"}]`.
- `data/raw/analytics-schedules/2027.json`: the 2027 schedule downloaded 2026-12-02, one `purse`
  source per event with the live schedule URL, so it is an earlier version of the same source.

A cache file of that shape (`{"url", "downloaded", "data"}`) is parsed from its `data`. Use the
file's `downloaded` as `retrieved_at` (else its mtime); never the event date.

### Refresh procedure

Copy the tracked draft manifest into `data/evidence/inputs/draft.json` (ignored). Keep the live
field, purse and ranking entries. Fill in the routes' `replay` lists and add availability sources
with the public observations above. If the configured route URL differs from the publication,
add a source with the publication's actual URL and retain the configured source's disposition.
Keep source names, event or tour identifiers and URLs stable when adding versions of a source.

```sh
# Local captures, labelled at each season's draft cutoff (all retrospective: captured in 2026).
uv run python -m fantasygolf.sources.access refresh --manifest data/evidence/inputs/local_captures.json \
    --decision-at 2026-01-17T12:00:00-05:00 --output-root data/evidence   # and 2018 ... 2025

# Run the draft refresh now and again before the draft with the same cutoff.
uv run python -m fantasygolf.sources.access refresh --manifest data/evidence/inputs/draft.json \
    --decision-at 2027-01-17T12:00:00-05:00 --output-root data/evidence
```

Until a cutoff has passed (by the wall clock at the run), its frozen selection is provisional:
each rerun captures newer evidence before it and replaces the selection and the cutoff's
`coverage/` and `access/` reports. So run the January 17 refresh now, rerun it as often as needed
before the draft (on the morning of the day, after a late withdrawal or a newly published purse),
always with the draft's start as the cutoff (2027-01-17T12:00:00-05:00 unless the draft time
changes): the last run before the cutoff is the decision record. Once the cutoff has passed the
selection and existing reports are final. A run with a verified backdated publication that
changes the selection exits 1. Use a later cutoff to inspect the revised evidence.

For offline replay, save a copy of the populated manifest beside it, keep all source identities,
and add `"replay": []` to each live entry. Existing replay lists can stay as they are. Run the
same command with that copy and the same store. The empty lists reuse the captured records by
key and URL. For a rehearsal, use a scratch copy of the store instead of the decision store.

### First run (2026-12-11)

`--decision-at 2026-12-11T06:30:00-05:00` (captures 10:46 to 10:48 UTC): 73 `absent` (36
fields not yet published, 36 purses at `$0` in both the 2026-12-02 and 2026-12-11 versions, the
2027 priority ranking not yet published) and 36 `missing` routes; no 404, failure or conflict. The
access report at that cutoff holds 42,972 rows from the archived 2018 to 2026 fields (started
37,686, listed 2,809, alternate 2,477). At each 2018 to 2026 draft cutoff all 644 local-capture
sources are `retrospective`. Not acquired: any event's qualification criteria or exclusions,
and any field version from before an event (no pre-decision archive such as the Wayback Machine
was searched).

### Draft refresh (2026-12-21)

The initial pass against the 109 configured entries (08:56–08:57 UTC) found 31 published purses
and 5 still unknown. All 36 fields and the 2027 priority ranking were `absent`. All 36 route
entries started `missing`, pending review of their public sources. The ignored local manifest and
coverage report hold the subsequent qualification and availability checks.

## Fixtures

Recorded responses live in `tests/fixtures/pgatour/`, each listed in `manifest.json` with the
request that produced it (method, URL, body; never headers) and hand-checked `expect` values.
`tests/fakes.py` (`FixtureClient`) serves them by request, so ingest tests run offline. Bodies
are pretty-printed; `statDetails.rows` and `playerDirectory.players` are trimmed to the first 25
rows (`expect.row_count` 25, `expect.original_row_count` the live count). Schedules, event
results, the catalog and the bio are whole.

| file | family | covers |
|---|---|---|
| `schedule/schedule_2019.json` | schedule | 2018-19 wraparound season, 51 events, starts with the Safeway Open in Oct 2018; Zurich `R2019018` |
| `schedule/schedule_2023.json` | schedule | 2022-23, 61 events including the 2023 fall events; no SIGNATURE tags |
| `schedule/schedule_2024.json` | schedule | first calendar season, 52 events, 8 SIGNATURE, 3 PLAYOFF |
| `event_results/1995_masters_tournament.json` | event_results | the 1990s: Crenshaw, $396,000.00, 86 rows, 0.000 points |
| `event_results/2019_safeway_open.json` | event_results | a 2019 fall event: Tway, $1,152,000.00, 500 pts, 144 rows |
| `event_results/2023_genesis_invitational.json` | event_results | a 2023 designated event ($20M): Rahm, $3,600,000.00, 550 pts |
| `event_results/2024_masters_tournament.json` | event_results | a 2024 major: Scheffler, $3,600,000.00, 750 pts |
| `event_results/2024_zurich_classic.json` | event_results | a team event: 80 teams, Lowry/McIlroy, $1,286,050.00 each |
| `stat_catalog/stat_overview_2024.json` | stat_catalog | the 2024 catalog |
| `season_stat/sg_total_02675_2024.json` | season_stat | SG: Total 2024 (184 rows live) |
| `money_list/official_money_109_1995.json` | money_list | Official Money 1995 (359 rows live) |
| `money_list/official_money_109_2019.json` | money_list | Official Money 2018-19 (265 rows live) |
| `money_list/official_money_109_2024.json` | money_list | Official Money 2024 (245 rows live) |
| `fedex_bonus/fedexcup_bonus_money_02396_2024.json` | fedex_bonus | FedExCup Bonus Money 2024 (239 rows live) |
| `owgr/owgr_186_2024.json` | owgr | OWGR at the end of 2024 (998 rows live) |
| `player_list/player_directory_R.json` | player_list | the PGA TOUR directory (219 players live) |
| `player_bio/player_46046_scottie_scheffler.json` | player_bio | one player's bio |

## International results

The pgatour.com API covers PGA Tour events and its own feeder tours such as the Korn Ferry Tour
(see [Cohort sources](#cohort-sources)), not other circuits. A player who enters majors without
PGA Tour starts (or plays most of a season elsewhere) needs results from the DP World Tour and
other circuits. `src/fantasygolf/sources/international.py` reads them from recorded responses listed in
a source manifest and never fetches anything itself; docs/design.md describes the round schema,
the linkage and the deduplication. Public sporting sources only: no paid feeds, no logins, no
bypassing bot protection, nobody contacted. International earnings are research features and
outcomes, never league points.

### Source manifest

JSON. The real one is tracked at `data/manual/international_sources.json`; the tests use
`tests/fixtures/international/manifest.json` (fictional players).

| field | meaning |
|---|---|
| `min_shared_players` | required: a circuit with fewer linked players than this is reported as weakly connected |
| `identity_links` | the links file, relative to the manifest; optional, and without it nothing is linked |
| `sources` | one entry per results document (one event as one circuit published it) |

Each source:

| field | meaning |
|---|---|
| `id` | the manifest's name for the source; the coverage report uses it |
| `circuit` | the publishing circuit: `DPWT`, `HPT`, `ASIA`, `SUN`, `AUS`, `JGTO`, `LIV`, ... |
| `access` | `public`, or what keeps it from being public (`paid`, `login`) |
| `url` | the public page the results come from; stored as the snapshot's `source_url` |
| `file` | the recorded response, relative to the manifest; `null` until recorded |
| `retrieved_at` | when the response was recorded, ISO 8601 with an offset; required once `file` is set |
| `published_at`, `publication_verified` | optional, with the snapshot store's meaning |
| `disposition` | why the source is not acquired; reported instead of the default reason |
| `status`, `checked_at` | notes for people (`blocked`, `client-rendered`, `paid`, ...); the adapter ignores them |

### Access and dispositions

- A source is acquired only when `access` is `public` and its `file` exists. Acquiring captures
  one `observed` snapshot (`fantasygolf.sources.snapshots`) holding the recorded body as
  `response` and the parsed rounds as `value`.
- Any other `access` is never acquired, even with a file on disk: it is reported unavailable as
  `<access> access: never acquired; only public sources are collected`.
- A public source without its file is reported unavailable as `no recorded response at <file>:
  not acquired`.
- A manifest `disposition` replaces either default, so the report says why in the source's own
  terms (blocked, not attempted, paid).

### Recorded file format

Circuit-local event and player ids, scores in strokes. Recordings of real events belong under
`data/raw/international/` (ignored); the manifest's `file` points there, e.g.
`../raw/international/dpwt_2024_desert_classic.json`.

```json
{
  "event": {"id": "E2024-011", "name": "Highveld Open", "start_date": "2024-03-07",
            "co_sanctioned_with": [{"circuit": "SUN", "event_id": "SS-24-07"}]},
  "rounds": [{"player": {"id": "dp-1001", "name": "Arlo Fennimore"},
              "round": 1, "date": "2024-03-07", "score": 72}]
}
```

`co_sanctioned_with` names the same event in the other circuits' ids. A round whose `player.id`,
`round` or `score` is missing or empty is not an observation; a missing `name` or `date` leaves
that cell empty. Either way the coverage report lists it under `incomplete_records`.

### Identity links

`{"links": [...]}`, each `{circuit, source_player_id, player_id, evidence_url, retrieved_at,
published_at, publication_verified}`: a circuit-local player id, the canonical (PGA Tour) player
id, the public page that ties them together, and when that page was retrieved or verifiably
published. Good evidence names both identities, such as a tour profile linking the PGA Tour
profile or an OWGR player page. A link is never inferred from a name.

### Public acquisition and repair

Use permitted public pages and preserve the access dispositions below. For a JGTO edition,
record the official leaderboard with circuit-local player IDs, round numbers and strokes. Use
dated official round recaps to establish the played date only when the recap identifies the
player and the same event, round and individual score. Keep an unknown date explicit as `null`.
Suspended rounds need evidence for the individual round, independent of the published schedule,
the event start date or the dates established for other players.

An archived public English Wikipedia player page can supply an identity link when its external
links explicitly contain both the matching JGTO and PGA Tour profile IDs. Save the supporting
page and record its URL and retrieval time in the link file. Keep an ambiguous or unsupported
link unresolved. Save the leaderboard, recaps, pages and their raw hashes alongside the normalized
recording, links and manifest under ignored `data/raw/international/`.

The date evidence answers when a round was played. Availability answers when the exact result,
date and link could have been known. Date a repaired recording by the latest retrieval needed to
support its contents. A recap's newsroom timestamp alone does not verify earlier availability of
the combined evidence. Use `publication_verified` only when the archived evidence verifies that
the exact contents were publicly available by `published_at`. Otherwise the repair and links
enter from retrieval and remain retrospective for earlier decisions.

### Source dispositions as of 2026-12-11

Checked 2026-12-11 in two passes of read-only GET requests under a generic User-Agent
(`fantasygolf-research/0.1`). The first requested each site's `robots.txt` and nothing else (ten
requests). The second made seven, about five seconds apart: two to the Wikipedia API, the
pga.org.au `robots.txt`, and four pages on jgto.org. "Not attempted" below means no results page
was ever requested, so whether that source can be read is unknown.

That pass recorded the ISPS HANDA Championship 2024 (25-28 April 2024, co-sanctioned by the
JGTO and the DP World Tour) from jgto.org's server-rendered leaderboards. The recording,
`data/raw/international/jgto_2024_isps_handa_championship.json`, holds 155 players and 442 scored
rounds with JGTO player ids, plus the saved pages and their hashes under
`data/raw/international/responses/`. Both are ignored, so a clean checkout reports the entry as
having no recorded response. The coverage report showed the gaps in the original recording.
The leaderboard supplied no per-player round dates (round 2 was suspended for darkness and
finished the next morning), so every date is empty; two withdrawals and one disqualification carry
no score; the DP World Tour's id for the event is unknown, so `co_sanctioned_with` is empty. It has
no verified publication date, so a decision sees it only from its retrieval on 2026-12-11. That
pass captured no identity links, so every round was unresolved and the report flagged JGTO as
weakly connected (0 shared players).

| circuit | source | status | what was requested on 2026-12-11, and what was seen |
|---|---|---|---|
| JGTO | jgto.org | recorded | `robots.txt` was HTTP 404 (first pass); `/en/news/32735`, `/en/tournament/2920`, its `/leaderboard` and `/leaderboard?round=2` were HTTP 200 server-rendered HTML with every player's round scores; other events not attempted |
| DPWT | europeantour.com | blocked | `robots.txt` only: HTTP 403 Access Denied at the CDN; no results page requested; not bypassed |
| HPT | europeantour.com/hotelplanner-tour | not attempted | never requested; same host as the DP World Tour |
| ASIA | asiantour.com | not attempted | the `robots.txt` request returned an HTML app shell; nothing else requested |
| SUN | sunshinetour.com | not attempted | as the Asian Tour |
| AUS | pga.org.au | AI agents disallowed | `robots.txt` (re-read) allows all agents but disallows ClaudeBot, Claude-Web and anthropic-ai among other AI crawlers, and sets `Content-Signal: search=yes,ai-train=no,use=reference`; this collection is run by an AI agent, so no results page was requested; a person may record by hand |
| LIV | livgolf.com | crawlers disallowed | `robots.txt` (first pass, not re-read) disallows AI and scraping crawlers; nothing else requested |
| OWGR | owgr.com | linkage only | `robots.txt` allows current pages; no page requested; that event pages carry positions and points rather than round scores is prior knowledge, not checked |
| DPWT | en.wikipedia.org | no event articles | the MediaWiki API found no article for ten 2024 DP World Tour event titles, and a search for 2024 titles mentioning "DP World Tour" and "final round" found only season pages and two majors that pgatour.com covers |
| DPWT | DataGolf historical data | paid | the round-level API needs a subscription (prior knowledge, not re-checked); a web search lists public past-results pages, not requested |

### Collecting

```sh
uv run fantasygolf collect-international [--manifest data/manual/international_sources.json] \
    [--snapshots data/raw/snapshots] [--out reports/international] \
    [--decision-at 2026-12-21T23:00:00+09:00]
```

Snapshots default to `<FANTASYGOLF_CACHE>/snapshots` and the report to
`<FANTASYGOLF_REPORTS>/international/international_coverage.json`. Collecting again is safe:
the same recordings capture the same snapshots. `--decision-at` also writes
`international_usable_rounds.json` in the output directory with cutoff-specific circuit counts,
weak-overlap warnings and model-ready rows with provenance. The command reads local recordings.
Tests and CI use fictional fixtures.

For a before-and-after comparison, run the original and expanded private manifests at the same
cutoff with separate snapshot and report directories. Each report selects evidence from its
snapshot directory and the manifest's links file. Compare per-circuit coverage, distinct linked
players and unique `(player_id, event_id, round)` keys in the usable tables. Record removed or
changed rounds separately. Use separate output directories when repeating at an earlier cutoff
to measure what was knowable then.
See [Added-input audit](design.md#added-input-audit) for the reference-round comparison.

## Cohort sources

`fantasygolf.sources.cohorts` collects whole amateur, college and feeder cohorts from public
sporting records: entry lists and class rosters, event results (including Korn Ferry and other
results on this API, through `event_results`), links to PGA TOUR player IDs, and the money list.
A JSON manifest lists them; each is one request through the polite client: a `GET` of its `url`,
or for `pgatour_past_results` one `POST` built from `ENDPOINTS["event_results"]`. No paid sources,
no outside contact. Cohorts can include minors, so only public sporting evidence needed for
linkage and modeling is kept: no contact details, private profiles or birth dates reach any file,
snapshots included. docs/design.md describes the view built from it.

The live backfill against a real manifest is a manual run by the owner, like the live scrape;
tests run only on the recordings in `tests/fixtures/cohorts/` and `tests/fixtures/pgatour/`.

### Local recorded acquisition

1. Normalize the full published roster to `entries` and reconcile distinct player IDs to the
   published field count, including entrants with no score or link. For example, the 2024 NCAA
   championship stroke-play roster and the PGA TOUR University 2024 class ranking define
   separate cohorts. Scope each to its own publication.
2. Normalize listed scores to `rounds` using evidenced round dates. For schedule-verified Korn
   Ferry `pgatour_past_results` recordings, use the edition's closing date as `known_on` when
   only edition dates are available. Use public sporting evidence for `identity` and date each
   link when it was established. Keep recordings, manifests and generated files in local,
   ignored paths.
3. Set `recorded_file` on every supported source to a JSON payload path relative to the
   manifest. Keep the original source `url` or PGA TOUR tournament parameters for provenance.
   With every supported source recorded, collection reads only those files and needs no key.

```python
from pathlib import Path
from fantasygolf.sources.cohorts import collect_cohorts

root = Path("data/raw/cohort-backfill")
report = collect_cohorts(root / "manifest.json", root / "snapshots", root / "view")
```

Recordings imported today use today's retrieval time by default. An earlier source date is a
separate claim. Historical publication requires independent verification in the snapshot store.
Check `view/coverage.json` for roster counts, unavailable or unsupported sources, and linkage
and round gains. A recorded file that cannot be read or decoded is marked `unavailable`.

### Manifest

```json
{"as_of": "2025-06-30",
 "extreme_rookies": ["pgatour:90002"],
 "sources": [
   {"id": "college-class-2024", "kind": "entries", "cohort": "college-2024",
    "circuit": "college", "url": "https://...", "recorded_file": "roster.json"},
   {"id": "college-regional-2024", "kind": "rounds", "circuit": "college", "url": "https://..."},
   {"id": "identity-links", "kind": "identity", "url": "https://..."},
   {"id": "pga-earnings-2026", "kind": "earnings", "url": "https://..."},
   {"id": "masters-2024", "kind": "pgatour_past_results", "tournament_id": "R2024014",
    "year": 20240, "known_on": "2024-04-14", "circuit": "major"},
   {"id": "college-results-site", "kind": "golfstat_results", "url": "https://..."}]}
```

- `as_of`: the view's cutoff date, inclusive.
- `extreme_rookies`: a private selection of PGA TOUR IDs. The report counts them per cohort and
  never names them; no output that names players depends on it.
- `sources`: `id` (unique), `kind`, `url`, `cohort` (required for `entries`) and `circuit`
  (`entries`, `rounds`, `pgatour_past_results`). A `pgatour_past_results` source has no `url`:
  `tournament_id` (any id of the tournament), `year` (the API's integer season, `20240`; see
  Seasons) and `known_on` (the event's closing date, which dates its rounds) are required. A
  bad manifest raises `ValueError` before anything is fetched.
- A `kind` with no adapter (anything but `entries`, `rounds`, `identity`, `earnings` and
  `pgatour_past_results`, e.g. a college results site) needs only an `id`: it is never fetched
  and is reported `unsupported`, so the gap stays visible.
- An `entries` source may declare `expected_players`, the positive integer count independently
  reported for that published list. Coverage shows the expected and observed distinct counts
  alongside `roster_complete`. Lists without a reconciled count have unverified completeness.

With no `client`, live `pgatour_past_results` sources need `PGATOUR_API_KEY` (a `RuntimeError` before
anything is fetched otherwise); a manifest without them never reads it, and the key is sent only
to this API, never to the other sources.

### Payloads

| kind | payload | used for |
|---|---|---|
| `entries` | `{"known_on", "players": [{"id", "name", ...}]}` | members of `cohort` once `known_on <= as_of` |
| `rounds` | `{"event": {"id", "name", "course"}, "players": [{"id", "name", "rounds": [{"round", "date", "score"}]}]}` | normalized rounds dated on or before `as_of` |
| `identity` | `{"links": [{"source_player_id", "pgatour_id", "status": "confirmed" or "candidate", "known_on"}]}` | link states, from links known on or before `as_of` |
| `earnings` | `{"season", "players": [{"pgatour_id", "earnings"}]}` | later outcomes: acquired and stored, never used for membership or rounds |
| `pgatour_past_results` | the `event_results` response: `{"data": {"tournamentPastResults": {"id", "players": [{"player": {"id"}, "rounds": [{"score"}]}]}}}` | normalized rounds: player `pgatour:<player.id>`, event the response `id` (the edition, `R1995014`), round the 1-based position, date the source's `known_on`, course null |

Parsing is strict on structure (objects, lists, IDs, ISO dates, positive integer round numbers,
link status). Before anything is stored, a payload is cut down to the fields above (for rounds,
the player `name` too goes: rows carry IDs); anything else it carries (team, club, birth date,
email, phone, hometown; for past results money, points, country, par-relative scores, seasons,
winners and `teams`) is dropped. A team event (`players` empty, `teams` listed) is acquired with
no individual rounds. A score is stored as a whole number from 45 to 110, including when the
source supplies a numeric string. All other score tokens are stored as null.

### Dispositions

Every manifest source gets one per run, in `coverage.json` with its `status`, `hash` (the
snapshot this run stored), `evidence_hash` (the snapshot the view reads) and `retrieved_at`.

| disposition | when | snapshot stored |
|---|---|---|
| `acquired` | the fetch returns a payload that parses for its kind | the minimized response, state `observed`; `value` `{"disposition", "raw_sha256"}` |
| `unavailable` | a recording cannot be read or decoded, a request fails, or a response carries GraphQL `errors` | no body or remote error text, state `unavailable`, HTTP status in `value` when available |
| `malformed` | the fetch returns a payload that does not parse for its kind | no body (`response` null), state `unavailable`; `value` holds `raw_sha256` and the parse error |
| `unsupported` | the kind has no adapter | none: never fetched; `status` and `hash` null |

`raw_sha256` is the sha256 of the payload as served, in canonical JSON (`json.dumps(payload,
sort_keys=True, separators=(",", ":"), ensure_ascii=False)`, UTF-8): it identifies the full
response without keeping it.

Neither failure contributes or erases anything: the view reads each source's latest `observed`
snapshot, so a source that fails now keeps the rows an earlier run stored, still pointing at that
snapshot's hash. For an `entries` source it reads the latest `observed` snapshot whose roster is
dated on or before `as_of`, so a roster re-dated past the cutoff never erases the membership an
earlier snapshot showed. None of these kinds carries a publication time and the client returns
only the body, so snapshots leave `published_at` null.

### Where it lands

- `snapshot_root`: the snapshot store (docs/design.md) with every retrieval, each response
  minimized as above. Snapshot keys include the manifest source `id` before the kind and URL
  (or tournament ID and year for past results). Keep each source's `id` stable across updates,
  including when renaming its recording. Use distinct IDs for recordings from one published
  page. Replay reads legacy URL-keyed snapshots when they can be attributed to one source. With no
  `client`, the default `PoliteClient`s keep no raw cache at all (no full body is written
  anywhere) and ask the server again on every run. Keep it under `data/raw/`, which git ignores.
- `output_root`: `members.json` (names, IDs and links: an identity review file), `rounds.json` and
  `coverage.json`. Keep it under `reports/` or `data/raw/`, which git ignores.

Nothing is written anywhere else.

## Portable baseline inputs

`src/fantasygolf/research_inputs.py` (`load_inputs`) reads the inputs the baseline needs from an
input root laid out like `data/`, so it can be pointed at a real `data/` directory or at a
synthetic one (the tests build theirs in `tests/test_research_inputs.py`, fictional players). It
reads; it never fetches, and never writes under the input root. docs/design.md specifies the
normalized tables, the coverage report and the identity rules.

### Input-root layout

```
<input root>/
  fantasygolf.duckdb                         the store, opened read-only
  manual/
    tour_departures.csv                      player_id,full_name,known_on,effective_on,event,evidence,url
    tour_graduates.csv                       season,known_on,player_id,name,class_rank,url
    historical_field_corrections.csv         event_id,archive_name,archive_finish,player_id,tour_name,finish,source
    historical_payout_editions.csv           year,event_id,event_name,purse,...,official_total,winner_ids,winner_share,...
    historical_payout_players.csv            year,event_id,event_name,player_id,name,pos,money,source_url
    payout_backfill_editions.csv              event_id,year,start_date,end_date,official_total,winner_ids,source_url,retrieved_at
    identity_overrides.csv                   name,player_id,effective_from,effective_to,evidence_url
    entry_form.xlsx                          the league entry form for the decision
  raw/
    analytics-schedules/<year>.json          a season's PGA TOUR schedule
    pgatour-public/<year>/schedule.json      the same, from the public pages
    developmental/schedule-<year>.json       a season's Korn Ferry Tour schedule
    developmental/<event id>.json            one Korn Ferry Tour board (H2025001.json)
    payout-backfill/<event id>.json           verified v2 payout envelope
    payout-investigation/<event id>.json      official tournament and leaderboard metadata
    entry-archive/<event id>.json             listed and started entrants
```

The raw files are the cache envelope `{"url", "downloaded", "data"}`: `data` is a list of
schedule entries (`tournamentId`, `name`, `year`, `displayDate`, `status`, `purse`,
`standings`, `champions`) or one board (`id`, `players` with `id`, `name`, `position`,
`rounds`).

The v2 payout envelope carries `version`, `id`, `status` and `rows` under `data`. Rows carry
canonical `player_id`, `name`, string `pos` and numeric USD `money`. The schedule supplies dates,
season and purse. The investigation confirms the completed stroke-play edition and the entry archive
confirms the starters. For historical editions without an investigation, the tournament results in
`raw/historical-field-strength/<event id>.json` corroborate positions, money and individual format.
`manual/historical_field_strength_2018_2026.csv` and `manual/historical_field_members_2018_2026.csv`
match that field to the published `raw/historical-field-strength/owgr-event-<id>.json`. These fields
can corroborate a listed zero-paid withdrawal or disqualification missed by the starter parser.
A documented winner backed by a reconciled paid total can corroborate a zero-paid winner, as can
a historical results record that identifies the winner as an amateur and confirms zero payment.

The optional `payout_backfill_editions.csv` gives independent paid totals and winner IDs (separated
by `|`), with edition dates, source URL and retrieval timestamp. The loader also checks independent
paid totals and winner IDs in `historical_payout_editions.csv` against its season and source URL,
including when the companion player CSV is missing. Without a documented paid total, the loader
records the advertised-purse check. Missing or contradictory required evidence rejects the repair.
The loader inventories and reports each repair and the sources it reads for validation. When a
retained archive board exactly matches a repair reconciled to the cent, `coverage.csv` records the
verification under the edition ID alongside the repair disposition.

`identity_overrides.csv` holds the dated evidence that a published name means one player id:
`effective_from` and `effective_to` are ISO dates, inclusive, and a blank `effective_to` is
open-ended; `evidence_url` is the public page (a player profile) that shows it. A contemporary
player who shares a name with a historical one needs an open-ended row from the date he became
the one the name means. It replaces the overrides the reference reader kept in code.

For private runs, use one ignored root per season, such as
`data/private/research/<season>/inputs/`, with the `run.json` beside `inputs/`. Link the
database, raw cache and shared manual sources into the input layout as needed. Create
`manual/entry_form.xlsx` as a symlink to the season's original workbook so `read_groups`
reads its 20 group dropdowns in place. Keep the complete overrides CSV for that root at
`manual/identity_overrides.csv` inside the ignored layout. The loader reads a single overrides
file per root. Keep private mappings and validation outputs under `data/private/` or `reports/`.

`load_inputs(..., decision_date="2024-01-17")` resolves each form name using the distinct
player id covered by the inclusive override windows on that calendar day. A gap or disagreeing
ids leaves the name unresolved and records the reason in coverage. Undated calls use the
open-ended override convention. Payout rows use their event's schedule start date or the full
season when the schedule date is missing.

For the private form check, record the candidate count against 134 and the groups against 1–20
for each 2024–2027 workbook, and itemize discrepancies and unresolved names locally. Use January
17 at noon Eastern as the provisional 2027 cutoff and the access refresh's January 17 heuristic
for 2024–2026, whose actual decision dates are unverified. The 2024 workbook was last saved in
December 2026, so the available file cannot establish its contents at the 2024 draft.

For a 2027 run set `target_season` to `2027` and `cutoff` to `2027-01-17T12:00:00-05:00`.
The annual fit uses seasons through 2026. For departures and graduates, the dated CSV columns
accept ISO calendar dates or timestamps with a UTC offset in explicit-target runs. A timestamp
without an offset is rejected even at midnight. Timestamps are converted to the cutoff's offset
for comparison. Date-only evidence is available at day precision, including on the local cutoff
date. Feeder boards are dated by the event's closing day and retain their prior-year lags.

### Where each table comes from

| normalized table | source |
|---|---|
| `schedules` | every `raw/analytics-schedules/<year>.json`, then every `raw/pgatour-public/<year>/schedule.json` (an event id in both keeps the first); purses from `historical_payout_editions.csv` where it has one |
| `skill` | `main.season_stats`, stats 02567, 02568, 02569, 02564, 02675, measures `AVG` and `MEASURED ROUNDS` |
| `players` | `main.players` |
| `identity` | `main.player_xref`, `identity_overrides.csv`, `historical_field_corrections.csv` |
| `status` | `tour_departures.csv` |
| `graduates` | `tour_graduates.csv` |
| `developmental` | the completed `H` events of every `raw/developmental/schedule-<year>.json` (closing date, champions) and each event's `raw/developmental/<event id>.json` board |
| `payouts` | reviewed historical payout boards first, then complete audited archive boards or verified backfills, with `main.results` only for editions outside the archive and selected boards |
| `fields` | `payouts` |
| `groups` | `entry_form.xlsx`, ids from `identity_overrides.csv` and `main.players` |

### When a source is missing

Every missing source gets a `missing` coverage row and contributes no rows; nothing is
zero-filled and nothing raises.

| missing | effect |
|---|---|
| `fantasygolf.duckdb` | every table below is `missing` with no row count; it is never created |
| `main.players` | `players` is empty and no name resolves by directory match |
| `main.player_xref` | `identity` has no `xref` rows |
| `main.events` or `main.results` | no `results` rows in `payouts` |
| `main.season_stats` | `skill` is empty |
| `pga_archive.tournament_results` | no `archive` rows in `payouts`; field corrections are not checked |
| `tour_departures.csv`, `tour_graduates.csv` | `status`, `graduates` are empty |
| `historical_field_corrections.csv` | archive rows without an id resolve by override or name only |
| `historical_payout_editions.csv` | the boards cannot be reconciled, so they are not applied (the boards file's coverage row says so); schedule purses are as published |
| `historical_payout_players.csv` | the ordinary archive, backfill and results selection applies, with purses and independent paid totals still available from the edition CSV |
| a payout backfill or required evidence | no `verified backfill` rows for that edition; the archive's fallback guard still applies |
| `identity_overrides.csv` | names resolve by directory match only, so namesakes stay unresolved |
| `entry_form.xlsx` | `groups` is empty |
| a schedule year | that season has no schedule rows and its payout rows are dated by season; with no schedule file at all, one `missing` row names the pattern |
| every developmental schedule | `developmental` is empty; one `missing` row names the pattern |
| a developmental board | that event contributes no rows; a board present but unverified is `present` with 0 rows and the reason in `detail` |

Contradictory hand-maintained data is different from missing data and raises `ValueError`
(docs/design.md, Read-only rules). The PGA TOUR Q-School finals boards
(`raw/developmental/R<year>088.json`) are not read: the reference pipeline dated them by hand.

## League records

The league's own records come from the owner's local files, never from the web: no participant
is contacted, nothing is bought and no site is logged into. `src/fantasygolf/league_intake.py`
(`intake_league`; docs/design.md, League intake) reads them in place through an input manifest,
and `data/manual/league_search_ledger.csv` dates every search for them, found or not.

### Where they live

The workbooks stay where the owner keeps them: the season files in the main checkout's
`data/manual/` (git ignores `data/manual/*.xlsx`) and the 2027 entry form and intro document in
its root (git ignores root-level `*.xlsx` and `*.docx`). They are never copied, modified or
staged. Everything that names a participant lives under `data/private/` (ignored): the local
manifest `data/private/league/manifest.json`, any
hand-transcribed roster or swap CSV (`data/private/league/rosters/...`) and the entrant mapping
`data/private/league/entrants.csv`. The bundle goes to `data/evidence/league/` (ignored):

```
uv run python -m fantasygolf.league_intake \
  --manifest data/private/league/manifest.json --output-root data/evidence/league
```

A public search may recover a form; that does not make its participants publishable. Fixtures
are synthetic (`tests/fixtures/league/`).

### Input manifest

```json
{
  "seasons": [2024, 2025],
  "private_root": ".",
  "records": [
    {"season": 2025, "artifact": "entry_form", "path": "../../manual/KFGL Entry Form 2025.xlsx",
     "version": "KFGL Entry Form 2025", "source_date": "2024-12-22"},
    {"season": 2024, "artifact": "roster", "path": "rosters/regular_2024.csv",
     "source_date": "2024-01-20",
     "columns": {"entrant": "Team Owner", "slot": "Group", "player": "Selection"}}
  ]
}
```

Paths are relative to the manifest's directory, the input root; `private_root` is too. A record
has `season` (one of `seasons`), `artifact`, `path`, `source_date`, an optional `version` and,
for a CSV record, `columns`. No other key is accepted. Paths and versions are copied into the
bundle, so they must not name participants.

| `artifact` | file | `columns` fields |
|---|---|---|
| `entry_form` | the league's .xlsx form, read by `entry_form.read_groups` (20 group dropdowns) | none |
| `roster` | CSV, one row per entrant and slot of the regular roster | `entrant`, `slot`, `player` |
| `playoff_roster` | CSV, the same for the playoff roster | `entrant`, `slot`, `player` |
| `action` | CSV, one row per swap or wildcard | `entrant`, `slot`, `outgoing`, `incoming`, `effective_on` |
| `rules` | CSV, one row per rule | `rule`, `value` |
| `prizes` | CSV, one row per prize | `phase`, `place`, `amount` |
| `standings` | any file; hashed into the inventory, never read | none |

`columns` maps each field to the file's header. Mapping any other field (`email`, `paid`, a team
name) raises `ValueError`; a column no field maps is dropped as each row is read. A slot reads
as the form prints it (`20*` is group 20). `effective_on` is kept as the source's text and must
be an ISO 8601 date.

### Evidence requirements

- `source_date` is the date of the evidence itself, not of the intake: for a workbook, the date it
  was last saved (its document properties) unless a dated message or post says when it was
  issued. A file saved after its season is still imported, and its `source_date` says so.
- `version` names a form version (`2025-v2`). Two forms listed for one season are competing: the
  season's form is `unresolved` until one record is removed from the manifest by hand.
- Every row keeps `source`, `source_sha256`, `locator` and `source_date`; forms, roster states,
  actions, rules and prizes keep separate coverage rows, so one kind's gap does not hide another.
- An undated swap is an exception, never dated from its record; a missing prize schedule or tie
  rule stays missing, so `prize_estimate` stays unsupported.

### Search ledger

`data/manual/league_search_ledger.csv` (tracked) has one row per season, artifact kind and place
searched: `season`, `artifact`, `location`, `method`, `searched_on`, `disposition`, `detail`. It
covers 2019-2026 (the backtest seasons and the latest) and every artifact kind, plus 2027. It
holds no participant name, e-mail address, phone number or money amount.

| `disposition` | meaning |
|---|---|
| `imported` | found and imported by the intake |
| `inventoried` | found and hashed locally, deliberately not imported (standings: owner names) |
| `unsupported` | found, hashed, but in a shape the intake cannot read (a Word document) |
| `not_found` | searched for and not found |
| `withheld` | found but left unread because it holds nothing but private participant data |

### First search (2026-12-11)

- Local: the main checkout's `data/manual/` and root hold entry forms for 2024 to 2027 (each 20
  groups, 134 candidates; the 2024 file was last saved in December 2026), standings for 2024,
  2025 and the 2026 regular season, and the 2027 intro document (rules and an approximate prize
  split, no payout table). The standings hold team totals and per-event points: no per-team
  roster, no dated swap. Nothing was found for 2019 to 2023, and no rules or prize schedule for
  any past season.
- Public web: five searches on the league name and generic terms (`"KFGL" fantasy golf league`,
  two queries on the league's full name as written in the local 2027 intro document (kept out of
  the repo), `KFGL fantasy golf entry form rules prizes standings`, `"KFGL" golf mulligan playoff
  wildcard standings`) found no page
  about the league. No participant's name or contact detail was searched for.

## Appendix: GraphQL documents

Verbatim, as recorded. `endpoints.py` holds the same strings; if they ever differ, the code and
the fixtures win.

### Schedule (schedule)

```graphql
query Schedule($tourCode: String!, $year: String) { schedule(tourCode: $tourCode, year: $year) { tour seasonYear completed { month year monthSort tournaments { id tournamentName date startDate sortDate sequenceNumber city state country courseName champion championId champions { displayName playerId } championEarnings purse tournamentStatus tourStandingHeading tourStandingValue tournamentCategoryInfo { type label } } } upcoming { month year monthSort tournaments { id tournamentName date startDate sortDate sequenceNumber city state country courseName champion championId champions { displayName playerId } championEarnings purse tournamentStatus tourStandingHeading tourStandingValue tournamentCategoryInfo { type label } } } } }
```

### TournamentPastResults (event_results)

```graphql
query TournamentPastResults($tournamentPastResultsId: ID!, $year: Int) { tournamentPastResults(id: $tournamentPastResultsId, year: $year) { id players { id position player { id firstName lastName shortName displayName amateur country countryFlag } rounds { score parRelativeScore } additionalData total parRelativeScore } teams { teamId position players { id firstName lastName shortName displayName amateur country countryFlag } additionalData total parRelativeScore rounds { score parRelativeScore } } rounds additionalDataHeaders availableSeasons { year displaySeason } winner { id firstName lastName totalStrokes totalScore countryFlag countryName purse displayPoints displayPurse points seed pointsLabel } winningTeam { id firstName lastName totalStrokes totalScore countryFlag countryName purse displayPoints displayPurse points seed pointsLabel } } }
```

### StatOverview (stat_catalog)

```graphql
query StatOverview($tourCode: TourCode!, $year: Int) { statOverview(tourCode: $tourCode, year: $year) { tourCode year categories { category displayName subCategories { displayName stats { statId statTitle } } categoryType } stats { statName tourAvg statId players { statId playerId statTitle statValue playerName rank country countryFlag } } } }
```

### StatDetails (season_stat, money_list, fedex_bonus, owgr)

```graphql
query StatDetails($tourCode: TourCode!, $statId: String!, $year: Int, $eventQuery: StatDetailEventQuery) { statDetails(tourCode: $tourCode, statId: $statId, year: $year, eventQuery: $eventQuery) { __typename tourCode year displaySeason statId statType tournamentPills { tournamentId displayName } yearPills { year displaySeason } statTitle statDescription tourAvg lastProcessed statHeaders rows { ... on StatDetailsPlayer { __typename playerId playerName country countryFlag rank rankDiff rankChangeTendency stats { statName statValue color supportingData supportingDataColor } } ... on StatDetailTourAvg { __typename displayName value } } } }
```

### PlayerDirectory (player_list)

```graphql
query PlayerDirectory($tourCode: TourCode!, $active: Boolean) { playerDirectory(tourCode: $tourCode, active: $active) { tourCode players { id isActive firstName lastName shortName displayName alphaSort country countryFlag playerBio { id education turnedPro age } } } }
```

### Player (player_bio)

```graphql
query Player($playerId: ID!) { player(id: $playerId) { id firstName lastName displayName country countryFlag owgr rank { rank statName } playerBio { heightImperial heightMeters weightImperial weightKilograms age born turnedPro school degree graduationYear careerEarnings pronunciation exemptions { tour description expirationDate } deceased deceasedDate primaryTour } } }
```

## Paid schedules and documented totals

Event scoring (docs/design.md, Event scoring) settles money from a documented paid schedule, not
from the advertised purse: per-position amounts (per partner for a team event), the missed-cut
payment and payments outside the purse (bonus pools), each with the document it comes from in
`evidence`. The audit checks the settled money against the documented paid total for the event,
which can exceed the advertised purse when extra finishers or professionals outside the purse are
paid. Purses for target events come from the publication history at the decision cutoff (the
`purse` source above), falling back to the prior same event and then the prior class mean.

Not yet sourced: real paid schedules, the KFGL treatment of missed-cut payments and the regular
and playoff weights. Until they are, the only paid schedules and rule values are the synthetic
ones in `tests/fixtures/scoring/payouts.json`, and a missing missed-cut rule stays unresolved.
