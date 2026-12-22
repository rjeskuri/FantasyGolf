# FantasyGolf

A local pipeline that scrapes pgatour.com history into DuckDB, builds features and projects next-year earnings as a distribution for a tiered fantasy golf league.

## Commands

Run with `uv run fantasygolf ...`.

| Command | Status | What it does |
| --- | --- | --- |
| `fantasygolf --version` | available | Print the version. |
| `fantasygolf scrape` | planned | Fetch pgatour.com history into the raw cache. |
| `fantasygolf collect-international` | available | Capture recorded international results into the snapshot store and write a coverage report. |
| `fantasygolf reconcile` | planned | Reconcile player names across sources. |
| `fantasygolf build-features` | planned | Build model features in DuckDB. |
| `fantasygolf tiers` | planned | Compute the league tiers. |
| `fantasygolf backtest --manifest RUN_JSON --output-dir DIR --offline [--reference DIR]` | available | Score runs of past seasons against their outcomes (probability and payout metrics, paired picks with season-block errors, the common candidate set); with `--reference`, check their forecasts and picks against frozen reference reports in a discrepancy ledger instead; a `fixed_team_replay` manifest replays their frozen picks under explicit league rules, a `policy_replay` manifest replays hold, immediate-swap and wait policies season by season. |
| `fantasygolf predict --manifest RUN_JSON --output-dir DIR --offline` | available | Register (or replay) a run: per-player expected points and one pick per entry-form group. |
| `fantasygolf trade-check --manifest TRADE_JSON --output-dir DIR --offline [--report DIR]` | available | Check a proposed same-group swap against holding over a run's scenarios: expected gain, its spread, the slot's alternatives, the allowances left and the coverage limits. |

## Research runs

A run spec names the input root (relative to the spec's folder), method, cutoff, seed and scope
events with purse assumptions and KFGL weights. Save this single-event example as
`data/private/research/2027/run.json` beside the `inputs/` directory.
[Data sources](docs/data-source.md#portable-baseline-inputs)

```json
{"run_id": "incumbent-2027-draft", "input_root": "inputs", "method": "incumbent-v1",
 "cutoff": "2027-01-17T12:00:00-05:00", "target_season": 2027, "seed": 0, "evidence": "real",
 "scope": {"events": [{"event_id": "R2027002", "start_date": "2027-01-21",
                       "purse": 9200000, "weight": 1.0}]}}
```

```sh
uv run fantasygolf predict --manifest data/private/research/2027/run.json \
    --output-dir reports/runs --offline
```

Noon Eastern on January 17 is the provisional 2027 draft assumption. Supply the remaining-event
scope explicitly while the league's treatment of events already underway is unconfirmed.
The explicit target requires a cutoff with a UTC offset. Form identities use the cutoff's calendar
date, and date-only evidence from the cutoff day is included.
The annual fit uses seasons before 2027. Legacy specs such as `"cutoff": "2026-12-01"` without
`target_season` keep the first season starting on or after that date and use the date as `fit_before`.
An undated `load_inputs` call uses open-ended overrides for form names. Keep private overrides in
the ignored input root and link its `manual/entry_form.xlsx` to the original workbook.
The available 2024 workbook was last saved in December 2026, so it records candidates for a
retrospective check and cannot establish which version was available at that draft.

The run registers as `reports/runs/incumbent-2027-draft/` with `forecasts.csv`, `picks.csv` (equal
forecasts go to the lower `player_id`) and `manifest.json` (input, model, rule, code and
environment hashes, output hashes, `exploratory` or `prospective` status, the `timing` and
`evidence` labels and the `comparison_key`). Running it again replays it and must reproduce the
same bytes; a changed spec, input file or method needs a new `run_id`. Optional spec keys label
the run: `"timing"` is `"preseason"` (the default: forecast at the cutoff) or `"diagnostic"`
(made with hindsight, such as the realized purses), and `"evidence"` is `"proxy"` (the default)
or `"real"` when the input root's `manual/entry_form.xlsx` is that season's actual form.

For a frozen draft run, set `"method": "weekly-choice-v1"` and add `"draft_evidence"` with the
selection JSON path relative to the spec. Keep `target_season` and its offset-aware cutoff, and
supply calendar events with `event_id`, `start_date` and `weight`. An optional `event_class` from
the decision-time calendar (`major`, `signature_or_players`, `additional` or `regular`) sets the
class for purse fallback and forecasts. If omitted, the run infers the class using earlier
editions and the supplied weight. The manifest records events on or before the cutoff date as
`already_started` and resolves remaining purses from the frozen publication, a prior matching
edition, or the latest prior class mean. Unavailable points stay blank. Event methods write
`event_forecasts.csv` with `player_id`, `event_id`, `p_start` and
`expected_points`. Weekly choice also writes `weekly_choices.csv` with a `NO_START` row in each
player-week. Replay with the same offline command and inspect `draft_evidence` in the manifest
for selection, access and purse coverage and unresolved events.

### Backtest

For the 2024–2026 archived benchmark, stage the owner’s source snapshots, independent
coverage lists and reviewed payout dispositions for each form. Use
`"input_profile": "archived-v1"` and the owner’s prior-purse scope in each run spec.
The profile records diagnostic timing and has its own comparison key.
[Archive setup and manifest schema](docs/design.md#archived-training-profile)

```sh
uv run fantasygolf backtest --manifest data/private/archive-runs.json --offline \
    --output-dir reports/archive-runs --reference data/private/frozen --ledger reports/archive-ledger
```

`backtest` registers or replays each run spec and scores it when every edition in its explicit
scope has complete payout evidence.

```sh
uv run fantasygolf backtest --manifest runs/backtest.json --output-dir reports/runs --offline
```

It writes `scores.csv`, `probabilities.csv`, `reliability.csv`, `decisions.csv`,
`common_set.csv`, `summary.csv`, `pairs.csv`, `coverage.csv` and `evaluation.json` to `reports/backtest`
(`--report` to change it):

- `coverage.csv` records each event's payout and starter-field checks and any gap.
  Incomplete runs are listed as unscored in `evaluation.json` and add no metric rows or samples.
  If every run is incomplete, the metric CSVs contain headers only. A documented zero payout
  still scores zero. DNS and missed cuts earn zero KFGL points in the evaluation.
- Metrics: Brier score, log loss and a reliability table for every entry, cut, win, top-5 and
  top-10 probability a method gives; a missing probability is `unsupported`, never a zero. The
  registered methods forecast season points only, so their probabilities are all unsupported.
  Payout MAE and RMSE of the season points against the realized KFGL points (money x weight at
  the scope events), and interval coverage when a method gives an interval, over the same
  candidates as the paired picks (those every compared method forecasts).
- Top-k targets: win is top 1; the registered tie rule is `inclusive_position` (a T5 is in the
  top 5, as the frozen benchmarks counted it); `fractional_slot` shares the slots among the tied
  players instead. Forecasts targeting another rule are refused, never mixed.
- Paired picks: each method's pick per group (highest forecast, equal forecasts to the lower
  `player_id`) on the candidates every compared method forecasts, its realized points and regret
  against the group's best. The unit is the season: means and standard errors are over season
  totals, never over groups or candidates, so three seasons are three draws however many groups
  they hold.
- Matching: methods compared in one season, timing and evidence label must share the comparison
  key (season, events, purse assumptions and weights, entry form, scoring and availability
  rules, and cutoff for an explicit target), else the command exits 1. A candidate one method
  cannot forecast is dropped for all and listed in `common_set.csv` with the methods that lack him.
- Frozen folds: a run is scored on its forecast season, and its models fit on earlier seasons,
  so each scored season is an expanding-window fold.
- Evidence: a season whose payouts were in the inputs is `exploratory`; few seasons have an
  actual entry form (`evidence: real`), so the results describe exploratory evidence, not a
  validated edge.

With `--reference DIR` (the frozen `kfgl_form_player_forecasts.csv` and `kfgl_form_picks.csv`),
`backtest` checks the runs against those reports instead, and writes `ledger.csv` and
`summary.json` to `reports/reproduction` (`--ledger` to change it). `docs/design.md` (Research
runs, Backtest evaluation) has the schemas.

For a local reproduction, use dated season forms where available and label substitute forms
`proxy`. Keep frozen references read-only and the reference and evaluation registries separate.
Use fresh run IDs when inputs change. Check event coverage separately, compare prior purses and
weights, and rerun offline to compare report bytes. [Local reproduction procedure](docs/design.md#local-reproduction).

### Fixed-team replay

A manifest object with `"analysis": "fixed_team_replay"` makes `backtest` replay each run's
frozen picks (`picks.csv`) against its season's audited payouts under every listed rule set,
instead of scoring forecasts:

```json
{
  "analysis": "fixed_team_replay",
  "rules": [
    {"version": "harmonized-1", "basis": "harmonized",
     "calendar": {"R2026001": ["regular", "regular"], "R2026027": ["playoff", "playoff"]},
     "weights": {"regular": 1.0, "playoff": 2.0}, "missed_cut": "ineligible"}
  ],
  "runs": [{"run_id": "replay-2026", "input_root": "inputs", "method": "earnings-lag1",
            "cutoff": "2025-12-01", "seed": 11, "evidence": "real",
            "scope": {"events": [...]}}]
}
```

```sh
uv run fantasygolf backtest --manifest runs/replay.json --output-dir reports/runs --offline
```

It writes `fixed_team.csv` (per run, rule version, phase and group: the pick's points, the
group's best and the regret), `totals.csv` (per phase: points, bounds, completeness, rank) and
`coverage.csv` (per calendar event: available or why not) to `reports/backtest` (`--report` to
change it), byte for byte the same on every replay:

- Rules: `basis` is `historical` or `harmonized` (anything else exits 1); results of different
  rule versions, bases or evidence labels are never compared with each other.
- Failed payout coverage or an unfilled slot leaves the phase total blank, with a lower
  bound from known points and an infinite upper bound. Unfilled slots appear in the group report.
  Ranks need complete opponent totals. The frozen team holds its slots all season.
- Reconciliation: `league_replay.reconcile_envelope` checks a replay against an observed total
  and names each exception (`window_mismatch`, `scope_mismatch`, `rule_mismatch`,
  `unexplained_payment`, `actions_missing`, `outside_envelope`); a PGA-only subtotal is never
  compared with a weighted league total. `docs/design.md` (Fixed-team replay) has the schemas.

### Registered model comparison

`backtest --offline` accepts a version 1 `model_comparison` manifest to score existing
hashed forecasts against a separate outcome CSV. Use `--report` for a directory outside the
registry. A reserved-only trial can start with a header-only outcome CSV. Append dated outcomes
and rerun against the frozen `trial.json`. Reports include matched official-dollar payout errors,
top-five and top-ten calibration, season interval coverage at a declared level, and paired legal
pick points and regret. `adoption.json` records eligibility against the preregistered criteria.
Optional `source_ablations` audit added round evidence and circuit overlap. An optional
`sensitivity` spec writes aligned draws and modeled legal picks for schedule or purse changes.
[Example manifest and evidence rules](docs/design.md#registered-model-comparison)

### Trade check and policy replay

`trade-check` reads a run spec, the season's roster rules (the entry form's groups are the
rules' groups), the entry with its dated prior actions and one proposed trade:

```json
{
  "run": {"run_id": "trade-2027", "input_root": "inputs", "method": "earnings-lag1",
          "cutoff": "2026-12-01", "seed": 11, "scope": {"events": [...]}},
  "rules": {"version": "kfgl-2027", "duplicates": "rejected", "regular_swaps": 2,
            "playoff_swaps": 3, "playoff_wildcards": 1, "wildcard_barred_slot": 19},
  "roster": {"entry": {"1": "pgatour:...", "2": "pgatour:..."},
             "actions": [{"kind": "swap", "slot": 2, "incoming": "pgatour:...",
                          "effective_at": "2027-01-05T00:00:00-05:00",
                          "decision_at": "2027-01-04T12:00:00-05:00"}]},
  "availability": [{"player_id": "pgatour:00001", "kind": "injury",
                    "revealed_at": "2027-01-07T12:00:00-05:00",
                    "effective_from": "2027-01-07T12:00:00-05:00"}],
  "trade": {"kind": "swap", "slot": 1, "incoming": "pgatour:...",
            "effective_at": "2027-01-12T00:00:00-05:00",
            "decision_at": "2027-01-10T12:00:00-05:00"}
}
```

```sh
uv run fantasygolf trade-check --manifest runs/trade.json --output-dir reports/runs --offline
```

It registers (or replays) the run as `predict` does and writes `trade_check.json` to
`reports/trade-check` (`--report` to change it): the expected gain over holding, its sd and 90%
interval, the gain of every legal swap of the traded slot, the allowances left and the limits.
An illegal trade (wrong group, no swap left), a timestamp without a UTC offset, a playoff trade
and a trade decided after the run's last scope event exit 1
and write nothing. A `backtest` manifest
`{"analysis": "policy_replay", "seasons": [...]}`, each season a trade-check manifest whose trade
is ignored, replays `hold`, `immediate` and `wait` against the season's audited payouts and
writes `policy_backtest.csv` (per season, policy and phase: realized points, against hold,
modelled gain, label) and `policy_backtest_summary.csv` (mean and sd by policy, phase and label).
The later of an action's decision and effective times sets its phase and when the holder
changes. Announcements reserve allowances in that phase. Before the first playoff decision,
replay applies predeclared playoff commitments under fresh playoff allowances. Each event credits
the holder at its start.
Incomplete phases leave realized totals and paired gains blank and contribute no seasons to the
summary. The limits report names the events with gaps.

Availability is optional. A revealed and effective `injury` or `withdrawal` can trigger a
`wait` swap. A later applicable `return` restores the original forecast where one exists.
Scenarios use independent draws around registered event forecasts or a labelled season-allocation
approximation. Season allocation requires a known event purse and a positive total weighted
purse. A changed holding with missing forecast coverage leaves its gain unavailable. Trade checks
include announced regular commitments and carry that roster through any remaining playoff events.
The forecast excludes recorded playoff actions, including those already announced.
For a hypothetical entry, supply `rules.basis` as `harmonized` to get `sensitivity`. That label
also applies when a missing action timestamp is set to the supplied timestamp, or to the first
event start when both are missing. Omit rules for `points-only`. Each label has its own summary rows.
`docs/design.md` (Policy replay) has the contracts.

### Prize forecasts

`prize_forecast.evaluate_prizes` puts replayed policy alternatives against the league's
anonymous opponent rosters on the same draws, so shared players score alike for everyone. Points
and prizes are separate objectives: per-draw points come back in every mode, while finish and
prize probabilities need, for every modelled phase, the complete opponent field, an official
prize schedule (approximate introductory language is not one) and a recognized tie rule. The
mode says which: `supported` (observed evidence), `hypothetical` (a sensitivity on supplied
opponents or rules, labelled as such) or `points_only` (evidence missing: prize probabilities are
unavailable, not zero, and `reasons` name what is missing). It computes hypothetical awards
only and never a realized rank. `docs/design.md` (Prize forecasts) has the contract.

## Access evidence

Dated fields, alternates, priority rankings, purses, qualification routes and public player availability notices share an append-only evidence store. Copy `data/manual/access_sources.json` to `data/evidence/inputs/draft.json` and add recorded public evidence there. The tracked manifest can also be used directly for the scheduled PGA TOUR sources.

```sh
uv run python -m fantasygolf.sources.access refresh --manifest data/evidence/inputs/draft.json \
    --decision-at 2027-01-17T12:00:00-05:00 --output-root data/evidence
```

Sources with `replay` use recorded responses. Other sources fetch public PGA TOUR pages at least 2 s apart. Rerun before the draft to update the provisional selection and its `coverage/` and `access/` reports. Once the cutoff passes, those artifacts are immutable. To replay an existing store offline, use a copy of the same manifest with `"replay": []` on every live entry and keep the source names, keys and URLs. See [acquisition and refresh](docs/data-source.md#refresh-procedure) and [the evidence contract](docs/design.md#access-and-purse-evidence-fantasygolfsourcesaccess).

## Configuration

Paths default under the working directory: `data/fantasygolf.duckdb`, `data/raw`, `reports`; access evidence goes to `data/evidence` (ignored). Override with `FANTASYGOLF_DB`, `FANTASYGOLF_CACHE`, `FANTASYGOLF_REPORTS`.
