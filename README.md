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
| `fantasygolf backtest --manifest RUN_JSON --output-dir DIR --offline --reference DIR` | available | Replay runs of past seasons and check their forecasts and picks against frozen reference reports in a discrepancy ledger. |
| `fantasygolf predict --manifest RUN_JSON --output-dir DIR --offline` | available | Register (or replay) a run: per-player expected points and one pick per entry-form group. |
| `fantasygolf trade-check` | planned | Compare a proposed trade. |

## Research runs

A run spec names the input root (relative to the spec's folder), the method, the cutoff, the seed
and the season's events with purse assumptions and KFGL weights:

```json
{"run_id": "incumbent-2027", "input_root": "../data", "method": "incumbent-v1",
 "cutoff": "2026-12-01", "seed": 0,
 "scope": {"events": [{"event_id": "R2027006", "start_date": "2027-01-15",
                       "purse": 9200000, "weight": 1.0}]}}
```

```sh
uv run fantasygolf predict --manifest runs/incumbent-2027.json --output-dir reports/runs --offline
```

The run registers as `reports/runs/incumbent-2027/` with `forecasts.csv`, `picks.csv` (equal
forecasts go to the lower `player_id`) and `manifest.json` (input, model, rule, code and
environment hashes, output hashes, and `exploratory` or `prospective` status). Running it again
replays it and must reproduce the same bytes; a changed spec, input file or method needs a new
`run_id`. `backtest` takes a list of specs and `--reference DIR` with the frozen
`kfgl_form_player_forecasts.csv` and `kfgl_form_picks.csv`, and writes `ledger.csv` and
`summary.json` to `reports/reproduction` (`--ledger` to change it). `docs/design.md` (Research
runs) has the schemas.

## Access evidence

Dated field lists, alternates, the priority ranking, qualification routes and purses are captured into an append-only store, selected at an explicit cutoff and frozen:

```sh
uv run python -m fantasygolf.sources.access refresh --manifest data/manual/access_sources.json \
    --decision-at 2027-01-17T12:00:00-05:00 --output-root data/evidence
```

The cutoff needs a UTC offset. Recorded responses replay offline; sources without them are fetched live from pgatour.com, one page at a time and at least 2 s apart. Each run writes `coverage/` and `access/` CSVs next to the store. Until the cutoff has passed its selection is provisional: run the command now and rerun it as often as needed before the draft; the last run before the cutoff is the decision record, and after it the selection is final. `docs/data-source.md` describes acquisition and the January 17 refresh, `docs/design.md` the evidence contracts.

## Configuration

Paths default under the working directory: `data/fantasygolf.duckdb`, `data/raw`, `reports`; access evidence goes to `data/evidence` (ignored). Override with `FANTASYGOLF_DB`, `FANTASYGOLF_CACHE`, `FANTASYGOLF_REPORTS`.
