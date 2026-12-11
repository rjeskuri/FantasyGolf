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
| `fantasygolf backtest` | planned | Score past projections. |
| `fantasygolf predict` | planned | Project next-year earnings. |
| `fantasygolf trade-check` | planned | Compare a proposed trade. |

## Access evidence

Dated field lists, alternates, the priority ranking, qualification routes and purses are captured into an append-only store, selected at an explicit cutoff and frozen:

```sh
uv run python -m fantasygolf.sources.access refresh --manifest data/manual/access_sources.json \
    --decision-at 2027-01-17T12:00:00-05:00 --output-root data/evidence
```

The cutoff needs a UTC offset. Recorded responses replay offline; sources without them are fetched live from pgatour.com, one page at a time and at least 2 s apart. Each run writes `coverage/` and `access/` CSVs next to the store. Until the cutoff has passed its selection is provisional: run the command now and rerun it as often as needed before the draft; the last run before the cutoff is the decision record, and after it the selection is final. `docs/data-source.md` describes acquisition and the January 17 refresh, `docs/design.md` the evidence contracts.

## Configuration

Paths default under the working directory: `data/fantasygolf.duckdb`, `data/raw`, `reports`; access evidence goes to `data/evidence` (ignored). Override with `FANTASYGOLF_DB`, `FANTASYGOLF_CACHE`, `FANTASYGOLF_REPORTS`.
