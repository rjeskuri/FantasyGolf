"""Registered research runs: per-player forecasts and 20-group picks from the portable baseline.

`run` reads a run spec (`run.json`), registers it in a registry directory as `<run_id>/` and
writes `forecasts.csv`, `picks.csv` and `manifest.json` there. A registered run is immutable: run
again, it replays and must reproduce its outputs byte for byte; a changed spec, input file or
model needs a new `run_id`. `reproduce` checks registered runs against frozen reference reports
and writes a discrepancy ledger; `evaluate_runs` scores registered runs against their seasons'
outcomes with `research_evaluation.evaluate`; `register_draws` registers full-field draws
under their identity. docs/design.md (Research runs, Backtest evaluation) documents the spec, the
outputs, the hashes, the labels and the exploratory and prospective status.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from importlib import metadata
from pathlib import Path

import pandas as pd

import fantasygolf
from fantasygolf import (
    baseline_features,
    baseline_models,
    event_scoring,
    pl_forecast,
    season_simulation,
    weekly_choice,
)
from fantasygolf.baseline_features import build_features
from fantasygolf.baseline_models import METHODS, ForecastScope, _describe, forecast
from fantasygolf.entry_form import GROUPS
from fantasygolf.event_draws import KEY, EventDraws
from fantasygolf.picks import rank_tiers
from fantasygolf.research_evaluation import evaluate
from fantasygolf.research_inputs import ARCHIVED, PLAYER_ID, InputBundle, load_inputs
from fantasygolf.sources import access, snapshots

MANIFEST = "manifest.json"
FORECASTS = "forecasts.csv"
PICKS = "picks.csv"
DRAWS = "draws.csv"
COVERAGE = "coverage.csv"
POOLED_EVIDENCE = "pooled-evidence.json"
SHARE_EVIDENCE = {
    baseline_models.POOLED: POOLED_EVIDENCE,
    baseline_models.BOOSTED: "boosted-evidence.json",
    baseline_models.BLEND: "blend-evidence.json",
}
EVENT_FORECASTS = "event_forecasts.csv"
WEEKLY_CHOICES = "weekly_choices.csv"
DRAW_KEY = ("seed", *KEY)  # what picks and policies join draws on
STATUSES = ("exploratory", "prospective")
REQUIRED = ("run_id", "input_root", "method", "cutoff", "seed", "scope")
# Optional labels and their values, the first the default: a run forecasts from its cutoff, and
# its entry form is the season's actual one only when the spec says so.
LABELS = {"timing": ("preseason", "diagnostic"), "evidence": ("proxy", "real")}
EVENT_KEYS = ("event_id", "start_date", "purse", "weight")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
FEATURE_MODE = baseline_features.COMPLETE
PICK_RULE = "max expected_points; equal forecasts to the lower player_id; unresolved never picked"
# What methods must share to be compared, with the season, the scope events and the groups.
SCORING = "KFGL points = money x scope weight at each scope event; a missed cut pays 0"
AVAILABILITY = "candidates: the entry-form names that resolve to a player_id"
PROTOCOL = {"top_k_ties": "inclusive_position"}  # the frozen benchmarks count a T5 in the top 5
TABLES = ("scores", "probabilities", "reliability", "decisions", "common_set", "summary", "pairs")
PACKAGES = ("duckdb", "numpy", "pandas", "scikit-learn", "scipy")
IDENTITY = ("inputs", "model", "rules")  # with the spec; `code` and `environment` are provenance
MODEL_MODULES = (baseline_features, baseline_models)
# Reviewed source revisions that preserve the pinned main's portable behavior.
MAIN_BASELINE_MODELS = "a35c15541ffb4b2e595760adc7a5a36310662aecd9b3cbe67854c44879cf780b"
PRE_WEEKLY_BASELINE_MODELS = "3937680cb0a91201eb10ade8baa0fc2e29c6cbdcd38a784b76b4d6842edb6e48"
MAIN_DRAFT_RESEARCH = "80c88f129532c50a22203a9637596c338b52ed66a32e9bcd21c6d3dbe77fd558"
REVIEWED_DRAFT_RESEARCH = "7d56f6f2ea8e346f304fce3fbd250aacbc1912dcb51e1dd28b97fb3dcc5a134b"
PORTABLE_MODEL_SOURCES = {
    "0b1029bfec0dba45fa9a0d6f6c6ec669097d456e2e9faf0764ca56c69daad349":
        "41e474bb57151fe6ea93d53e712b11ead5b75de4419dff47a3a3d9c86c4c93ce",
    "e94b1df7c318efdaeeb598c5cabeb6447dbb7aad8e57d0da6297cca12f70f83e": MAIN_BASELINE_MODELS,
}  # fmt: skip
# The frozen reports `reproduce` compares with, and the reference method each ported method
# reproduces; incumbent-v1 reproduces the season model the reference selected before the draft.
REFERENCE_FORECASTS = "kfgl_form_player_forecasts.csv"
REFERENCE_PICKS = "kfgl_form_picks.csv"
REFERENCE_METHODS = {
    "earnings-lag1": "lag1_share_bps",
    "earnings-rolling": "rolling_share_bps",
    "event-base-v1": "event_base",
}
SELECTED = "season_model_selected_before_draft"
RTOL, ATOL = 1e-6, 1e-6
# Full-field simulators a comparison may run, by name. Each takes fields keyed draw_id, event_id,
# player_id: an actual field repeated in every draw (`timing` diagnostic) or preseason joint
# fields from `weekly_choice.sample_fields`, and returns `EventDraws` under the same keys.
SIMULATORS = {
    pl_forecast.ORDERING_VERSION: pl_forecast.simulate_pl,
    season_simulation.ORDERING_VERSION: season_simulation.simulate_season,
}
TOLERANCE = "|reproduced - reference| <= atol + rtol x |reference|, in the reference column's unit"
LEDGER = [
    "run_id", "season", "method", "kind", "group", "entry_name", "player_id",
    "reference", "reproduced", "difference", "status",
]  # fmt: skip


def register_run(spec: dict, root: Path) -> Path:
    """Register `spec` (a `run.json` object with an absolute `input_root`) as `root/<run_id>/`
    and return that directory. The same spec again rewrites nothing; a different spec, input or
    model under a registered `run_id` raises ValueError."""
    record, bundle, _, legacy_model = _prepare(spec, None)
    root = Path(root)
    if _registered(record, root, legacy_model=legacy_model) is None:
        record["status"] = _status(record, bundle, root)
        _write(root / record["run_id"], {MANIFEST: _json({**record, "outputs": {}})})
    return root / record["run_id"]


def register_draws(draws: EventDraws, root: Path, name: str) -> Path:
    """Register full-field draws as `root/<name>/`: `draws.csv` (the results, sorted by
    their identity `DRAW_KEY`), `coverage.csv` and `manifest.json` (mode, seed, key, versions,
    file name -> sha256). The same draws again rewrite nothing; other draws
    under a registered name raise ValueError."""
    if not RUN_ID.fullmatch(name):
        raise ValueError(f"name must match {RUN_ID.pattern}, got {name!r}")
    if draws.seed is None:
        raise ValueError("draws need a seed for registration")
    results = draws.results.assign(seed=int(draws.seed))
    results = results[[*DRAW_KEY, *(c for c in draws.results.columns if c not in DRAW_KEY)]]
    files = {
        DRAWS: _csv(results.sort_values(list(DRAW_KEY), kind="stable")),
        COVERAGE: _csv(draws.coverage.sort_values("event_id", kind="stable")),
    }
    versions = {
        f"{column}s": sorted(results[column].dropna().unique().tolist())
        for column in ("rule_version", "mechanism_version", "ordering_version", "format_version")
        if column in results
    }
    manifest = {
        "name": name,
        "mode": draws.mode,
        "seed": int(draws.seed),
        "key": list(DRAW_KEY),
        **versions,
        "outputs": {file: _sha(data) for file, data in files.items()},
    }
    directory = Path(root) / name
    if (directory / MANIFEST).is_file():
        if json.loads((directory / MANIFEST).read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"draws {name} are registered with other content: use a new name")
        return directory
    if directory.exists():
        raise ValueError(f"{directory} exists but holds no registered draws")
    _write(directory, {**files, MANIFEST: _json(manifest)})
    return directory


def run(manifest: Path, output_dir: Path, *, offline: bool) -> dict:
    """Register (or replay) the run spec in the file `manifest` in the registry `output_dir` and
    return the run's manifest. ValueError when the run cannot register or does not reproduce."""
    if not offline:
        raise ValueError("research runs read only their input root: run them offline")
    path = Path(manifest)
    return _run(json.loads(path.read_text(encoding="utf-8")), path.parent, Path(output_dir))[0]


def reproduce(manifest: Path, output_dir: Path, reference: Path, ledger: Path, *, offline: bool):
    """Run every spec in the file `manifest` (one run spec or a list) as `run` does, compare each
    run's forecasts and picks with the frozen reports in `reference` (read only) and write
    `ledger.csv` (every compared row) and `summary.json` to `ledger`; return the summary."""
    if not offline:
        raise ValueError("research runs read only their input root: run them offline")
    path = Path(manifest)
    specs = _specs(path)
    frozen = pd.read_csv(Path(reference) / REFERENCE_FORECASTS, dtype={"player_id": str})
    frozen_picks = pd.read_csv(Path(reference) / REFERENCE_PICKS)
    frames, runs, checked = [], [], set()
    for spec in specs:
        run_manifest = _run(spec, path.parent, Path(output_dir), mode=baseline_features.INCUMBENT)[
            0
        ]
        directory = Path(output_dir) / run_manifest["run_id"]
        rows, column = _compare(run_manifest, directory, frozen, frozen_picks)
        if column:
            checked |= set(frozen.index[frozen["year"].eq(run_manifest["season"])])
        frames.append(rows)
        runs.append(
            {
                **{key: run_manifest[key] for key in ("run_id", "season", "method", "status")},
                "reference_column": column,
                "forecast_rows": int(rows["kind"].eq("forecast").sum()),
                "pick_rows": int(rows["kind"].eq("pick").sum()),
                **{s: int(rows["status"].eq(s).sum()) for s in ("match", "discrepancy", "missing")},
                "max_abs_difference": _number(rows["difference"].abs().max()),
            }
        )
    rows = pd.concat([f for f in frames if len(f)] or frames[:1], ignore_index=True)
    compared = {run["reference_column"] for run in runs}
    summary = {
        "tolerance": {"rtol": RTOL, "atol": ATOL, "rule": TOLERANCE},
        "reference_forecast_rows": len(frozen),
        "reference_forecast_rows_checked": len(checked),
        "forecast_rows": int(rows["kind"].eq("forecast").sum()),
        "pick_rows": int(rows["kind"].eq("pick").sum()),
        "discrepancies": int(rows["status"].ne("match").sum()),
        "runs": runs,
        "uncompared_columns": [c for c in frozen if "_forecast_" in c and c not in compared],
    }
    _write(Path(ledger), {"ledger.csv": _csv(rows), "summary.json": _json(summary)})
    return summary


def _scoring_evidence(
    bundle: InputBundle, season: int, event_ids
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit the requested editions and return identified payouts from complete boards."""
    coverage = baseline_features.event_coverage(bundle, season=season, event_ids=event_ids)
    coverage = coverage.astype({"payout_complete": bool, "field_complete": bool}).set_index(
        "event_id"
    )
    paid = bundle.labels["payouts"]
    usable = (
        paid["year"].eq(season)
        & paid["event_id"].isin(coverage.index[coverage["payout_complete"]])
        & paid["player_id"].fillna("").str.strip().ne("")
    )
    paid = paid.loc[usable].assign(pos=lambda p: p["pos"].fillna("").str.strip().str.upper())
    return coverage, paid


def _kfgl_money(paid: pd.DataFrame) -> pd.Series:
    """Default KFGL scoring treats missed cuts and DNS as non-earners."""
    return paid["money"].mask(paid["pos"].isin(baseline_features.MISSED_CUT | {"DNS"}), 0.0)


def evaluate_runs(manifest: Path, output_dir: Path, report: Path, *, offline: bool) -> dict:
    """Run every spec in the file `manifest` (one run spec or a list) as `run` does, score each
    run's forecasts and picks against its season's KFGL points in its input root with
    `research_evaluation.evaluate`, write the report's tables and `evaluation.json` to `report`
    and return that summary. Incomplete scopes are listed unscored with their event audit."""
    if not offline:
        raise ValueError("research runs read only their input root: run them offline")
    path = Path(manifest)
    forecasts, groups, runs, seen, scopes, forms = [], [], [], set(), {}, {}
    outcomes_by_season = {}
    audits = []
    cohorts = []
    for spec in _specs(path):
        run_manifest, record, bundle = _run(spec, path.parent, Path(output_dir))
        season, evidence = record["season"], record["evidence"]
        weights = {e["event_id"]: e["weight"] for e in record["scope"]["events"]}
        coverage, paid = _scoring_evidence(bundle, season, weights)
        audits.append(coverage.reset_index().assign(run_id=record["run_id"]))
        scorable = bool(weights and coverage["payout_complete"].all())
        keys = ("run_id", "method", "cutoff", "season", *LABELS, "comparison_key")
        runs.append(
            {
                **{key: record[key] for key in keys},
                "status": run_manifest["status"],
                "events": len(weights),
                "events_with_outcomes": sorted(coverage.index[coverage["payout_complete"]]),
                "scored": scorable,
            }
        )
        if not weights:
            runs[-1]["reason"] = "no events remain after excluding already-started events"
        if not scorable:
            continue
        scored = (record["method"], season, *(record[key] for key in LABELS))
        if scored in seen:
            raise ValueError(f"two runs of {record['method']} score season {season} alike")
        seen.add(scored)
        if scopes.setdefault(season, weights) != weights:
            raise ValueError(f"the runs of season {season} score different events or weights")
        form = bundle.groups.dropna(subset=["player_id"])[["group", "player_id"]]
        pairs = frozenset(zip(form["group"], form["player_id"], strict=True))
        if forms.setdefault((season, evidence), pairs) != pairs:
            raise ValueError(f"the {evidence} runs of season {season} read different entry forms")
        groups.append(form.assign(season=season, evidence=evidence))
        field_known = paid["event_id"].map(coverage["field_complete"])
        finish = pd.to_numeric(paid["pos"].str.removeprefix("T"), errors="coerce")
        board = (
            paid[["event_id", "player_id"]]
            .assign(
                season=season,
                entered=paid["pos"].ne("DNS").where(field_known),
                made_cut=finish.notna().where(field_known),
                finish=finish.astype(float).where(field_known),
                points=_kfgl_money(paid) * paid["event_id"].map(weights),
            )
            .set_index(["event_id", "player_id"])
            .sort_index()
        )
        if not outcomes_by_season.setdefault(season, board).equals(board):
            raise ValueError(f"the runs of season {season} read different outcomes")
        ours = pd.read_csv(
            Path(output_dir) / record["run_id"] / FORECASTS, dtype={"player_id": str}
        )
        diagnostics = SHARE_EVIDENCE.get(record["method"])
        if diagnostics is not None and diagnostics in run_manifest["outputs"]:
            evidence_file = Path(output_dir) / record["run_id"] / diagnostics
            membership = json.loads(evidence_file.read_text(encoding="utf-8"))["evaluation_cohorts"]
            labels = {key: record[key] for key in LABELS}
            cohorts.extend(
                dict(cohort=cohort, player_id=player, season=season, **labels)
                for cohort, players in membership.items()
                for player in players or [None]
            )
        forecasts.append(
            ours[["player_id", "expected_points"]].assign(
                method=record["method"],
                season=season,
                comparison_key=record["comparison_key"],
                **{key: record[key] for key in LABELS},
            )
        )
    if forecasts:
        outcomes = pd.concat(outcomes_by_season.values()).reset_index()
    else:
        # Use the evaluation's normal schemas even when every run failed coverage.
        forecasts.append(
            pd.DataFrame(
                columns=["method", "season", "player_id", "event_id", *LABELS, "comparison_key"]
            )
        )
        outcomes = pd.DataFrame(
            columns=["season", "event_id", "player_id", "entered", "made_cut", "finish", "points"]
        )
        groups.append(pd.DataFrame(columns=["season", "evidence", "group", "player_id"]))
    result = evaluate(
        pd.concat(forecasts, ignore_index=True),
        outcomes,
        pd.concat(groups, ignore_index=True),
        protocol=PROTOCOL,
        cohorts=(
            pd.DataFrame(cohorts, columns=[*LABELS, "season", "player_id", "cohort"])
            if cohorts
            else None
        ),
    )
    blocks = result.decisions.groupby(list(LABELS))["season"].agg(lambda s: sorted(set(s)))
    summary = {
        "protocol": result.protocol,
        "runs": runs,
        "season_blocks": [
            {"timing": timing, "evidence": evidence, "seasons": [int(s) for s in seasons]}
            for (timing, evidence), seasons in blocks.items()
        ],
    }
    files = {f"{name}.csv": _csv(getattr(result, name)) for name in TABLES}
    files[COVERAGE] = _csv(pd.concat(audits, ignore_index=True))
    report = Path(report)
    cohort_file = report / "cohort_scores.csv"
    if result.cohort_scores is not None:
        files[cohort_file.name] = _csv(result.cohort_scores)
    else:
        cohort_file.unlink(missing_ok=True)
    _write(report, {**files, "evaluation.json": _json(summary)})
    return summary


def analysis_of(manifest: Path) -> str | None:
    """The analysis a backtest manifest selects with its top-level `analysis` key; None for a
    run spec or a list of them (a run spec never has that key)."""
    data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    return data.get("analysis") if isinstance(data, dict) and "analysis" in data else None


def _specs(path: Path) -> list:
    """The run specs in the file `path`: one spec or a non-empty list."""
    specs = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(specs, dict) and "analysis" in specs:
        raise ValueError(f"{path} selects the {specs['analysis']!r} analysis, not run specs")
    specs = specs if isinstance(specs, list) else [specs]
    if not specs:
        raise ValueError(f"{path} holds no run spec")
    return specs


def _compare(run_manifest: dict, directory: Path, frozen: pd.DataFrame, frozen_picks: pd.DataFrame):
    """The ledger rows of one run and the reference column it reproduces (None: nothing to
    compare). Every frozen forecast row of its season is compared with the run's forecast in
    that column's unit, and every frozen pick of its season and reference method with its pick."""
    season, method = run_manifest["season"], run_manifest["method"]
    name = REFERENCE_METHODS.get(method)
    if method == baseline_models.INCUMBENT:  # the season model the reference selected
        chosen = frozen_picks["year"].eq(season) & frozen_picks[SELECTED].eq(True)
        name = run_manifest["spec"].get("season_estimator") or next(
            iter(frozen_picks.loc[chosen, "method"].unique()), None
        )
    column = next((c for c in frozen if name and c.startswith(f"{name}_forecast_")), None)
    if column is None:
        return pd.DataFrame(columns=LEDGER), None
    frozen = frozen.loc[frozen["year"].eq(season)]
    ours = pd.read_csv(directory / FORECASTS, dtype={"player_id": str})
    points = ours.set_index("player_id")["expected_points"]
    if column.endswith("_bps"):  # a share of the scope budget, in basis points
        points = (
            points * 1e4 / sum(e["purse"] * e["weight"] for e in run_manifest["scope"]["events"])
        )
    reproduced = frozen["player_id"].map(points)
    difference = reproduced - frozen[column]
    forecasts = frozen[["group", "entry_name", "player_id"]].assign(
        kind="forecast",
        reference=frozen[column],
        reproduced=reproduced,
        difference=difference,
        status=_statuses(reproduced, difference.abs() <= ATOL + RTOL * frozen[column].abs()),
    )
    listed = frozen_picks.loc[frozen_picks["year"].eq(season) & frozen_picks["method"].eq(name)]
    picks = pd.read_csv(directory / PICKS, dtype={"player_id": str}).set_index("group")
    picked = listed["group"].map(picks["entry_name"])
    chosen = listed[["group"]].assign(
        kind="pick",
        reference=listed["pick"],
        reproduced=picked,
        status=_statuses(picked, picked.eq(listed["pick"])),
    )
    rows = pd.concat([forecasts, chosen], ignore_index=True)
    if (
        method == baseline_models.INCUMBENT
        and run_manifest.get("input_profile") == ARCHIVED
        and "season_estimator" not in run_manifest["spec"]
    ):
        selected = run_manifest["selected_estimator"]
        status = "match" if selected == name else "discrepancy"
        columns = ["kind", "reference", "reproduced", "status"]
        rows.loc[len(rows), columns] = ["selection", name, selected, status]
    return rows.assign(run_id=run_manifest["run_id"], season=season, method=method)[LEDGER], column


def _number(value) -> float | None:
    return None if pd.isna(value) else float(value)


def _statuses(reproduced: pd.Series, within: pd.Series) -> pd.Series:
    status = within.map({True: "match", False: "discrepancy"})
    return status.mask(reproduced.isna(), "missing")


def _run(
    spec: dict, base: Path, root: Path, *, mode=FEATURE_MODE
) -> tuple[dict, dict, InputBundle]:
    """The run's manifest (registered, or written now), its record and its inputs."""
    record, bundle, access_rows, legacy_model = _prepare(spec, base, mode=mode)
    registered = _registered(record, root, legacy_model=legacy_model)
    if registered is None:
        record["status"] = _status(record, bundle, root)
    files = _outputs(record, bundle, access_rows)
    directory = root / record["run_id"]
    if registered is not None and registered["hashes"]["model"] == legacy_model:
        files.pop(EVENT_FORECASTS, None)
    digests = {name: _sha(data) for name, data in files.items()}
    if registered is not None and (
        registered["outputs"] or any((directory / name).exists() for name in files)
    ):
        if registered.get("selected_estimator") != record.get("selected_estimator"):
            raise ValueError(f"run {record['run_id']} does not reproduce its season selection")
        if registered["outputs"] != digests or any(
            not (file := directory / name).is_file() or _sha(file.read_bytes()) != digest
            for name, digest in digests.items()
        ):
            raise ValueError(f"run {record['run_id']} does not reproduce its registered outputs")
        return registered, record, bundle
    completed = {**(registered or record), "outputs": digests}
    if "selected_estimator" in record:
        completed["selected_estimator"] = record["selected_estimator"]
    manifest_text = _json(completed)
    _write(directory, {**files, MANIFEST: manifest_text})
    return json.loads(manifest_text), record, bundle


def _prepare(spec: dict, base: Path | None, *, mode=FEATURE_MODE):
    """The run record, loaded inputs, frozen access rows and any compatible older model hash."""
    spec = _validate(spec)
    archived = spec.get("input_profile") == ARCHIVED
    if archived:
        mode = FEATURE_MODE
    target_season = spec.get("target_season")
    cutoff = baseline_features._decision_cutoff(spec["cutoff"], target_season).date()
    # Legacy runs infer the first season starting on or after the cutoff.
    season = target_season or (
        cutoff.year if (cutoff.month, cutoff.day) == (1, 1) else cutoff.year + 1
    )
    root = Path(spec["input_root"])
    if not root.is_absolute():
        if base is None:
            raise ValueError("a relative input_root resolves against its run.json's folder")
        root = base / root
    if not root.is_dir():
        raise ValueError(f"input root {root} is not a directory")
    bundle = load_inputs(
        root,
        decision_date=cutoff.isoformat(),
        require_evidence_offsets=target_season is not None,
        input_profile=spec.get("input_profile"),
    )
    if bundle.groups.empty:
        raise ValueError(f"input root {root} has no entry form to pick from")
    modules = MODEL_MODULES
    if spec["method"] in baseline_models.SHARE_METHODS:
        from fantasygolf import circuit_transfer, pooled_share, round_skill

        modules += (pooled_share, round_skill, circuit_transfer)
    if spec["method"] == baseline_models.WEEKLY:
        modules += (weekly_choice,)
    scope, evidence, access_rows = spec["scope"], None, None
    if "draft_evidence" in spec:
        path = Path(spec["draft_evidence"])
        if not path.is_absolute() and base is None:
            raise ValueError("a relative draft_evidence resolves against its run.json's folder")
        raw, rows, observed = snapshots.read_selection(
            base / path if base else path, spec["cutoff"]
        )
        scope = _draft_scope(spec, bundle, cutoff, observed)
        access_rows = _draft_access(scope, bundle, season, observed)
        selection_coverage = Counter()
        for row in rows:
            head, _, kind = row["key"].partition("/")
            selection_coverage[f"{head if head == 'availability' else kind}:{row['state']}"] += 1
        evidence = {
            "selection_sha256": _sha(raw),
            "snapshot_hashes": sorted({row["hash"] for row in rows if row["hash"]}),
            "selection_coverage": dict(selection_coverage),
            "access_coverage": access_rows["status"].value_counts().to_dict(),
            "purse_coverage": dict(Counter(e["purse_source"] for e in scope["events"])),
            "unresolved_events": [e["event_id"] for e in scope["events"] if e["purse"] is None],
        }
        modules += (sys.modules[__name__], access, snapshots, event_scoring)
    sources = {m.__name__: _sha(Path(m.__file__).read_bytes()) for m in modules}
    if not archived:
        sources = {name: PORTABLE_MODEL_SOURCES.get(sha, sha) for name, sha in sources.items()}
        if evidence is not None:
            # Mask the checksum literal itself so this pins the rest of this file.
            source = Path(__file__).read_bytes().replace(REVIEWED_DRAFT_RESEARCH.encode(), b"", 1)
            if _sha(source) == REVIEWED_DRAFT_RESEARCH:
                sources[__name__] = MAIN_DRAFT_RESEARCH
    package = Path(fantasygolf.__file__).parent
    code = {p.relative_to(package).as_posix(): _sha(p.read_bytes()) for p in package.rglob("*.py")}
    environment = {
        "python": f"{platform.python_implementation()} {platform.python_version()}",
        "platform": f"{sys.platform}-{platform.machine()}",
        "packages": {name: metadata.version(name) for name in PACKAGES},
    }
    source_hashes = dict(zip(bundle.inventory["path"], bundle.inventory["sha256"], strict=True))
    input_identity = (
        source_hashes if evidence is None else [source_hashes, evidence["selection_sha256"]]
    )
    model = {"method": spec["method"], "features": mode, "code": sources}
    profile = {}
    if archived:
        profile = {"input_profile": ARCHIVED, "source_hashes": source_hashes}
        model.update(input_profile=ARCHIVED, season_estimator=spec.get("season_estimator"))
        sources["fantasygolf.research_inputs"] = code["research_inputs.py"]
    hashes = {
        "inputs": _digest(input_identity),
        "model": _digest(model),
        "rules": _digest({"season": season, "scope": scope, "pick": PICK_RULE}),
        "code": _digest(code),
        "environment": _digest(environment),
    }
    form = bundle.groups.dropna(subset=["player_id"])
    comparison = {
        "season": season,
        "cutoff": spec["cutoff"],
        "events": sorted(scope["events"], key=lambda event: event["event_id"]),
        "groups": sorted(
            {(int(g), p) for g, p in zip(form["group"], form["player_id"], strict=True)}
        ),
        "scoring": SCORING,
        "availability": AVAILABILITY,
    }
    if archived:
        comparison.update(profile)
    if evidence is not None:
        comparison["access"] = access_rows.to_dict("records")
        comparison["dispositions"] = scope["dispositions"]
    record = {
        "run_id": spec["run_id"],
        "method": spec["method"],
        "feature_mode": mode,
        "cutoff": spec["cutoff"],
        "season": season,
        "seed": spec["seed"],
        "scope": scope,
        "status": None,
        **{key: spec.get(key, values[0]) for key, values in LABELS.items()},
        **profile,
        "hashes": hashes,
        "comparison_key": _digest(comparison),
        "spec": spec,
    }
    if evidence is not None:
        record["draft_evidence"] = evidence
    legacy_model = None
    if (
        not archived
        and evidence is None
        and sources[baseline_models.__name__] == MAIN_BASELINE_MODELS
        and (target_season is None or spec["method"] in baseline_models.SEASONAL)
    ):
        legacy_sources = {**sources, baseline_models.__name__: PRE_WEEKLY_BASELINE_MODELS}
        legacy_model = _digest({**model, "code": legacy_sources})
    return record, bundle, access_rows, legacy_model


def _draft_scope(spec, bundle, cutoff, observed):
    remaining, dispositions = [], []
    for event in sorted(spec["scope"]["events"], key=lambda e: e["event_id"]):
        if date.fromisoformat(event["start_date"]) <= cutoff:
            dispositions.append({**event, "disposition": "already_started"})
        else:
            remaining.append(event)
    season = spec["target_season"]
    schedules = bundle.features["schedules"]
    calendar = pd.DataFrame(remaining, columns=["event_id", "start_date", "weight", "event_class"])
    prior_season = None if bundle.input_profile == ARCHIVED else season
    target = _describe(calendar, schedules, prior_season=prior_season)
    target = target.drop(columns="event_class").assign(year=season)
    rules = baseline_features._event_rules(schedules)
    playoff = rules["start_date"].where(rules["series"].eq(baseline_features.PLAYOFF))
    boundary = playoff.groupby(rules["year"]).transform("min")
    prior = rules.loc[
        rules["year"].lt(season)
        & rules["end_date"].lt(pd.Timestamp(cutoff))
        & rules["status"].eq("COMPLETED")
        & rules["pointed"]
        & (boundary.isna() | rules["start_date"].lt(boundary))
    ]
    known = pd.concat([_describe(prior, schedules), target], ignore_index=True)
    values = {key: value for key, value in observed.items() if type(value) in (int, float)}
    frozen = known["event_id"].map(lambda e: values.get(f"{e}/purse"))
    frozen = frozen.where(frozen.gt(0) & frozen.lt(math.inf))
    purse = frozen.combine_first(known["purse"])
    known = known.assign(
        purse_usd=purse.where(purse.gt(0) & purse.lt(math.inf)), published_at=spec["cutoff"]
    )
    names = {"year": "season", "series": "event_key", "kind": "event_class"}
    prices = event_scoring.purse_as_of(
        target.rename(columns=names), known.rename(columns=names), spec["cutoff"]
    )
    return {
        "events": [
            {
                **event,
                "purse": None if pd.isna(p.purse_usd) else p.purse_usd,
                "purse_source": p.source,
                "purse_basis": p.basis,
            }
            for event, p in zip(remaining, prices.itertuples(index=False), strict=True)
        ],
        "dispositions": dispositions,
    }


def _draft_access(scope, bundle, season, observed):
    def publication(key):
        value = observed.get(key)
        if key.endswith("/leaderboard"):
            return None
        if key.endswith("/membership") and value and value.get("year") != season:
            return None
        return value

    def source_id(value):
        raw = str(value).strip().removeprefix("pgatour:")
        return raw.zfill(5) if raw.isascii() and raw.isdecimal() else None

    candidates = set(bundle.groups["player_id"].dropna())
    directory = set(bundle.features["players"]["player_id"].dropna())
    links = defaultdict(set)
    for pid in directory | candidates:
        if isinstance(pid, str) and PLAYER_ID.fullmatch(pid) and pid != "pgatour:00000":
            links[pid.removeprefix("pgatour:")].add(pid)
    identity = bundle.features["identity"]
    xref = identity.loc[identity["source"].eq("pgatour")].dropna(subset=["player_id"])
    for row in xref.itertuples():
        links[source_id(row.source_player_id)].add(row.player_id)
    rows = []
    for event in scope["events"]:
        eid, claims = event["event_id"], defaultdict(set)
        for ids, status, _ in access._claims(eid, publication, lambda key: key):
            for raw in ids:
                key = source_id(raw)
                matches = links.get(key, ()) if key else ()
                if len(matches) == 1:
                    pid = next(iter(matches))
                    if pid in candidates:
                        claims[pid].add(status)
        for pid, states in sorted(claims.items()):
            if "excluded" in states and states.intersection({"listed", "alternate"}):
                continue
            status = next(s for s in ("excluded", "listed", "alternate", "possible") if s in states)
            rows.append((pid, eid, status))
    return pd.DataFrame(rows, columns=["player_id", "event_id", "status"])


def _validate(spec) -> dict:
    """A JSON copy of `spec`; ValueError naming the first thing a run spec cannot hold."""
    if not isinstance(spec, dict):
        raise ValueError("a run spec is a JSON object")
    spec = json.loads(json.dumps(spec))
    missing = [key for key in REQUIRED if key not in spec]
    optional = ("status", "target_season", "input_profile", "season_estimator", "draft_evidence")
    unknown = sorted(set(spec) - {*REQUIRED, *optional, *LABELS})
    if missing or unknown:
        raise ValueError(f"run spec: missing {missing}, unknown {unknown}")
    if not isinstance(spec["run_id"], str) or not RUN_ID.fullmatch(spec["run_id"]):
        raise ValueError(f"run_id must match {RUN_ID.pattern}, got {spec['run_id']!r}")
    if not isinstance(spec["input_root"], str):
        raise ValueError("input_root must be a path string")
    if spec["method"] not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {spec['method']!r}")
    if "input_profile" in spec:
        if spec["input_profile"] != ARCHIVED:
            raise ValueError(f"unknown input_profile {spec['input_profile']!r}")
        if spec.setdefault("timing", "diagnostic") != "diagnostic":
            raise ValueError(f"{ARCHIVED} requires diagnostic timing")
    if "season_estimator" in spec and (
        spec.get("input_profile") != ARCHIVED
        or spec["method"] != baseline_models.INCUMBENT
        or spec["season_estimator"] not in baseline_models.SUBMODELS
    ):
        raise ValueError(f"season_estimator requires {ARCHIVED} and an incumbent submodel")
    if not isinstance(spec["seed"], int) or isinstance(spec["seed"], bool):
        raise ValueError(f"seed must be an integer, got {spec['seed']!r}")
    for key, values in {"status": STATUSES, **LABELS}.items():
        if key in spec and spec[key] not in values:
            raise ValueError(f"{key} must be one of {values}, got {spec[key]!r}")
    scope = spec["scope"]
    events = scope.get("events") if isinstance(scope, dict) else None
    if set(scope or ()) != {"events"} or not isinstance(events, list) or not events:
        raise ValueError("scope must be {'events': [...]} with at least one event")
    frozen = "draft_evidence" in spec
    if frozen and (not isinstance(spec["draft_evidence"], str) or not spec["draft_evidence"]):
        raise ValueError("draft_evidence must be a selection path")
    if (frozen or spec["method"] == baseline_models.WEEKLY) and "target_season" not in spec:
        raise ValueError("draft evidence and weekly choice require an explicit target_season")
    keys = set(EVENT_KEYS) - ({"purse"} if frozen else set())
    optional = {"event_class"} if frozen else set()
    seen = set()
    for event in events:
        if not isinstance(event, dict) or set(event) - optional != keys:
            extra = " and may include event_class" if frozen else ""
            raise ValueError(f"every scope event requires {sorted(keys)}{extra}, got {event!r}")
        if "event_class" in event and event["event_class"] not in baseline_models.EVENT_CLASSES:
            raise ValueError(f"event_class must be one of {baseline_models.EVENT_CLASSES}")
        event_id = event["event_id"]
        if (
            not isinstance(event_id, str)
            or not event_id.strip()
            or "/" in event_id
            or event_id == weekly_choice.NO_START
        ):
            raise ValueError(f"scope has an invalid event_id: {event_id!r}")
        if event_id in seen:
            raise ValueError(f"duplicate scope event {event_id}")
        seen.add(event_id)
        date.fromisoformat(event["start_date"])
        numbers = (event[k] for k in keys & {"weight", "purse"})
        if not all(isinstance(n, int | float) and math.isfinite(n) for n in numbers):
            raise ValueError(f"purse and weight must be numbers, got {event!r}")
    if "target_season" in spec and spec["target_season"] is None:
        raise ValueError("target_season must be an integer calendar year")
    return spec


def _registered(record: dict, root: Path, *, legacy_model: str | None) -> dict | None:
    """The registered manifest of `record`'s run_id, None when it is not registered; ValueError
    when it was registered with another spec, inputs, model or rules."""
    directory = root / record["run_id"]
    if not (directory / MANIFEST).is_file():
        if directory.exists():
            raise ValueError(f"{directory} exists but holds no registered run")
        return None
    registered = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    old, new = registered.get("spec", {}), record["spec"]
    changed = [f"spec.{k}" for k in sorted({*old, *new}) if old.get(k) != new.get(k)]
    changed += [
        f"hashes.{k}"
        for k in IDENTITY
        if registered["hashes"].get(k) != record["hashes"][k]
        and not (
            k == "model"
            and legacy_model is not None
            and legacy_model == registered["hashes"].get(k)
        )
    ]
    if changed:
        raise ValueError(
            f"run {record['run_id']} is registered with another {', '.join(changed)}: "
            "register the change under a new run_id"
        )
    return registered


def _status(record: dict, bundle: InputBundle, root: Path) -> str:
    """`exploratory` when the forecast season was inspected (payouts in the inputs, or an
    exploratory run of it in the registry), else `prospective`; a prospective request for an
    inspected season raises ValueError."""
    season = record["season"]
    inspected = bool(bundle.labels["payouts"]["year"].eq(season).any())
    for path in sorted(root.glob(f"*/{MANIFEST}")) if not inspected else ():
        other = json.loads(path.read_text(encoding="utf-8"))
        inspected |= (other.get("season"), other.get("status")) == (season, "exploratory")
    requested = record["spec"].get("status")
    if requested == "prospective" and inspected:
        raise ValueError(f"season {season} was already inspected: it cannot register prospective")
    return requested or ("exploratory" if inspected else "prospective")


def _outputs(record: dict, bundle: InputBundle, access_rows) -> dict[str, bytes]:
    """The run's player, pick and supported event outputs as bytes."""
    groups = bundle.groups
    candidates = tuple(sorted(groups["player_id"].dropna().unique()))
    events = pd.DataFrame(record["scope"]["events"], columns=[*EVENT_KEYS, "event_class"])
    target_season = record["spec"].get("target_season")
    fit_before = (
        record["cutoff"] if target_season is None else date(target_season, 1, 1).isoformat()
    )
    result = forecast(
        build_features(
            bundle,
            decision_at=record["cutoff"],
            mode=record["feature_mode"],
            target_season=target_season,
        ),
        method=record["method"],
        fit_before=fit_before,
        seed=record["seed"],
        inputs=bundle,
        scope=ForecastScope(candidates=candidates, events=events),
        season_estimator=record["spec"].get("season_estimator"),
        access=access_rows,
    )
    if bundle.input_profile == ARCHIVED and result.method == baseline_models.INCUMBENT:
        record["selected_estimator"] = result.selected
    players = result.players[["player_id", "expected_points", "expected_starts", "reason"]]
    files = {FORECASTS: _csv(players), PICKS: _csv(_picks(groups, players))}
    if result.diagnostics is not None:
        files[SHARE_EVIDENCE[record["method"]]] = _json(result.diagnostics).encode("utf-8")
    if record["method"] not in baseline_models.SEASONAL:
        files[EVENT_FORECASTS] = _csv(result.events)
    if result.weekly_choices is not None:
        files[WEEKLY_CHOICES] = _csv(result.weekly_choices)
    return files


def _picks(groups: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """One row per group 1..20 (`group`, `entry_name`, `player_id`, `expected_points`): the
    candidate with the highest expected points, equal forecasts going to the lower player_id.
    A name without a player_id is never picked; a group nobody was forecast for has blanks."""
    listed = groups.dropna(subset=["player_id"]).sort_values(["group", "player_id"], kind="stable")
    tiers = pd.DataFrame(
        {
            "tier": listed["group"],
            "player_id": listed["player_id"],
            "input_name": listed["entry_name"],
        }
    )
    points = players.set_index("player_id")["expected_points"].astype(float)
    ranked = rank_tiers(points.to_numpy()[:, None], list(points.index), tiers)
    top = ranked.loc[ranked["rank"].eq(1) & ranked["projected"]]
    top = top.rename(
        columns={"tier": "group", "input_name": "entry_name", "mean": "expected_points"}
    )
    picks = pd.DataFrame({"group": list(GROUPS)}).merge(
        top[["group", "entry_name", "player_id", "expected_points"]], on="group", how="left"
    )
    return picks


def _csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def _json(data) -> str:
    return json.dumps(data, indent=2) + "\n"


def _digest(data) -> str:
    return _sha(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(directory: Path, files: dict[str, bytes | str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        data = data.encode("utf-8") if isinstance(data, str) else data
        (directory / name).write_bytes(data)
