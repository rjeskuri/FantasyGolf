"""Registered research runs: per-player forecasts and 20-group picks from the portable baseline.

`run` reads a run spec (`run.json`), registers it in a registry directory as `<run_id>/` and
writes `forecasts.csv`, `picks.csv` and `manifest.json` there. A registered run is immutable: run
again, it replays and must reproduce its outputs byte for byte; a changed spec, input file or
model needs a new `run_id`. `reproduce` checks registered runs against frozen reference reports
and writes a discrepancy ledger. docs/design.md (Research runs) documents the spec, the outputs,
the hashes and the exploratory and prospective status.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
from datetime import date
from importlib import metadata
from pathlib import Path

import pandas as pd

import fantasygolf
from fantasygolf import baseline_features, baseline_models
from fantasygolf.baseline_features import build_features
from fantasygolf.baseline_models import METHODS, ForecastScope, forecast
from fantasygolf.entry_form import GROUPS
from fantasygolf.picks import rank_tiers
from fantasygolf.research_inputs import InputBundle, load_inputs

MANIFEST = "manifest.json"
FORECASTS = "forecasts.csv"
PICKS = "picks.csv"
STATUSES = ("exploratory", "prospective")
REQUIRED = ("run_id", "input_root", "method", "cutoff", "seed", "scope")
EVENT_KEYS = ("event_id", "start_date", "purse", "weight")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
FEATURE_MODE = baseline_features.INCUMBENT
PICK_RULE = "max expected_points; equal forecasts to the lower player_id; unresolved never picked"
PACKAGES = ("duckdb", "numpy", "pandas", "scikit-learn", "scipy")
IDENTITY = ("inputs", "model", "rules")  # with the spec; `code` and `environment` are provenance
MODEL_MODULES = (baseline_features, baseline_models)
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
TOLERANCE = "|reproduced - reference| <= atol + rtol x |reference|, in the reference column's unit"
LEDGER = [
    "run_id", "season", "method", "kind", "group", "entry_name", "player_id",
    "reference", "reproduced", "difference", "status",
]  # fmt: skip


def register_run(spec: dict, root: Path) -> Path:
    """Register `spec` (a `run.json` object with an absolute `input_root`) as `root/<run_id>/`
    and return that directory. The same spec again rewrites nothing; a different spec, input or
    model under a registered `run_id` raises ValueError."""
    record, bundle = _prepare(spec, None)
    root = Path(root)
    if _registered(record, root) is None:
        record["status"] = _status(record, bundle, root)
        _write(root / record["run_id"], {MANIFEST: _json({**record, "outputs": {}})})
    return root / record["run_id"]


def run(manifest: Path, output_dir: Path, *, offline: bool) -> dict:
    """Register (or replay) the run spec in the file `manifest` in the registry `output_dir` and
    return the run's manifest. ValueError when the run cannot register or does not reproduce."""
    if not offline:
        raise ValueError("research runs read only their input root: run them offline")
    path = Path(manifest)
    return _run(json.loads(path.read_text(encoding="utf-8")), path.parent, Path(output_dir))


def reproduce(manifest: Path, output_dir: Path, reference: Path, ledger: Path, *, offline: bool):
    """Run every spec in the file `manifest` (one run spec or a list) as `run` does, compare each
    run's forecasts and picks with the frozen reports in `reference` (read only) and write
    `ledger.csv` (every compared row) and `summary.json` to `ledger`; return the summary."""
    if not offline:
        raise ValueError("research runs read only their input root: run them offline")
    path = Path(manifest)
    specs = json.loads(path.read_text(encoding="utf-8"))
    specs = specs if isinstance(specs, list) else [specs]
    if not specs:
        raise ValueError(f"{path} holds no run spec")
    frozen = pd.read_csv(Path(reference) / REFERENCE_FORECASTS, dtype={"player_id": str})
    frozen_picks = pd.read_csv(Path(reference) / REFERENCE_PICKS)
    frames, runs, checked = [], [], set()
    for spec in specs:
        run_manifest = _run(spec, path.parent, Path(output_dir))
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


def _compare(run_manifest: dict, directory: Path, frozen: pd.DataFrame, frozen_picks: pd.DataFrame):
    """The ledger rows of one run and the reference column it reproduces (None: nothing to
    compare). Every frozen forecast row of its season is compared with the run's forecast in
    that column's unit, and every frozen pick of its season and reference method with its pick."""
    season, method = run_manifest["season"], run_manifest["method"]
    name = REFERENCE_METHODS.get(method)
    if method == baseline_models.INCUMBENT:  # the season model the reference selected
        chosen = frozen_picks["year"].eq(season) & frozen_picks[SELECTED].eq(True)
        name = next(iter(frozen_picks.loc[chosen, "method"].unique()), None)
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
    return rows.assign(run_id=run_manifest["run_id"], season=season, method=method)[LEDGER], column


def _number(value) -> float | None:
    return None if pd.isna(value) else float(value)


def _statuses(reproduced: pd.Series, within: pd.Series) -> pd.Series:
    status = within.map({True: "match", False: "discrepancy"})
    return status.mask(reproduced.isna(), "missing")


def _run(spec: dict, base: Path, root: Path) -> dict:
    record, bundle = _prepare(spec, base)
    registered = _registered(record, root)
    if registered is None:
        record["status"] = _status(record, bundle, root)
    files = _outputs(record, bundle)
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    if registered is not None and registered["outputs"]:
        if registered["outputs"] != digests:
            changed = sorted(n for n in digests if registered["outputs"].get(n) != digests[n])
            raise ValueError(f"run {record['run_id']} does not reproduce {', '.join(changed)}")
        return registered
    manifest_text = _json({**(registered or record), "outputs": digests})
    _write(root / record["run_id"], {**files, MANIFEST: manifest_text})
    return json.loads(manifest_text)


def _prepare(spec: dict, base: Path | None) -> tuple[dict, InputBundle]:
    """The run's record (everything in its manifest but `status` and `outputs`) and inputs."""
    spec = _validate(spec)
    root = Path(spec["input_root"])
    if not root.is_absolute():
        if base is None:
            raise ValueError("a relative input_root resolves against its run.json's folder")
        root = base / root
    if not root.is_dir():
        raise ValueError(f"input root {root} is not a directory")
    bundle = load_inputs(root)
    if bundle.groups.empty:
        raise ValueError(f"input root {root} has no entry form to pick from")
    cutoff = date.fromisoformat(spec["cutoff"])
    # The first season starting on or after the cutoff, as `baseline_models.forecast` reads it.
    season = cutoff.year if (cutoff.month, cutoff.day) == (1, 1) else cutoff.year + 1
    sources = {m.__name__: _sha(Path(m.__file__).read_bytes()) for m in MODEL_MODULES}
    package = Path(fantasygolf.__file__).parent
    code = {p.relative_to(package).as_posix(): _sha(p.read_bytes()) for p in package.rglob("*.py")}
    environment = {
        "python": f"{platform.python_implementation()} {platform.python_version()}",
        "platform": f"{sys.platform}-{platform.machine()}",
        "packages": {name: metadata.version(name) for name in PACKAGES},
    }
    hashes = {
        "inputs": _digest(
            dict(zip(bundle.inventory["path"], bundle.inventory["sha256"], strict=True))
        ),
        "model": _digest({"method": spec["method"], "features": FEATURE_MODE, "code": sources}),
        "rules": _digest({"season": season, "scope": spec["scope"], "pick": PICK_RULE}),
        "code": _digest(code),
        "environment": _digest(environment),
    }
    record = {
        "run_id": spec["run_id"],
        "method": spec["method"],
        "cutoff": spec["cutoff"],
        "season": season,
        "seed": spec["seed"],
        "scope": spec["scope"],
        "status": None,
        "hashes": hashes,
        "spec": spec,
    }
    return record, bundle


def _validate(spec) -> dict:
    """A JSON copy of `spec`; ValueError naming the first thing a run spec cannot hold."""
    if not isinstance(spec, dict):
        raise ValueError("a run spec is a JSON object")
    spec = json.loads(json.dumps(spec))
    missing = [key for key in REQUIRED if key not in spec]
    unknown = sorted(set(spec) - {*REQUIRED, "status"})
    if missing or unknown:
        raise ValueError(f"run spec: missing {missing}, unknown {unknown}")
    if not isinstance(spec["run_id"], str) or not RUN_ID.fullmatch(spec["run_id"]):
        raise ValueError(f"run_id must match {RUN_ID.pattern}, got {spec['run_id']!r}")
    if not isinstance(spec["input_root"], str):
        raise ValueError("input_root must be a path string")
    if spec["method"] not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {spec['method']!r}")
    if not isinstance(spec["seed"], int) or isinstance(spec["seed"], bool):
        raise ValueError(f"seed must be an integer, got {spec['seed']!r}")
    if spec.get("status", "prospective") not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}, got {spec['status']!r}")
    scope = spec["scope"]
    events = scope.get("events") if isinstance(scope, dict) else None
    if set(scope or ()) != {"events"} or not isinstance(events, list) or not events:
        raise ValueError("scope must be {'events': [...]} with at least one event")
    for event in events:
        if not isinstance(event, dict) or set(event) != set(EVENT_KEYS):
            raise ValueError(f"every scope event has exactly {EVENT_KEYS}, got {event!r}")
        date.fromisoformat(event["start_date"])
        if not all(isinstance(event[k], int | float) for k in ("purse", "weight")):
            raise ValueError(f"purse and weight must be numbers, got {event!r}")
    date.fromisoformat(spec["cutoff"])
    return spec


def _registered(record: dict, root: Path) -> dict | None:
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
        f"hashes.{k}" for k in IDENTITY if registered["hashes"].get(k) != record["hashes"][k]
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


def _outputs(record: dict, bundle: InputBundle) -> dict[str, bytes]:
    """`forecasts.csv` and `picks.csv` of the run, as bytes."""
    groups = bundle.groups
    candidates = tuple(sorted(groups["player_id"].dropna().unique()))
    events = pd.DataFrame(record["scope"]["events"], columns=list(EVENT_KEYS))
    result = forecast(
        build_features(bundle, decision_at=record["cutoff"], mode=FEATURE_MODE),
        method=record["method"],
        fit_before=record["cutoff"],
        seed=record["seed"],
        inputs=bundle,
        scope=ForecastScope(candidates=candidates, events=events),
    )
    players = result.players[["player_id", "expected_points", "expected_starts", "reason"]]
    return {FORECASTS: _csv(players), PICKS: _csv(_picks(groups, players))}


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
