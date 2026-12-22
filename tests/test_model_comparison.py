"""Offline model comparison contract, exercised with fictional frozen registrations.

Version 1 selects analysis "model_comparison". Paths are relative to the comparison manifest.
Each comparison set declares one season, timing, form evidence, training population, validation
label, resolved groups CSV and a mapping from declared variants to registered run directories
(null means unavailable). Run manifests and output hashes follow research.run. The optional
registered event_forecasts.csv adds research_evaluation event rows, keyed by event_id/player_id.
Cohort CSVs contain season/player_id, with "all" implicit. The outcome CSV uses the evaluator's
shape plus outcome_date. Only dated rows are outcomes, and full-season points require all scoped
events. Sensitivity and added-source audits have separate tables.

ComparisonReport exposes the evaluator's tables with comparison_set and season on per-season
rows, and evidence labels and cohort on evaluation rows. CSVs preserve those names. trial.json
freezes the definition and input identities on first execution. adoption.json and the report's
adoption mapping describe the decision under the registered thresholds. Reserved evidence counts
toward adoption only when the protocol and forecasts were registered before outcomes. A reserved
fold with dated outcomes on first execution is refused.
"""

import hashlib
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from fantasygolf.cli import main

INCUMBENT = "incumbent-v1"
CHALLENGER = "source-added"
UNAVAILABLE = "round-score-v1"
ARCHIVED = "archived-real"
PORTABLE = "portable-real"
DIAGNOSTIC = "actual-field-proxy"
PROXY = "preseason-proxy"
PLAYERS = ("syn-ace", "syn-rookie", "syn-extra", "syn-veteran")
ACE, ROOKIE, EXTRA, VETERAN = PLAYERS
SEASON = 2026
RESERVED = 2031


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def replace_registered_csv(directory: Path, name: str, frame: pd.DataFrame) -> None:
    path = directory / name
    frame.to_csv(path, index=False)
    manifest = directory / "manifest.json"
    registered = read_json(manifest)
    registered["outputs"][name] = sha256(path.read_bytes())
    write_json(manifest, registered)


def snapshot(directory: Path) -> dict[Path, bytes]:
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def row(frame: pd.DataFrame, **keys) -> pd.Series:
    for key, value in keys.items():
        frame = frame.loc[frame[key].eq(value)]
    assert len(frame) == 1, (keys, frame)
    return frame.iloc[0]


def compare(manifest, output_root):
    from fantasygolf.model_comparison import compare_registered_runs

    return compare_registered_runs(manifest, output_root=output_root)


def add_set(
    manifest,
    spec,
    name,
    *,
    season=SEASON,
    population="archived",
    timing="preseason",
    evidence="real",
    validation="inspected",
    events=("open",),
    challenger_wins=False,
    target_cutoff=None,
):
    """Write scored-run artifacts, including one method-only player in the archived population."""
    root = manifest.parent
    first_group = 11 if evidence == "proxy" else 1
    form = [(first_group, pid) for pid in (EXTRA, ROOKIE, ACE)] + [(first_group + 1, VETERAN)]
    groups = f"{name}-groups.csv"
    pd.DataFrame(form, columns=["group", "player_id"]).to_csv(root / groups, index=False)
    cutoff = f"{season - 1}-12-01" if target_cutoff is None else target_cutoff
    scope = {
        "events": [
            {"event_id": event, "start_date": f"{season}-02-{day:02}", "purse": 100, "weight": 1}
            for day, event in enumerate(events, 1)
        ]
    }
    # The legacy research key deliberately has no population label. Distinct populations still
    # need distinct comparison sets even when their form and historical scope are identical.
    identity = [season, form, scope]
    target = {}
    if target_cutoff is not None:
        identity.append(cutoff)
        target["target_season"] = season
    key = sha256(json.dumps(identity, sort_keys=True).encode())
    runs = {}
    for method in (INCUMBENT, CHALLENGER):
        run_id = f"{name}-{method}"
        relpath = Path("registry") / run_id
        directory = root / relpath
        directory.mkdir(parents=True)
        incumbent = method == INCUMBENT
        picked_ace = incumbent != challenger_wins
        points = (70, 30) if picked_ace else (40, 90)
        players = pd.DataFrame(
            {
                "player_id": PLAYERS,
                "expected_points": [*points, 500, 0],
                "points_lo": [60, 25, 450, 0],
                "points_hi": [85, 45, 550, 0],
            }
        )
        top5 = [0.8, 0.9, 0.7, 0.1] if incumbent else [0.6, 0.95, 0.7, 0.2]
        top10 = [0.9, 0.95, 0.9, 0.3] if incumbent else [0.8, 0.98, 0.9, 0.4]
        payout = (50, 10, 70, 0) if incumbent else (65, 5, 50, 0)
        event_rows = pd.DataFrame(
            [
                (event, pid, p_top5, p_top10, dollars * day)
                for day, event in enumerate(events, 1)
                for pid, p_top5, p_top10, dollars in zip(PLAYERS, top5, top10, payout, strict=True)
            ],
            columns=["event_id", "player_id", "p_top5", "p_top10", "expected_official_usd"],
        )
        if not incumbent and population == "archived":
            players = players.loc[players["player_id"].ne(EXTRA)]
            event_rows = event_rows.loc[event_rows["player_id"].ne(EXTRA)]
        tables = {"forecasts.csv": players, "event_forecasts.csv": event_rows}
        for filename, table in tables.items():
            table.to_csv(directory / filename, index=False)
        run_spec = {
            "run_id": run_id,
            "method": method,
            "cutoff": cutoff,
            "seed": 19,
            "scope": scope,
            "timing": timing,
            "evidence": evidence,
            "input_root": "unavailable-in-this-fixture",
        }
        write_json(
            directory / "manifest.json",
            {
                **run_spec,
                "spec": {**run_spec, **target},
                "season": season,
                "status": "prospective" if validation == "reserved" else "exploratory",
                "comparison_key": key,
                "hashes": {
                    **{
                        kind: sha256(f"{run_id}:{kind}".encode())
                        for kind in ("inputs", "model", "training", "preprocessing")
                    },
                    "rules": sha256(json.dumps(scope, sort_keys=True).encode()),
                },
                "outputs": {
                    filename: sha256((directory / filename).read_bytes()) for filename in tables
                },
            },
        )
        runs[method] = relpath.as_posix()
    spec["comparison_sets"].append(
        {
            "id": name,
            "season": season,
            "population": population,
            "timing": timing,
            "evidence": evidence,
            "validation": validation,
            "groups": groups,
            "runs": {**runs, UNAVAILABLE: None},
        }
    )


def outcomes(season, event_id="open", *, day=1, dated=True):
    # Scope points are weighted 1: ace 80, rookie 20, and the omitted winner 100.
    points = [80, 20, 100, 0]
    official = [60, 0, 40, 0] if day == 1 else [75, 0, 25, 0]
    return pd.DataFrame(
        {
            "season": season,
            "event_id": event_id,
            "player_id": PLAYERS,
            "entered": True,
            "made_cut": True,
            "finish": [5, 8, 1, 11],
            "points": points,
            "official_usd": official,
            "bonus_usd": [total - paid for total, paid in zip(points, official, strict=True)],
            "outcome_date": f"{season}-02-{day:02}" if dated else None,
        }
    )


@pytest.fixture
def trial(tmp_path):
    manifest = tmp_path / "comparison.json"
    spec = {
        "analysis": "model_comparison",
        "version": 1,
        "trial_id": "synthetic-trial",
        "protocol": {"top_k_ties": "inclusive_position"},
        "variants": [INCUMBENT, CHALLENGER, UNAVAILABLE],
        "cohorts": {"extreme_rookie": "rookies.csv"},
        "comparison_sets": [],
        "outcomes": "outcomes.csv",
        "inspected_seasons": [2024, 2025, 2026],
        "adoption": {
            "incumbent": INCUMBENT,
            "challenger": CHALLENGER,
            "timing": "preseason",
            "evidence": "real",
            "population": "archived",
            "min_reserved_seasons": 1,
            "min_points_gain": 10,
        },
    }
    pd.DataFrame({"season": [SEASON, RESERVED], "player_id": ROOKIE}).to_csv(
        tmp_path / "rookies.csv", index=False
    )
    outcomes(SEASON).to_csv(tmp_path / spec["outcomes"], index=False)
    return manifest, spec, tmp_path / "report"


def test_backtest_runs_registered_methods_on_identical_keys(trial):
    manifest, spec, output = trial
    add_set(manifest, spec, ARCHIVED)
    add_set(manifest, spec, PORTABLE, population="portable")
    add_set(manifest, spec, DIAGNOSTIC, timing="diagnostic", evidence="proxy")
    add_set(manifest, spec, PROXY, evidence="proxy")
    write_json(manifest, spec)
    args = [
        "backtest",
        "--manifest", str(manifest),
        "--output-dir", str(manifest.parent / "registry"),
        "--report", str(output),
    ]  # fmt: skip

    assert main(args + ["--offline"]) == 0

    decisions = pd.read_csv(output / "decisions.csv").query("cohort == 'all'")
    assert set(
        decisions[
            ["comparison_set", "season", "timing", "evidence", "population", "validation"]
        ].itertuples(index=False, name=None)
    ) == {
        (ARCHIVED, SEASON, "preseason", "real", "archived", "inspected"),
        (PORTABLE, SEASON, "preseason", "real", "portable", "inspected"),
        (DIAGNOSTIC, SEASON, "diagnostic", "proxy", "archived", "inspected"),
        (PROXY, SEASON, "preseason", "proxy", "archived", "inspected"),
    }
    archived = decisions.loc[decisions["comparison_set"].eq(ARCHIVED)]
    assert set(archived[["method", "group"]].itertuples(index=False, name=None)) == {
        (method, group) for method in (INCUMBENT, CHALLENGER) for group in (1, 2)
    }
    assert archived["comparison_key"].notna().all() and archived["comparison_key"].nunique() == 1
    assert set(decisions.loc[decisions["comparison_set"].eq(DIAGNOSTIC), "group"]) == {11, 12}
    assert row(archived, method=INCUMBENT, group=1)["player_id"] == ACE
    assert row(decisions, comparison_set=PORTABLE, method=INCUMBENT, group=1)["player_id"] == EXTRA
    common = pd.read_csv(output / "common_set.csv").query("cohort == 'all'")
    excluded = row(common, comparison_set=ARCHIVED, player_id=EXTRA, group=1)
    assert not excluded["included"] and CHALLENGER in excluded["reason"]

    probabilities = pd.read_csv(output / "probabilities.csv")
    matched = probabilities.query("comparison_set == @ARCHIVED and cohort == 'all'")
    for target in ("p_top5", "p_top10"):
        keys = matched.loc[matched["target"].eq(target), ["method", "event_id", "player_id"]]
        assert set(keys.itertuples(index=False, name=None)) == {
            (method, "open", player)
            for method in (INCUMBENT, CHALLENGER)
            for player in (ACE, ROOKIE, VETERAN)
        }
    scores = pd.read_csv(output / "scores.csv").query("comparison_set == @ARCHIVED")
    primary = scores.query("method == @INCUMBENT and cohort == 'all'")
    for target, metric, expected in (
        ("p_top5", "brier", (0.04 + 0.81 + 0.01) / 3),
        ("p_top10", "brier", (0.01 + 0.0025 + 0.09) / 3),
        ("points", "mae", (10 + 10 + 0) / 3),
        ("points", "coverage", 2 / 3),
    ):
        score = row(primary, season=SEASON, target=target, metric=metric)
        assert (score["n"], score["status"]) == (3, "scored")
        assert score["value"] == pytest.approx(expected)
    for method, target, metric in (
        (INCUMBENT, "p_entry", "brier"),
        (UNAVAILABLE, "points", "mae"),
    ):
        unsupported = row(scores, method=method, target=target, metric=metric, cohort="all")
        assert (unsupported["n"], unsupported["status"]) == (0, "unsupported")
        assert pd.isna(unsupported["value"])

    offline_only = output.with_name("without-offline")
    assert main(args[:-1] + [str(offline_only)]) == 1
    assert not offline_only.exists()


def test_registered_entry_calibration_accepts_native_start_probabilities(trial):
    manifest, spec, output = trial
    add_set(manifest, spec, PORTABLE, population="portable")
    write_json(manifest, spec)
    ledger = outcomes(SEASON)
    veteran = ledger["player_id"].eq(VETERAN)
    ledger = ledger.assign(
        entered=~veteran, made_cut=~veteran, finish=ledger["finish"].mask(veteran)
    )
    ledger.to_csv(manifest.parent / spec["outcomes"], index=False)

    native = (0.9, 0.3, 0.6, 0.2)
    explicit = (0.8, 0.4, 0.7, 0.0)
    events = pd.DataFrame({"player_id": PLAYERS, "event_id": "open"}).assign(
        purse=100,
        weight=1,
        p_start=native,
        conditional_share=0.25,
        points_if_started=25,
        expected_points=[probability * 25 for probability in native],
        reason="",
    )
    runs = spec["comparison_sets"][0]["runs"]
    for method, forecasts in ((INCUMBENT, events.assign(p_entry=explicit)), (CHALLENGER, events)):
        replace_registered_csv(manifest.parent / runs[method], "event_forecasts.csv", forecasts)

    report = compare(manifest, output)
    # Ace, Rookie and Extra entered, and Veteran stayed out.
    for method, expected, brier in ((INCUMBENT, explicit, 0.1225), (CHALLENGER, native, 0.175)):
        score = row(report.scores, method=method, cohort="all", target="p_entry", metric="brier")
        assert (score["n"], score["status"]) == (4, "scored"), method
        assert score["value"] == pytest.approx(brier)
        matched = report.probabilities.query(
            "method == @method and event_id == 'open' and cohort == 'all' and target == 'p_entry'"
        )
        actual = matched.set_index("player_id").reindex(PLAYERS)["forecast"]
        assert actual.tolist() == pytest.approx(expected)


@pytest.mark.parametrize(
    "challenger_has_form_bounds", [True, False], ids=["shared-bounds", "outsider-only-challenger"]
)
def test_registered_intervals_match_only_resolved_form_candidates(
    trial, challenger_has_form_bounds
):
    manifest, spec, output = trial
    spec["protocol"]["interval_level"] = 0.8
    add_set(manifest, spec, PORTABLE, population="portable")
    write_json(manifest, spec)

    outsider = "syn-off-form"
    ledger = outcomes(SEASON)
    ledger.loc[len(ledger)] = dict(
        ledger.iloc[0], player_id=outsider, finish=12, points=80, official_usd=45, bonus_usd=35
    )
    ledger.to_csv(manifest.parent / spec["outcomes"], index=False)

    for method in (INCUMBENT, CHALLENGER):
        directory = manifest.parent / spec["comparison_sets"][0]["runs"][method]
        players = pd.read_csv(directory / "forecasts.csv")
        if method == CHALLENGER and not challenger_has_form_bounds:
            players = players.assign(points_lo=float("nan"), points_hi=float("nan"))
        players.loc[len(players)] = dict(
            player_id=outsider, expected_points=300, points_lo=290, points_hi=310
        )
        replace_registered_csv(directory, "forecasts.csv", players)

        events = pd.read_csv(directory / "event_forecasts.csv")
        events.loc[len(events)] = dict(
            event_id="open", player_id=outsider, p_top5=0.3, p_top10=0.4, expected_official_usd=55
        )
        replace_registered_csv(directory, "event_forecasts.csv", events)

    report = compare(manifest, output)
    # The fifth event row contributes a $10 payout error. Only Ace and Veteran's form bounds hit.
    payout = row(report.payout_errors, method=INCUMBENT, cohort="all", metric="mae")
    assert (payout["support_n"], payout["n"], payout["status"]) == (5, 5, "scored")
    assert payout["value"] == pytest.approx((10 + 10 + 30 + 0 + 10) / 5)
    for method, n in (
        (INCUMBENT, 4),
        (CHALLENGER, 4 if challenger_has_form_bounds else 0),
        (UNAVAILABLE, 0),
    ):
        interval = row(report.interval_coverage, method=method, cohort="all")
        assert (interval["support_n"], interval["n"]) == (n, n), method
        assert interval["status"] == ("scored" if n else "unsupported"), method
        if n:
            assert interval["value"] == pytest.approx(2 / 4)
        else:
            assert pd.isna(interval["value"])


@pytest.mark.parametrize("level", [0.8, None], ids=["declared-level", "legacy-bounds"])
def test_registered_metrics_report_matched_payouts_and_interval_coverage(trial, level):
    manifest, spec, output = trial
    if level is not None:
        spec["protocol"]["interval_level"] = level
    add_set(manifest, spec, ARCHIVED, events=("open", "finale"))
    held_out = "reserved-proxy"
    add_set(
        manifest,
        spec,
        held_out,
        season=RESERVED,
        population="portable",
        evidence="proxy",
        validation="reserved",
    )
    write_json(manifest, spec)

    first = compare(manifest, output)
    trial_path = output / "trial.json"
    frozen = trial_path.read_bytes()
    assert read_json(trial_path)["definition"]["protocol"] == spec["protocol"]
    assert first.protocol == spec["protocol"]
    assert {"payout_errors.csv", "interval_coverage.csv"} <= {
        path.name for path in output.iterdir()
    }

    def assert_metric(score, n, value=None):
        assert (score["n"], score["status"]) == (n, "scored" if n else "unsupported")
        if n:
            assert score["value"] == pytest.approx(value)
        else:
            assert pd.isna(score["value"])

    key = dict(cohort="all", method=INCUMBENT, metric="mae")
    # Only the opener has landed. The incumbent's dollar errors are 10, 10 and 0.
    assert_metric(row(first.payout_errors, comparison_set=ARCHIVED, **key), 3, 20 / 3)
    assert_metric(row(first.payout_errors, comparison_set=held_out, **key), 0)
    assert_metric(
        row(first.interval_coverage, comparison_set=ARCHIVED, cohort="all", method=INCUMBENT), 0
    )

    ledger = manifest.parent / spec["outcomes"]
    pd.concat([outcomes(SEASON, "finale", day=2), outcomes(RESERVED)]).to_csv(
        ledger, mode="a", header=False, index=False
    )
    report = compare(manifest, output)
    assert trial_path.read_bytes() == frozen
    payout, coverage = report.payout_errors, report.interval_coverage
    for name, frame, length in (("payout_errors", payout, 24), ("interval_coverage", coverage, 12)):
        assert len(frame) == length
        pd.testing.assert_frame_equal(pd.read_csv(output / f"{name}.csv"), frame, check_dtype=False)
    if level is None:
        assert coverage["interval_level"].isna().all()
    else:
        assert coverage["interval_level"].eq(level).all()

    # The archived challenger omits Extra in both events. The portable runs both include Extra.
    # The archived season totals for Ace, Rookie, Veteran are 160, 40, 0. The bounds cover 40 and 0.
    # In the one-event reserved season, only Ace and Veteran are covered, out of four players.
    sets = {item["id"]: item for item in spec["comparison_sets"]}
    for name, cohort, incumbent_errors, challenger_errors, covered, players in (
        (ARCHIVED, "all", (10, 10, 0, 25, 20, 0), (5, 5, 0, 55, 10, 0), 2, 3),
        (ARCHIVED, "extreme_rookie", (10, 20), (5, 10), 1, 1),
        (held_out, "all", (10, 10, 30, 0), (5, 5, 10, 0), 2, 4),
        (held_out, "extreme_rookie", (10,), (5,), 0, 1),
    ):
        item = sets[name]
        registered = read_json(manifest.parent / item["runs"][INCUMBENT] / "manifest.json")
        labels = {
            label: item[label]
            for label in ("season", "timing", "evidence", "population", "validation")
        }
        for method, errors in (
            (INCUMBENT, incumbent_errors),
            (CHALLENGER, challenger_errors),
            (UNAVAILABLE, ()),
        ):
            tags = dict(
                comparison_set=name,
                cohort=cohort,
                method=method,
                comparison_key=registered["comparison_key"],
                **labels,
            )
            n = len(errors)
            mae = sum(errors) / n if n else None
            rmse = math.sqrt(sum(error**2 for error in errors) / n) if n else None
            assert_metric(row(payout, metric="mae", **tags), n, mae)
            assert_metric(row(payout, metric="rmse", **tags), n, rmse)
            interval_n = players if level is not None and n else 0
            assert_metric(row(coverage, **tags), interval_n, covered / players)


def test_append_outcomes_does_not_refit_frozen_trial(trial):
    manifest, spec, output = trial
    add_set(manifest, spec, ARCHIVED, events=("open", "finale"))
    write_json(manifest, spec)
    outcome_file = manifest.parent / spec["outcomes"]
    outcomes(SEASON, "finale", dated=False).to_csv(
        outcome_file, mode="a", header=False, index=False
    )
    registry = manifest.parent / "registry"
    original = snapshot(registry)
    definition = manifest.read_bytes()

    first = compare(manifest, output)
    frozen = (output / "trial.json").read_bytes()
    assert set(first.probabilities["event_id"]) == {"open"}
    assert row(first.event_coverage, event_id="finale")["outcome_status"] == "pending"
    assert first.decisions.empty

    outcomes(SEASON, "finale", day=2).to_csv(outcome_file, mode="a", header=False, index=False)
    second = compare(manifest, output)
    assert set(second.probabilities["event_id"]) == {"open", "finale"}
    assert row(second.event_coverage, event_id="finale")["outcome_status"] == "scored"
    assert len(second.probabilities) == 2 * len(first.probabilities)
    decision = row(second.decisions, method=INCUMBENT, group=1, cohort="all")
    assert (decision["points"], decision["regret"]) == (160, 0)
    assert snapshot(registry) == original
    assert (output / "trial.json").read_bytes() == frozen
    assert manifest.read_bytes() == definition

    changed = {**spec, "protocol": {"top_k_ties": "fractional_slot"}}
    write_json(manifest, changed)
    with pytest.raises(ValueError):
        compare(manifest, output)
    assert (output / "trial.json").read_bytes() == frozen
    manifest.write_bytes(definition)

    forecast_file = registry / f"{ARCHIVED}-{INCUMBENT}" / "forecasts.csv"
    forecast_file.write_bytes(forecast_file.read_bytes().replace(b",70,", b",71,", 1))
    with pytest.raises(ValueError):
        compare(manifest, output)


@pytest.fixture
def prospective_trial(trial):
    manifest, spec, output = trial
    add_set(
        manifest,
        spec,
        "prospective",
        season=RESERVED,
        validation="reserved",
        events=("open", "finale"),
        challenger_wins=True,
        # This precedes the opener by the cutoff's calendar date, though UTC is already Feb 1.
        target_cutoff=f"{RESERVED}-01-31T23:30:00-05:00",
    )
    write_json(manifest, spec)
    ledger = manifest.parent / spec["outcomes"]
    outcomes(RESERVED).iloc[:0].to_csv(ledger, index=False)
    return manifest, output, ledger


def test_prospective_timestamp_trial_scores_appended_outcomes(prospective_trial):
    manifest, output, ledger = prospective_trial
    registry = manifest.parent / "registry"
    original = snapshot(registry)

    first = compare(manifest, output)
    frozen = (output / "trial.json").read_bytes()
    assert first.event_coverage.set_index("event_id")["outcome_status"].to_dict() == {
        "open": "pending",
        "finale": "pending",
    }
    assert first.probabilities.empty and first.decisions.empty and first.pairs.empty
    assert first.adoption["reserved_seasons"] == []
    assert first.adoption["reserved_points_gain"] is None
    assert first.adoption["eligible"] is False
    assert first.adoption["production_default"] == INCUMBENT

    pd.concat([outcomes(RESERVED), outcomes(RESERVED, "finale", day=2)]).to_csv(
        ledger, mode="a", header=False, index=False
    )
    second = compare(manifest, output)
    assert second.event_coverage.set_index("event_id")["outcome_status"].to_dict() == {
        "open": "scored",
        "finale": "scored",
    }
    assert set(second.probabilities["event_id"]) == {"open", "finale"}
    pair = row(
        second.pairs, method=CHALLENGER, versus=INCUMBENT, validation="reserved", cohort="all"
    )
    # The challenger takes Ace (80 per event) instead of Rookie (20 per event).
    assert (pair["seasons"], pair["points_diff_mean"], pair["regret_diff_mean"]) == (1, 120, -120)
    assert second.adoption["reserved_seasons"] == [RESERVED]
    assert second.adoption["reserved_points_gain"] == 120
    assert second.adoption["eligible"] is True
    assert second.adoption["production_default"] == INCUMBENT
    assert (output / "trial.json").read_bytes() == frozen
    assert snapshot(registry) == original


@pytest.mark.parametrize(
    ("incumbent_cutoff", "challenger_cutoff"),
    [
        pytest.param("01-31T23:30:00", "01-31T23:30:00", id="naive"),
        pytest.param(None, "01-31T23:45:00-05:00", id="same-date-different-time"),
        pytest.param("02-01T00:30:00+09:00", "02-01T00:30:00+09:00", id="first-event-day"),
        pytest.param("02-02T00:30:00+09:00", "02-02T00:30:00+09:00", id="after-first-event"),
    ],
)
def test_prospective_trial_rejects_invalid_cutoffs(
    prospective_trial, incumbent_cutoff, challenger_cutoff
):
    manifest, output, _ = prospective_trial
    registry = manifest.parent / "registry"
    original = {}
    for method, cutoff in ((INCUMBENT, incumbent_cutoff), (CHALLENGER, challenger_cutoff)):
        if cutoff is None:
            continue
        path = registry / f"prospective-{method}" / "manifest.json"
        original[path] = path.read_bytes()
        registered = read_json(path)
        registered["cutoff"] = registered["spec"]["cutoff"] = f"{RESERVED}-{cutoff}"
        # Keep comparison keys identical to exercise cutoff validation independently.
        write_json(path, registered)

    with pytest.raises(ValueError):
        compare(manifest, output)
    assert not (output / "trial.json").exists()

    # The same trial can be registered once its cutoffs are valid.
    for path, data in original.items():
        path.write_bytes(data)
    report = compare(manifest, output)
    assert row(report.event_coverage, event_id="open")["outcome_status"] == "pending"


def test_mismatched_registered_scopes_cannot_be_paired(trial):
    manifest, spec, output = trial
    add_set(manifest, spec, ARCHIVED)
    write_json(manifest, spec)
    challenger = manifest.parent / "registry" / f"{ARCHIVED}-{CHALLENGER}" / "manifest.json"
    registered = read_json(challenger)
    registered["scope"]["events"][0]["purse"] *= 2
    registered["spec"]["scope"] = registered["scope"]
    registered["comparison_key"] = sha256(b"other purse")
    write_json(challenger, registered)

    with pytest.raises(ValueError):
        compare(manifest, output)


def test_schedule_and_purse_sensitivity_use_aligned_draws(trial):
    manifest, spec, output = trial
    add_set(manifest, spec, ARCHIVED)
    players = [f"syn-sim-{i}" for i in range(8)]
    event_ids = ("open", "rival")
    seed, draws = 29, 24
    pd.DataFrame(
        [(pid, event, 1.0) for pid in players for event in event_ids],
        columns=["player_id", "event_id", "weight"],
    ).to_csv(manifest.parent / "choice-weights.csv", index=False)
    pd.DataFrame({"player_id": players, "strength": range(1, 9)}).to_csv(
        manifest.parent / "strengths.csv", index=False
    )
    spec["sensitivity"] = {
        "comparison_set": ARCHIVED,
        "simulator": "plackett-luce-v1",
        "seed": seed,
        "draws": draws,
        "choice_weights": "choice-weights.csv",
        "no_start_weight": 0,
        "strengths": "strengths.csv",
        "events": [
            {
                "event_id": event,
                "week": "2026-02-02",
                "capacity": len(players),
                "purse_usd": 100,
                "rules": {
                    "version": "synthetic",
                    "event_class": "regular",
                    "weights": {"regular": 2},
                },
                "paid_schedule": [
                    {
                        "kind": "position",
                        "position": pos,
                        "amount_usd": money,
                        "evidence": "fixture",
                    }
                    for pos, money in enumerate([60, 30, 10], 1)
                ],
            }
            for event in event_ids
        ],
        "scenarios": {
            "base": {},
            "larger_purse": {"open": {"purse_usd": 150}},
            "moved_rival": {"rival": {"week": "2026-02-09"}},
        },
    }
    write_json(manifest, spec)
    report = compare(manifest, output)
    scenarios = report.sensitivity_draws
    assert set(scenarios["scenario"]) == {"base", "larger_purse", "moved_rival"}
    draw_key = ["seed", "draw_id", "event_id", "player_id"]
    indexes = {
        name: frame.set_index(draw_key, verify_integrity=True).sort_index()
        for name, frame in scenarios.groupby("scenario")
    }
    base, larger, moved = (indexes[k] for k in ("base", "larger_purse", "moved_rival"))
    for table in indexes.values():
        assert set(table.index.get_level_values("seed")) == {seed}
        assert set(table.index.get_level_values("draw_id")) == set(range(draws))
    pd.testing.assert_index_equal(base.index, larger.index)
    pd.testing.assert_series_equal(base["position"], larger["position"])
    open_rows = base.index.get_level_values("event_id") == "open"
    assert (base.loc[open_rows, "points"] > 0).any()
    assert (base.loc[~open_rows, "points"] > 0).any()
    assert base.loc[base["position"].eq(1), "points"].eq(120).all()
    factor = pd.Series(1.0, index=base.index).mask(open_rows, 1.5)
    pd.testing.assert_series_equal(larger["points"], (base["points"] * factor).rename("points"))
    pd.testing.assert_series_equal(
        larger["eligible_usd"], (base["eligible_usd"] * factor).rename("eligible_usd")
    )

    # No rest, no capacity binds. Each draw has one start per player in the overlapping calendar
    # and one at each event when they are a week apart, regardless of the RNG's choices.
    scenario_player = ["seed", "draw_id", "player_id"]
    base_starts = base.groupby(scenario_player).size()
    moved_starts = moved.groupby(scenario_player).size()
    assert len(base_starts) == draws * len(players)
    assert base_starts.eq(1).all()
    pd.testing.assert_series_equal(moved_starts, 2 * base_starts)
    assert base.index.difference(moved.index).empty
    assert row(report.decisions, method=INCUMBENT, group=1, cohort="all")["points"] == 80
    assert set(report.probabilities["event_id"]) == {"open"}


def test_losing_challenger_does_not_change_default(trial):
    manifest, spec, output = trial
    add_set(manifest, spec, ARCHIVED)
    add_set(manifest, spec, "held-out", season=RESERVED, validation="reserved")
    write_json(manifest, spec)
    registry = manifest.parent / "registry"
    original = snapshot(registry)

    first = compare(manifest, output)
    assert first.adoption["reserved_seasons"] == []
    outcome_file = manifest.parent / spec["outcomes"]
    outcomes(RESERVED).to_csv(outcome_file, mode="a", header=False, index=False)
    report = compare(manifest, output)

    pairs = report.pairs.query("cohort == 'all' and method == @CHALLENGER and versus == @INCUMBENT")
    for validation in ("inspected", "reserved"):
        pair = row(pairs, population="archived", evidence="real", validation=validation)
        assert (pair["seasons"], pair["points_diff_mean"], pair["regret_diff_mean"]) == (1, -60, 60)
    assert report.adoption["inspected_seasons"] == [SEASON]
    assert report.adoption["reserved_seasons"] == [RESERVED]
    assert report.adoption["eligible"] is False
    assert report.adoption["production_default"] == INCUMBENT
    assert read_json(output / "adoption.json") == report.adoption
    assert snapshot(registry) == original


@pytest.mark.parametrize(("min_points_gain", "eligible"), [(10, True), (61, False)])
def test_adoption_requires_preregistered_reserved_evidence(trial, min_points_gain, eligible):
    manifest, spec, output = trial
    add_set(manifest, spec, ARCHIVED, challenger_wins=True)
    add_set(
        manifest, spec, "held-out", season=RESERVED, validation="reserved", challenger_wins=True
    )
    spec["adoption"]["min_points_gain"] = min_points_gain
    write_json(manifest, spec)
    outcome_file = manifest.parent / spec["outcomes"]

    inspected_only = compare(manifest, output)
    pair = row(inspected_only.pairs, method=CHALLENGER, versus=INCUMBENT, cohort="all")
    assert pair["points_diff_mean"] == 60
    assert inspected_only.adoption["eligible"] is False
    assert inspected_only.adoption["reserved_seasons"] == []

    outcomes(RESERVED).to_csv(outcome_file, mode="a", header=False, index=False)
    adoption = compare(manifest, output).adoption
    assert adoption["reserved_seasons"] == [RESERVED]
    assert adoption["eligible"] is eligible
    assert adoption["production_default"] == INCUMBENT
    # The same forecasts and outcomes in a fresh registry have no pre-outcome trial record.
    with pytest.raises(ValueError):
        compare(manifest, output.with_name("unregistered"))


def test_inspected_season_cannot_be_relabelled_reserved(trial):
    manifest, spec, output = trial
    add_set(manifest, spec, ARCHIVED, validation="reserved")
    write_json(manifest, spec)
    # An empty outcomes file and prospective run metadata cannot erase known prior inspection.
    outcomes(SEASON).iloc[:0].to_csv(manifest.parent / spec["outcomes"], index=False)

    with pytest.raises(ValueError):
        compare(manifest, output)


def test_added_source_reports_observed_gains_and_rookie_calibration(trial):
    manifest, spec, output = trial
    add_set(manifest, spec, ARCHIVED)
    # Ace is the only player linking the two circuits. The rookie has two newly observed rounds
    # and one listed-but-unavailable round. The veteran gains no evidence.
    fixture = Path(__file__).parent / "fixtures" / "model_comparison" / "rounds.csv"
    rounds = pd.read_csv(fixture)
    for source in ("base", "added"):
        selected = rounds.loc[rounds["source"].eq(source)].drop(columns="source")
        selected.to_csv(manifest.parent / f"{source}-rounds.csv", index=False)
    spec["source_ablations"] = {
        ARCHIVED: {"base_rounds": "base-rounds.csv", "added_rounds": "added-rounds.csv"}
    }
    write_json(manifest, spec)

    report = compare(manifest, output)

    rook = row(report.source_players, comparison_set=ARCHIVED, player_id=ROOKIE)
    assert (rook["base_observed"], rook["added_observed"], rook["gained_observed"]) == (0, 2, 2)
    assert pd.isna(rook["base_score"]) and rook["added_sd"] > 0
    veteran = row(report.source_players, comparison_set=ARCHIVED, player_id=VETERAN)
    assert veteran["gained_observed"] == 0
    cohort = row(report.source_cohorts, comparison_set=ARCHIVED, cohort="extreme_rookie")
    assert (cohort["players_gaining"], cohort["gained_observed"]) == (1, 2)
    weak = row(report.source_circuits, comparison_set=ARCHIVED, circuit="SYN")
    assert (weak["shared_players"], weak["overlap_status"]) == (1, "weak")
    assert weak["adjustment_sd"] > 0
    rookie_top5 = row(
        report.reliability,
        comparison_set=ARCHIVED,
        season=SEASON,
        cohort="extreme_rookie",
        method=CHALLENGER,
        target="p_top5",
    )
    assert (rookie_top5["n"], rookie_top5["label_mean"]) == (1, 0)
    assert rookie_top5["forecast_mean"] == pytest.approx(0.95)
