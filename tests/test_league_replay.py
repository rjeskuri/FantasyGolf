"""Fixed-team replay under explicit league rules: `fantasygolf.league_replay`.

The contract these tests pin (docs/design.md documents it). Every frame is a pandas DataFrame.

    ReplayRules(
        version="harmonized-1",                  # rule version, copied onto every result
        basis="harmonized",                      # historical | harmonized; anything else raises
        calendar={"E1": ("regular", "major")},   # event_id -> (phase, event_class); phase is
                                                 # regular | playoff; other events earn nothing
        weights={"major": 0.75},                 # KFGL points per eligible dollar, by class
        missed_cut="ineligible",                 # eligible | ineligible | None, as EventRules
    )
    FixedTeam(team_id, evidence, slots)  # anonymous id, real | proxy form, slot -> player_id
    ReplayCoverage(opponents=None, field_size=None)
        # opponents: `team_id`, `phase`, `points` (NaN unknown) of the historical field;
        # field_size: how many opponent teams that field has (None: unknown)

`replay_fixed_team(team, event_outcomes, *, rules, coverage) -> ReplayResult`

- `event_outcomes`: audited event money, `event_id`, `player_id`, `kind` (`position` |
  `missed_cut` | `bonus`) and `official_usd` (NaN: the payment is unknown).
- The same slots play both phases. A slot earns its player's eligible money at each calendar
  event x the weight of the event's class, into the event's phase; bonuses and events off the
  calendar earn nothing; missed-cut money follows `missed_cut`.
- `ReplayResult` has `team_id`, `evidence`, `basis`, `rule_version`, `scope` (`weighted`),
  `totals` (one row per phase: `phase`, `points`, `points_lo`, `points_hi`, `complete`, `rank`,
  `rank_reason`) and `coverage` (one row per calendar event: `phase`, `event_id`, `available`,
  `reason`).
- A calendar event without outcome rows, or a rostered player's unknown payment there, leaves
  the phase incomplete: `points` NaN, `points_lo` the known points, `points_hi` unbounded (NaN or
  inf), that event `available=False`. Never an exact total.
- `rank` (1 + opponents with strictly more points in the phase) only when the phase is complete
  and `opponents` holds `field_size` distinct teams with known points in it; else NaN with a
  non-empty `rank_reason`.

`compare_replays(results) -> DataFrame`: per phase and ordered pair of results with the same
`evidence`, `basis`, `rule_version` and `scope`: `team_id`, `versus`, `evidence`, `basis`,
`rule_version`, `phase`, `diff` (points - versus points). Never across labels or rule versions.

`reconcile_envelope(result, observed) -> Reconciliation` with an
`ObservedEnvelope(phase, scope, rule_version, window, points_lo, points_hi, payments=None,
actions_complete=True)` (`scope` `weighted` | `pga_only`; `window` the observed event_ids;
`payments` itemized `event_id`, `player_id`, `points`): `points` (the replay's phase points,
never adjusted), `within` (True only when nothing below applies and the points lie in the
envelope) and `exceptions` (`exception`, `event_id`, `player_id`, `detail`), named
`window_mismatch`, `scope_mismatch`, `rule_mismatch`, `unexplained_payment`, `actions_missing`,
`outside_envelope`.

`fantasygolf backtest` selects the replay with a manifest object `{"analysis":
"fixed_team_replay", "rules": [rule objects, calendar values as [phase, event_class]], "runs":
[run specs]}` and writes `fixed_team.csv` (`run_id`, `rule_version`, `basis`, `evidence`,
`phase`, `group`, `player_id`, `points`, `best`, `regret`) and `coverage.csv` (`run_id`,
`rule_version`, `phase`, `event_id`, `available`) to `--report`.

All data here is synthetic; slots hold `p01`..`p20`, so no roster or person is published.
"""

# noqa: I001 until fantasygolf.league_replay exists, ruff files it under third-party.
from __future__ import annotations  # noqa: I001

import json
import math
import re
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from fantasygolf.cli import main
from fantasygolf.league_replay import (
    FixedTeam,
    ObservedEnvelope,
    ReplayCoverage,
    ReplayRules,
    compare_replays,
    reconcile_envelope,
    replay_fixed_team,
)
from test_research_cli import (
    FORM,
    MONEY,
    NAME,
    OK,
    SCOPE_2026,
    build_inputs,
    pid,
    schedule_entry,
    spec_of,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
SLOTS = {slot: f"p{slot:02d}" for slot in range(1, 21)}
OTHER = {**SLOTS, 1: "p21"}  # team B: slot 1 holds p21 instead of p01
CALENDAR = {"E1": ("regular", "regular"), "E2": ("regular", "major"), "E3": ("playoff", "playoff")}
WEIGHTS = {"regular": 1.0, "major": 0.75, "playoff": 2.0}
OUTCOMES = [
    ("E1", "p01", "position", 100_000.0),
    ("E1", "p02", "position", 40_000.0),
    ("E1", "p03", "missed_cut", 5_000.0),
    ("E1", "q99", "position", 900_000.0),  # not rostered
    ("E1", "p21", "position", 60_000.0),
    ("E1", "p01", "bonus", 50_000.0),  # outside the purse: no points
    ("E2", "p01", "position", 200_000.0),
    ("E2", "p04", "position", 20_000.0),
    ("E3", "p02", "position", 30_000.0),
    ("E3", "p05", "position", 10_000.0),
    ("X9", "p01", "position", 1_000_000.0),  # off the calendar: no points
]
HARMONIZED = dict(
    version="harmonized-1",
    basis="harmonized",
    calendar=CALENDAR,
    weights=WEIGHTS,
    missed_cut="ineligible",
)
HISTORICAL = dict(
    version="kfgl-2024",
    basis="historical",
    calendar=CALENDAR,
    weights={"regular": 1.0, "major": 0.75, "playoff": 1.0},
    missed_cut="eligible",
)
# Team A under HARMONIZED, by hand: regular 100k + 40k + 0 (cut, ineligible) + 200k x 0.75
# + 20k x 0.75 = 305k; playoff (30k + 10k) x 2 = 80k.
REGULAR_A, PLAYOFF_A = 305_000.0, 80_000.0


def outcomes(rows=OUTCOMES) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["event_id", "player_id", "kind", "official_usd"])


def team(team_id="run-a", evidence="real", slots=SLOTS) -> FixedTeam:
    return FixedTeam(team_id=team_id, evidence=evidence, slots=slots)


def replay(fixed=None, rows=OUTCOMES, *, rules=HARMONIZED, coverage=None):
    return replay_fixed_team(
        fixed or team(),
        outcomes(rows),
        rules=ReplayRules(**rules),
        coverage=coverage or ReplayCoverage(),
    )


def phase(result, name: str) -> pd.Series:
    totals = result.totals.set_index("phase")
    assert name in totals.index, f"no {name} row in totals"
    return totals.loc[name]


def opponents(points: list[float], phase_name: str = "regular") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "team_id": [f"E{n:03d}" for n in range(1, len(points) + 1)],
            "phase": phase_name,
            "points": points,
        }
    )


def envelope(**changes) -> ObservedEnvelope:
    """An observation that matches team A's harmonized regular replay exactly."""
    fields = dict(
        phase="regular",
        scope="weighted",
        rule_version="harmonized-1",
        window=("E1", "E2"),
        points_lo=300_000.0,
        points_hi=310_000.0,
        payments=pd.DataFrame(
            [
                ("E1", "p01", 100_000.0),
                ("E1", "p02", 40_000.0),
                ("E2", "p01", 150_000.0),
                ("E2", "p04", 15_000.0),
            ],
            columns=["event_id", "player_id", "points"],
        ),
        actions_complete=True,
    )
    return ObservedEnvelope(**{**fields, **changes})


def names(reconciliation) -> set[str]:
    return set(reconciliation.exceptions["exception"])


# ---------------------------------------------------------------- replay


@pytest.mark.parametrize(
    ("case", "rules", "regular", "playoff"),
    [
        ("harmonized", HARMONIZED, REGULAR_A, PLAYOFF_A),
        # 100k x 0.5 + 40k x 0.5 + 200k x 1 + 20k x 1; (30k + 10k) x 1
        (
            "other weights",
            {**HARMONIZED, "weights": {"regular": 0.5, "major": 1.0, "playoff": 1.0}},
            290_000.0,
            40_000.0,
        ),
        ("missed cut eligible", {**HARMONIZED, "missed_cut": "eligible"}, 310_000.0, PLAYOFF_A),
        (
            "X9 on the calendar",
            {**HARMONIZED, "calendar": {**CALENDAR, "X9": ("regular", "regular")}},
            1_305_000.0,
            PLAYOFF_A,
        ),
    ],
)
def test_fixed_team_uses_common_calendar_and_weights(case, rules, regular, playoff):
    result = replay(rules=rules)
    for name, expected in (("regular", regular), ("playoff", playoff)):
        row = phase(result, name)
        assert row["points"] == pytest.approx(expected), f"{case}: {name} points"
        assert bool(row["complete"]), f"{case}: {name} has every payout"
        assert row["points_lo"] == pytest.approx(expected), f"{case}: {name} lower bound"
        assert row["points_hi"] == pytest.approx(expected), f"{case}: {name} upper bound"
    assert result.rule_version == rules["version"]
    assert result.scope == "weighted"
    covered = result.coverage.set_index("event_id")
    assert set(covered.index) == set(rules["calendar"]), f"{case}: coverage lists the calendar"
    assert covered["available"].astype(bool).all(), case


def test_historical_and_harmonized_rules_stay_distinct():
    historical = replay(rules=HISTORICAL)
    harmonized = replay(rules=HARMONIZED)
    assert (historical.basis, historical.rule_version) == ("historical", "kfgl-2024")
    assert (harmonized.basis, harmonized.rule_version) == ("harmonized", "harmonized-1")
    # Historical: the missed cut counts (+5k) and the playoff weighs 1, not 2.
    assert phase(historical, "regular")["points"] == pytest.approx(310_000.0)
    assert phase(historical, "playoff")["points"] == pytest.approx(40_000.0)
    assert phase(harmonized, "regular")["points"] == pytest.approx(REGULAR_A)
    assert phase(harmonized, "playoff")["points"] == pytest.approx(PLAYOFF_A)

    results = [
        historical,
        harmonized,
        replay(team("run-b", slots=OTHER), rules=HISTORICAL),
        replay(team("run-b", slots=OTHER), rules=HARMONIZED),
    ]
    pairs = compare_replays(results)
    regular = pairs[pairs["phase"].eq("regular")]
    assert set(
        zip(regular["team_id"], regular["versus"], regular["rule_version"], strict=True)
    ) == {
        ("run-a", "run-b", "kfgl-2024"),
        ("run-b", "run-a", "kfgl-2024"),
        ("run-a", "run-b", "harmonized-1"),
        ("run-b", "run-a", "harmonized-1"),
    }, "a historical result is paired only with historical results of its version"
    # B swaps p01 (100k + 150k) for p21 (60k): historical 310k vs 120k, harmonized 305k vs 115k.
    for version in ("kfgl-2024", "harmonized-1"):
        row = regular[regular["rule_version"].eq(version) & regular["team_id"].eq("run-a")]
        assert row["diff"].tolist() == [pytest.approx(190_000.0)], version

    with pytest.raises(ValueError):
        ReplayRules(**{**HARMONIZED, "basis": "blended"})


def test_real_and_proxy_forms_remain_separate():
    results = [
        replay(team("run-a", "real")),
        replay(team("run-a", "proxy")),  # identical candidates, another provenance
        replay(team("run-b", "real", OTHER)),
        replay(team("run-b", "proxy", OTHER)),
    ]
    assert [r.evidence for r in results] == ["real", "proxy", "real", "proxy"]
    pairs = compare_replays(results)
    keys = list(
        zip(pairs["team_id"], pairs["versus"], pairs["evidence"], pairs["phase"], strict=True)
    )
    expected = {
        (a, b, evidence, name)
        for a, b in (("run-a", "run-b"), ("run-b", "run-a"))
        for evidence in ("real", "proxy")
        for name in ("regular", "playoff")
    }
    assert len(keys) == len(expected), "each labelled comparison appears once"
    assert set(keys) == expected, "real and proxy are compared separately, never pooled"
    regular = pairs[pairs["phase"].eq("regular") & pairs["team_id"].eq("run-a")]
    assert sorted(regular["evidence"]) == ["proxy", "real"]
    assert regular["diff"].tolist() == [pytest.approx(190_000.0)] * 2
    playoff = pairs[pairs["phase"].eq("playoff")]
    assert playoff["diff"].tolist() == [pytest.approx(0.0)] * 4

    # The same team under two labels is two results, not one comparison.
    assert compare_replays(results[:2]).empty


@pytest.mark.parametrize(
    ("case", "coverage"),
    [
        ("no opponent records", ReplayCoverage()),
        ("field size unknown", ReplayCoverage(opponents=opponents([400_000, 200_000, 100_000]))),
        (
            "an opponent missing",
            ReplayCoverage(opponents=opponents([400_000, 200_000, 100_000]), field_size=4),
        ),
        (
            "an opponent's total unknown",
            ReplayCoverage(opponents=opponents([400_000, math.nan, 100_000]), field_size=3),
        ),
        (
            "opponents of the other phase",
            ReplayCoverage(
                opponents=opponents([400_000, 200_000, 100_000], "playoff"), field_size=3
            ),
        ),
    ],
)
def test_missing_opponents_never_produce_historical_rank(case, coverage):
    row = phase(replay(coverage=coverage), "regular")
    assert row["points"] == pytest.approx(REGULAR_A), f"{case}: the team's own total stands"
    assert bool(row["complete"]), case
    assert pd.isna(row["rank"]), f"{case}: a rank was invented"
    assert isinstance(row["rank_reason"], str) and row["rank_reason"].strip(), case

    # Control: the whole field known ranks the team; another field ranks it otherwise.
    full = ReplayCoverage(opponents=opponents([400_000, 200_000, 100_000]), field_size=3)
    assert phase(replay(coverage=full), "regular")["rank"] == 2
    stronger = ReplayCoverage(opponents=opponents([400_000, 350_000, 100_000]), field_size=3)
    assert phase(replay(coverage=stronger), "regular")["rank"] == 3
    # The field's regular totals say nothing about the playoff contest.
    assert pd.isna(phase(replay(coverage=full), "playoff")["rank"])


@pytest.mark.parametrize(
    ("case", "rows", "rules", "event", "known"),
    [
        (
            "a calendar event without outcomes",
            OUTCOMES,
            {**HARMONIZED, "calendar": {**CALENDAR, "E4": ("regular", "regular")}},
            "E4",
            REGULAR_A,
        ),
        (
            "a rostered player's payment unknown",
            [
                r if r[:2] != ("E2", "p04") else ("E2", "p04", "position", math.nan)
                for r in OUTCOMES
            ],
            HARMONIZED,
            "E2",
            REGULAR_A - 15_000.0,
        ),
    ],
)
def test_missing_payouts_give_bounds_not_exact_totals(case, rows, rules, event, known):
    full = ReplayCoverage(opponents=opponents([400_000, 200_000, 100_000]), field_size=3)
    result = replay(rows=rows, rules=rules, coverage=full)
    row = phase(result, "regular")
    assert not bool(row["complete"]), case
    assert pd.isna(row["points"]), f"{case}: an exact total was invented"
    assert row["points_lo"] == pytest.approx(known), f"{case}: lower bound is the known points"
    assert not math.isfinite(row["points_hi"]), f"{case}: no justified upper bound"
    assert pd.isna(row["rank"]), f"{case}: an incomplete total cannot rank"
    covered = result.coverage.set_index("event_id")["available"].astype(bool)
    assert not covered[event], f"{case}: {event} is not covered"
    assert covered.drop(index=event).all(), f"{case}: only {event} is missing"
    # The playoff contest has every payout: it stays exact.
    playoff = phase(result, "playoff")
    assert bool(playoff["complete"]) and playoff["points"] == pytest.approx(PLAYOFF_A), case
    pairs = compare_replays([result, replay(team("run-b", slots=OTHER), rows=rows, rules=rules)])
    known_pairs = pairs.dropna(subset=["diff"])
    assert known_pairs["phase"].tolist() == ["playoff", "playoff"]
    assert known_pairs["diff"].tolist() == [0.0, 0.0]


# ---------------------------------------------------------------- reconciliation


@pytest.mark.parametrize(
    ("case", "changes", "exception", "where"),
    [
        ("a mismatched event window", {"window": ("E1", "E2", "E4")}, "window_mismatch", None),
        (
            "a payment the replay lacks",
            {"points_lo": 317_000.0, "points_hi": 317_000.0, "extra": ("E2", "p09", 12_000.0)},
            "unexplained_payment",
            ("E2", "p09"),
        ),
        (
            "a payment the replay values otherwise",
            {"points_lo": 310_000.0, "points_hi": 310_000.0, "extra": ("E1", "p03", 5_000.0)},
            "unexplained_payment",
            ("E1", "p03"),
        ),
        ("another rule version", {"rule_version": "kfgl-2024"}, "rule_mismatch", None),
        ("unknown actions", {"actions_complete": False}, "actions_missing", None),
        (
            "outside the envelope",
            {"points_lo": 400_000.0, "points_hi": 450_000.0},
            "outside_envelope",
            None,
        ),
    ],
)
def test_observed_envelope_reconciliation_reports_exceptions(case, changes, exception, where):
    result = replay()
    before = result.totals.copy()
    control = reconcile_envelope(result, envelope())
    assert control.within is True, "control: the matching observation reconciles"
    assert control.exceptions.empty, "control: no exception"
    assert control.points == pytest.approx(REGULAR_A)

    changes = dict(changes)
    extra = changes.pop("extra", None)
    if extra is not None:
        payments = envelope().payments
        changes["payments"] = pd.concat(
            [payments, pd.DataFrame([extra], columns=payments.columns)], ignore_index=True
        )
    reconciled = reconcile_envelope(result, envelope(**changes))
    assert exception in names(reconciled), f"{case}: no {exception} exception"
    assert reconciled.within is not True, f"{case}: reconciled despite {exception}"
    assert reconciled.points == pytest.approx(REGULAR_A), f"{case}: the model total was adjusted"
    pd.testing.assert_frame_equal(result.totals, before)
    if where is not None:
        named = reconciled.exceptions[reconciled.exceptions["exception"].eq(exception)]
        assert where in set(zip(named["event_id"], named["player_id"], strict=True)), case


def test_weighted_total_never_reconciles_with_pga_only_subtotal():
    result = replay()
    # A PGA-only subtotal that happens to equal the weighted total is still another scope.
    subtotal = envelope(scope="pga_only", points_lo=REGULAR_A, points_hi=REGULAR_A, payments=None)
    reconciled = reconcile_envelope(result, subtotal)
    assert "scope_mismatch" in names(reconciled)
    assert reconciled.within is not True, "a PGA-only subtotal was compared as a league total"
    weighted = reconcile_envelope(result, envelope(points_lo=REGULAR_A, points_hi=REGULAR_A))
    assert weighted.within is True and weighted.exceptions.empty


# ---------------------------------------------------------------- backtest manifest

RULES_JSON = [
    {
        "version": "harmonized-1",
        "basis": "harmonized",
        "calendar": {"R2026001": ["regular", "regular"], "R2026027": ["playoff", "playoff"]},
        "weights": {"regular": 0.5, "playoff": 2.0},
        "missed_cut": "ineligible",
    },
    {
        "version": "kfgl-2026",
        "basis": "historical",
        "calendar": {"R2026001": ["regular", "regular"]},
        "weights": {"regular": 1.0},
        "missed_cut": "eligible",
    },
]


@pytest.fixture
def work(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    directory = tmp_path / "work"
    build_inputs(directory / "inputs")
    return directory


def backtest(manifest: Path, out: Path, report: Path) -> int:
    argv = [
        "backtest", "--manifest", str(manifest), "--output-dir", str(out),
        "--report", str(report), "--offline",
    ]  # fmt: skip
    try:
        code = main(argv)
    except SystemExit as exc:
        code = exc.code
    return 0 if code is None else code


def test_backtest_manifest_selects_fixed_team_replay(work, tmp_path):
    with duckdb.connect(str(work / "inputs" / "fantasygolf.duckdb")) as con:
        con.executemany(
            'UPDATE pga_archive.tournament_results SET "Position" = ? '
            "WHERE event_id = 'R2026001' AND player_id = ?",
            [("MISSED CUT", pid(6, 1)), ("DNS", pid(8, 1))],
        )
    spec = spec_of(
        run_id="replay-2026", cutoff="2025-12-01", scope={"events": SCOPE_2026}, evidence="real"
    )
    manifest = work / "replay.json"
    manifest.write_text(
        json.dumps({"analysis": "fixed_team_replay", "rules": RULES_JSON, "runs": [spec]}),
        encoding="utf-8",
    )
    out, report = tmp_path / "out", tmp_path / "report"
    assert backtest(manifest, out, report) == 0
    first = {p.name: p.read_bytes() for p in report.iterdir() if p.is_file()}
    assert {"fixed_team.csv", "coverage.csv"} <= set(first)

    picks = pd.read_csv(out / "replay-2026" / "picks.csv", dtype={"player_id": str})
    picked = picks.dropna(subset=["player_id"]).set_index("group")["player_id"]
    assert set(picked.index) == set(FORM), "the registered run picks every required slot"
    rows = pd.read_csv(report / "fixed_team.csv", dtype={"player_id": str})
    for version, basis, weight, cut_pay in (
        ("harmonized-1", "harmonized", 0.5, 0.0),
        ("kfgl-2026", "historical", 1.0, 120_000.0),
    ):
        money = {**MONEY[2026], pid(6, 1): cut_pay}
        regular = rows[rows["rule_version"].eq(version) & rows["phase"].eq("regular")].set_index(
            "group"
        )
        assert set(regular["run_id"]) == {"replay-2026"}, version
        assert set(regular["basis"]) == {basis} and set(regular["evidence"]) == {"real"}, version
        for group, player in picked.items():
            points = money.get(player, 0) * weight
            best = max(money.get(pid(group, k), 0) for k, _ in FORM[group]) * weight
            got = regular.loc[group]
            assert got["player_id"] == player, f"{version} group {group}: the frozen pick"
            assert got["points"] == pytest.approx(points), f"{version} group {group}: points"
            assert got["regret"] == pytest.approx(best - points), f"{version} group {group}"
    # The harmonized playoff event has no payouts in the inputs: no invented playoff points.
    playoff = rows[rows["rule_version"].eq("harmonized-1") & rows["phase"].eq("playoff")]
    assert len(playoff) and playoff["points"].isna().all(), "playoff points were invented"
    coverage = pd.read_csv(report / "coverage.csv")
    harmonized = coverage[coverage["rule_version"].eq("harmonized-1")].set_index("event_id")
    assert bool(harmonized.loc["R2026001", "available"]) is True
    assert bool(harmonized.loc["R2026027", "available"]) is False

    # Replaying the registered run reproduces the report byte for byte.
    assert backtest(manifest, out, report) == 0
    assert {p.name: p.read_bytes() for p in report.iterdir() if p.is_file()} == first

    # An unknown rule basis is refused, not guessed.
    bad = {**RULES_JSON[0], "version": "blend-1", "basis": "blended"}
    refused = work / "refused.json"
    refused.write_text(
        json.dumps({"analysis": "fixed_team_replay", "rules": [bad], "runs": [spec]}),
        encoding="utf-8",
    )
    assert backtest(refused, out, tmp_path / "refused-report") != 0


def test_incomplete_board_propagates_to_phase_bounds(work, tmp_path):
    inputs = work / "inputs"
    with duckdb.connect(str(inputs / "fantasygolf.duckdb")) as con:
        con.executemany(
            "INSERT INTO pga_archive.tournament_results VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                # The board matches the purse but the winner's $300k has no resolved owner.
                (2026, "R2026002", "Unknown Fixture Winner", "1", None, 300_000.0, OK),
                (2026, "R2026002", NAME[pid(1, 2)], "2", pid(1, 2), 100_000.0, OK),
                (2026, "R2026027", NAME[pid(1, 1)], "1", pid(1, 1), 200_000.0, OK),
                (2026, "R2026027", NAME[pid(2, 2)], "2", pid(2, 2), 100_000.0, OK),
            ],
        )
    path = inputs / "raw" / "analytics-schedules" / "2026.json"
    schedule = json.loads(path.read_text(encoding="utf-8"))
    schedule["data"][1]["purse"] = "$300,000"
    schedule["data"].append(
        schedule_entry("R2026002", "Synthetic Invitational", 2026, "Feb 5 - 8", 400_000, "500 pts")
    )
    write_json(path, schedule)
    base = RULES_JSON[0]
    rules = {**base, "calendar": {**base["calendar"], "R2026002": ["regular", "regular"]}}
    spec = spec_of(run_id="partial-board", cutoff="2025-12-01", scope={"events": SCOPE_2026})
    manifest, out, report = work / "replay.json", tmp_path / "out", tmp_path / "report"
    write_json(manifest, {"analysis": "fixed_team_replay", "rules": [rules], "runs": [spec]})

    assert backtest(manifest, out, report) == 0
    picks = pd.read_csv(out / "partial-board" / "picks.csv")
    assert picks["player_id"].notna().sum() == 20, "control: every group has a frozen pick"
    totals = pd.read_csv(report / "totals.csv").set_index("phase")
    regular, playoff = totals.loc["regular"], totals.loc["playoff"]
    assert pd.isna(regular["points"]), "a board with an unresolved payment gave an exact total"
    assert not bool(regular["complete"])
    # Lag-one picks the 2025 starter in each represented group, then the lowest ID in the
    # other groups. Count only their earnings at the complete regular event, at half weight.
    expected_roster = [
        min((pid(g, k) for k, _ in candidates), key=lambda p: (-MONEY[2025].get(p, 0), p))
        for g, candidates in FORM.items()
    ]
    lower_bound = 0.5 * sum(MONEY[2026].get(p, 0) for p in expected_roster)
    assert regular["points_lo"] == pytest.approx(lower_bound)
    assert not math.isfinite(regular["points_hi"])
    assert bool(playoff["complete"])
    assert playoff["points"] == pytest.approx(600_000.0)

    rows = pd.read_csv(report / "fixed_team.csv")
    regular_slots = rows[rows["phase"].eq("regular")]
    assert set(regular_slots["group"]) == set(FORM)
    assert regular_slots[["points", "regret"]].isna().all().all()
    playoff_slots = rows[rows["phase"].eq("playoff")].set_index("group")
    assert playoff_slots.loc[1, "points"] == pytest.approx(400_000.0)
    assert playoff_slots.loc[3, "points"] == 0.0
    coverage = pd.read_csv(report / "coverage.csv").set_index("event_id")
    assert not bool(coverage.loc["R2026002", "available"])
    assert "identity" in coverage.loc["R2026002", "reason"].lower()
    assert coverage.loc[["R2026001", "R2026027"], "available"].all()


def test_fixed_team_reports_an_unfilled_required_slot(work, tmp_path):
    # Neither candidate in group 12 played in the fixture. Their names remain on the form,
    # but losing both directory links leaves no eligible pick and preserves the event audit.
    with duckdb.connect(str(work / "inputs" / "fantasygolf.duckdb")) as con:
        con.execute("DELETE FROM players WHERE player_id IN (?, ?)", [pid(12, 1), pid(12, 2)])
    spec = spec_of(run_id="missing-slot", cutoff="2025-12-01", scope={"events": SCOPE_2026})
    manifest, out, report = work / "replay.json", tmp_path / "out", tmp_path / "report"
    rules = [RULES_JSON[1]]
    write_json(manifest, {"analysis": "fixed_team_replay", "rules": rules, "runs": [spec]})

    assert backtest(manifest, out, report) == 0
    picks = pd.read_csv(out / "missing-slot" / "picks.csv").set_index("group")
    assert picks.index[picks["player_id"].isna()].tolist() == [12]
    assert pd.read_csv(report / "coverage.csv")["available"].tolist() == [True]
    totals = pd.read_csv(report / "totals.csv").set_index("phase")
    assert pd.isna(totals.loc["regular", "points"]), "the team has only 19 of 20 required slots"
    assert not bool(totals.loc["regular", "complete"])
    assert totals.loc["regular", "points_lo"] == pytest.approx(3_486_000.0)
    slots = pd.read_csv(report / "fixed_team.csv").set_index("group")
    assert set(slots.index) == set(FORM), "the report must show which required slot is vacant"
    assert slots.loc[12, ["player_id", "points", "regret"]].isna().all()
    assert slots.loc[1, "points"] == pytest.approx(300_000.0)


def test_replay_docs_name_commands_and_limits():
    design = (ROOT / "docs" / "design.md").read_text(encoding="utf-8")
    match = re.search(
        r"^## [^\n]*`fantasygolf\.league_replay`[^\n]*\n(.*?)(?=^## |\Z)",
        design,
        re.MULTILINE | re.DOTALL,
    )
    assert match, "docs/design.md has no section for fantasygolf.league_replay"
    for name in ("replay_fixed_team", "reconcile_envelope", "fixed_team_replay", "rank"):
        assert name in match.group(1), f"the replay section does not document {name}"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "fixed_team_replay" in readme, "README does not show the replay manifest"
