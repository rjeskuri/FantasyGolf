"""Circuit transfer with overlap uncertainty: `fantasygolf.circuit_transfer` (#39).

The contract these tests pin (docs/design.md, "Circuit transfer", describes it):

Input: a pandas DataFrame of round records, one row per (player, event, round), with columns

| column | meaning |
|---|---|
| `player_id` | canonical player id (str); None when unresolved (or an unconfirmed candidate) |
| `resolved` | bool: True only for a confirmed identity link; False rows never fit an offset |
| `circuit` | the circuit the round was played on (str), e.g. `PGAT`, `KFT`, `DPWT` |
| `event_id` | event id (str) |
| `round` | round number (int) |
| `round_date` | the date the round was played (datetime64) |
| `score` | strokes (float); NaN when `state` is `unavailable` |
| `state` | `observed` (a usable score) or `unavailable` (listed without one: never a zero) |
| `cohort` | the player's graduating cohort label (str), or None |

`fit_transfer(rounds, *, fit_before: str, held_out_cohorts=()) -> TransferModel` fits one
partially pooled adjustment per circuit from the rounds of players observed on more than one
circuit (shared players). Only resolved, observed rows dated strictly before `fit_before`
(`YYYY-MM-DD`) whose `cohort` is not in `held_out_cohorts` take part.

`transform(rounds, model) -> DataFrame` returns one row per input row, in input order, with at
least `adjusted_score`, `adjustment_sd` and `overlap_status`:

- `adjusted_score`: the score on a common scale: the same player's expected adjusted score is
  equal on every circuit. If a player scores `d` strokes higher on circuit B than on A, a score
  `x` on B and `x - d` on A have the same `adjusted_score`. NaN for an `unavailable` row.
  Every row is transformed, whatever its cohort, resolution or later outcome: no survivor filter.
- `adjustment_sd`: the standard deviation of the circuit's adjustment (strokes), relative to the
  anchor of the scale. The anchor (whose `adjustment_sd` may be 0) is one of the circuits with
  the most shared players; these tests pin only differences between circuits, and in every
  fixture here `PGAT` has the most shared players.
- `overlap_status`: `connected` for a circuit joined to the fitted graph through shared players;
  `disconnected` for a circuit with no shared-player path (or never seen in the fit), which gets
  the pooled fallback adjustment and a larger `adjustment_sd`, not an offset estimated from its
  own scores. Sparse overlap may carry another status; it is never more certain than rich overlap.

`audit_added_inputs(base_rounds, new_rounds, *, fit_before, held_out_cohorts=()) -> InputAudit`
compares the base-input variant (`base_rounds`) with the added-input variant (`base_rounds` plus
`new_rounds`, a new source's rows in the same schema). Each variant is fitted and transformed on
its own, with the same `fit_before` and `held_out_cohorts`.

- `.players`: one row per (`cohort`, `player_id`) among the resolved rows of either variant, with
  `base_observed`, `added_observed` (observed round counts), `gained_observed` (their
  difference), `base_score`, `added_score` (the mean `adjusted_score` of the player's observed
  rounds in that variant; NaN when there are none), `score_change` (`added_score - base_score`)
  and `base_sd`, `added_sd` (the uncertainty of that mean; NaN when there are no observed rounds).
- `.cohorts`: one row per cohort with `cohort`, `players` and `gained_observed` (the sum over its
  players).

All data here is synthetic (`syn-` ids), built in this module.
"""

# noqa: I001 until fantasygolf.circuit_transfer exists, ruff files it under third-party imports.
from __future__ import annotations  # noqa: I001

import math
import re
from pathlib import Path

import pandas as pd
import pytest

from fantasygolf.circuit_transfer import audit_added_inputs, fit_transfer, transform

ROOT = Path(__file__).resolve().parents[1]
FIT_BEFORE = "2025-01-01"
# Offsets are recovered from balanced synthetic overlap; partial pooling may shrink them a little.
TOLERANCE = 0.3
COLUMNS = [
    "player_id",
    "resolved",
    "circuit",
    "event_id",
    "round",
    "round_date",
    "score",
    "state",
    "cohort",
]
# Per-round noise with zero mean over every player's four rounds on a circuit.
NOISE = (1.0, -1.0, 2.0, -2.0)
EVENT_DATES = ("2024-03-07", "2024-06-06")


def _row(pid, circuit, event, rnd, date, score, *, cohort, resolved=True, state="observed"):
    return {
        "player_id": pid,
        "resolved": resolved,
        "circuit": circuit,
        "event_id": f"{circuit}:{event}",
        "round": rnd,
        "round_date": pd.Timestamp(date) + pd.Timedelta(days=rnd - 1),
        "score": score,
        "state": state,
        "cohort": cohort,
    }


def _player_rounds(pid, index, skill, circuit, offset, cohort):
    rows = []
    for e, date in enumerate(EVENT_DATES):
        for rnd in (1, 2):
            noise = NOISE[(2 * e + rnd - 1 + index) % 4]
            rows.append(
                _row(pid, circuit, f"E{e + 1}", rnd, date, skill + offset + noise, cohort=cohort)
            )
    return rows


def build_rounds(offsets, *, dpwt_shared=20, kft_shared=20):
    """Synthetic overlap: shared PGAT+KFT and PGAT+DPWT players plus single-circuit players.

    Single-circuit players differ in skill (PGAT-only stronger, KFT-only weaker), so a raw
    circuit-mean comparison is biased; only shared players identify the offsets. The first half
    of the shared PGAT+KFT players are `cohort-b`, everyone else `cohort-a`.
    """
    rows = []
    n = 0

    def add(circuits, skill, cohort):
        nonlocal n
        n += 1
        pid = f"syn-{n:04d}"
        for c in circuits:
            rows.extend(_player_rounds(pid, n, skill, c, offsets[c], cohort))

    for i in range(kft_shared):
        cohort = "cohort-b" if i < kft_shared // 2 else "cohort-a"
        add(("PGAT", "KFT"), 70.0 + (i % 7 - 3) * 0.5, cohort)
    for i in range(dpwt_shared):
        add(("PGAT", "DPWT"), 70.0 + (i % 5 - 2) * 0.5, "cohort-a")
    for i in range(15):
        add(("PGAT",), 67.0 + (i % 3) * 0.5, "cohort-a")
    for i in range(15):
        add(("KFT",), 74.0 + (i % 3) * 0.5, "cohort-a")
    for i in range(15):
        add(("DPWT",), 72.0 + (i % 3) * 0.5, "cohort-a")
    return pd.DataFrame(rows, columns=COLUMNS)


def probe(*circuits, score=70.0):
    rows = [_row("syn-probe", c, "PROBE", 1, "2025-06-01", score, cohort=None) for c in circuits]
    return pd.DataFrame(rows, columns=COLUMNS)


def by_circuit(model, *circuits):
    """{circuit: (adjusted_score of a 70 there, adjustment_sd, overlap_status)} via transform."""
    frame = probe(*circuits)
    out = transform(frame, model)
    assert len(out) == len(frame)
    return {
        c: (
            float(out["adjusted_score"].iloc[i]),
            float(out["adjustment_sd"].iloc[i]),
            str(out["overlap_status"].iloc[i]),
        )
        for i, c in enumerate(circuits)
    }


def shared_ids(rounds, circuit):
    on = rounds.groupby("player_id")["circuit"].agg(set)
    return sorted(pid for pid, cs in on.items() if {"PGAT", circuit} <= cs)


@pytest.mark.parametrize(
    "offsets",
    [
        {"PGAT": 0.0, "KFT": 2.0, "DPWT": -1.5},
        {"PGAT": 0.0, "KFT": -3.0, "DPWT": 4.0},
    ],
)
def test_shared_players_recover_known_circuit_offset(offsets):
    rounds = build_rounds(offsets)
    model = fit_transfer(rounds, fit_before=FIT_BEFORE)
    got = by_circuit(model, "PGAT", "KFT", "DPWT")

    # A 70 on a circuit that plays `d` strokes harder is worth `d` strokes less on the common scale.
    for a, b in (("KFT", "PGAT"), ("DPWT", "PGAT"), ("KFT", "DPWT")):
        expected = -(offsets[a] - offsets[b])
        assert got[a][0] - got[b][0] == pytest.approx(expected, abs=TOLERANCE), (a, b)
    for c, (_, sd, status) in got.items():
        assert status == "connected", c
        assert math.isfinite(sd) and 0 <= sd < 1.0, c
    assert got["KFT"][1] > 0 and got["DPWT"][1] > 0  # not the anchor: estimated, not exact

    # The same shared player's rounds land on one scale: equal mean adjusted score per circuit.
    out = transform(rounds, model)
    assert len(out) == len(rounds)
    frame = rounds.assign(adjusted=out["adjusted_score"].to_numpy())
    pid = shared_ids(rounds, "KFT")[0]
    means = frame[frame["player_id"] == pid].groupby("circuit")["adjusted"].mean()
    assert means["KFT"] == pytest.approx(means["PGAT"], abs=TOLERANCE)


@pytest.mark.parametrize(
    "has_conflict",
    [pytest.param(True, id="conflicting-scores"), pytest.param(False, id="exact-copy")],
)
def test_duplicate_physical_rounds_do_not_bias_transfer_fit(has_conflict):
    rounds = build_rounds({"PGAT": 0.0, "KFT": 2.0, "DPWT": -1.5}, dpwt_shared=3, kft_shared=4)
    feeder = rounds.loc[rounds["circuit"] == "KFT"].iloc[:2]
    copies = [rounds, feeder.iloc[[0]]]
    control = rounds
    if has_conflict:
        conflict = feeder.iloc[[1]].assign(score=lambda rows: rows["score"] + 14.0)
        copies.append(conflict)
        control = rounds.drop(conflict.index)

    expected = fit_transfer(control, fit_before=FIT_BEFORE)
    forward = pd.concat(copies, ignore_index=True)
    reverse = forward.iloc[::-1].reset_index(drop=True)
    fits = [fit_transfer(frame, fit_before=FIT_BEFORE) for frame in (forward, reverse)]

    assert [fit.circuits.at["KFT", "offset"] for fit in fits] == pytest.approx(
        [expected.circuits.at["KFT", "offset"]] * 2, abs=1e-10
    )
    for fit in fits:
        assert fit.anchor == expected.anchor
        pd.testing.assert_frame_equal(fit.circuits, expected.circuits)
        pd.testing.assert_frame_equal(fit.covariance, expected.covariance)
        assert fit.round_sd == pytest.approx(expected.round_sd)


def test_unresolved_and_unavailable_rows_never_fit_an_offset():
    offsets = {"PGAT": 0.0, "KFT": 2.0, "DPWT": -1.5}
    rounds = build_rounds(offsets)
    extras = []
    # Unresolved players with extreme circuit gaps: candidate ids and missing ids alike.
    for k in range(3):
        for pid in (f"syn-cand-{k}", None):
            extras.append(
                _row(pid, "PGAT", "E1", 1, EVENT_DATES[0], 60.0, cohort="cohort-a", resolved=False)
            )
            extras.append(
                _row(pid, "KFT", "E1", 1, EVENT_DATES[0], 88.0, cohort="cohort-a", resolved=False)
            )
    # Listed rounds without a usable score on KFT for shared players: never zeros.
    for pid in shared_ids(rounds, "KFT")[:5]:
        extras.append(
            _row(
                pid,
                "KFT",
                "E3",
                1,
                "2024-09-05",
                float("nan"),
                cohort="cohort-a",
                state="unavailable",
            )
        )
    noisy = pd.concat([rounds, pd.DataFrame(extras, columns=COLUMNS)], ignore_index=True)

    clean = by_circuit(fit_transfer(rounds, fit_before=FIT_BEFORE), "PGAT", "KFT", "DPWT")
    got = by_circuit(fit_transfer(noisy, fit_before=FIT_BEFORE), "PGAT", "KFT", "DPWT")
    for c in clean:
        assert got[c][0] == pytest.approx(clean[c][0], abs=1e-6), c
        assert got[c][1] == pytest.approx(clean[c][1], abs=1e-6), c
    assert got["KFT"][0] - got["PGAT"][0] == pytest.approx(-2.0, abs=TOLERANCE)

    out = transform(noisy, fit_transfer(noisy, fit_before=FIT_BEFORE))
    unavailable = (noisy["state"] == "unavailable").to_numpy()
    assert unavailable.any()
    assert pd.isna(out["adjusted_score"].to_numpy()[unavailable]).all()


def test_rounds_on_or_after_fit_before_do_not_fit():
    offsets = {"PGAT": 0.0, "KFT": 2.0, "DPWT": -1.5}
    rounds = build_rounds(offsets)
    shared = shared_ids(rounds, "KFT")

    def with_late_kft(dates):
        # Shared players suddenly 8 strokes worse on KFT: would move the KFT offset if fitted.
        extra = []
        for pid in shared:
            for date in dates:
                extra.append(_row(pid, "KFT", f"L{date}", 1, date, 80.0, cohort="cohort-a"))
        return pd.concat([rounds, pd.DataFrame(extra, columns=COLUMNS)], ignore_index=True)

    base = by_circuit(fit_transfer(rounds, fit_before=FIT_BEFORE), "PGAT", "KFT")
    late = by_circuit(
        fit_transfer(with_late_kft([FIT_BEFORE, "2025-03-01"]), fit_before=FIT_BEFORE),
        "PGAT",
        "KFT",
    )
    for c in base:
        assert late[c][0] == pytest.approx(base[c][0], abs=1e-6), c
        assert late[c][1] == pytest.approx(base[c][1], abs=1e-6), c

    # Control: the same rounds a day earlier are available to the fold and move the offset.
    early = by_circuit(
        fit_transfer(with_late_kft(["2024-12-31", "2024-12-30"]), fit_before=FIT_BEFORE),
        "PGAT",
        "KFT",
    )
    shift = (early["KFT"][0] - early["PGAT"][0]) - (base["KFT"][0] - base["PGAT"][0])
    assert shift < -0.5


def test_disconnected_circuit_returns_pooled_uncertain_result():
    offsets = {"PGAT": 0.0, "KFT": 2.0, "DPWT": -1.5}
    connected = build_rounds(offsets)
    shared = shared_ids(connected, "DPWT")
    # Remove the shared players' DPWT rounds: DPWT keeps only its single-circuit players.
    cut = connected[~((connected["circuit"] == "DPWT") & connected["player_id"].isin(shared))]
    cut = cut.reset_index(drop=True)

    before = by_circuit(fit_transfer(connected, fit_before=FIT_BEFORE), "PGAT", "KFT", "DPWT")
    after = by_circuit(fit_transfer(cut, fit_before=FIT_BEFORE), "PGAT", "KFT", "DPWT", "ASIA")

    assert before["DPWT"][2] == "connected"
    assert after["DPWT"][2] == "disconnected"
    assert after["ASIA"][2] == "disconnected"  # never seen in the fit
    assert after["PGAT"][2] == "connected" and after["KFT"][2] == "connected"
    assert after["KFT"][0] - after["PGAT"][0] == pytest.approx(-2.0, abs=TOLERANCE)

    precise = max(after["PGAT"][1], after["KFT"][1])
    for c in ("DPWT", "ASIA"):
        sd = after[c][1]
        assert math.isfinite(sd), c
        assert sd > 2 * precise, c
    assert after["DPWT"][1] > before["DPWT"][1]

    # Pooled fallback, not an offset from DPWT's own scores: shifting them changes nothing.
    shifted = cut.assign(score=cut["score"].where(cut["circuit"] != "DPWT", cut["score"] + 5.0))
    moved = by_circuit(fit_transfer(shifted, fit_before=FIT_BEFORE), "DPWT")
    assert moved["DPWT"][0] == pytest.approx(after["DPWT"][0], abs=0.05)
    assert moved["DPWT"][2] == "disconnected"


def test_sparse_overlap_is_less_certain_than_rich_overlap():
    offsets = {"PGAT": 0.0, "KFT": 2.0, "DPWT": -1.5}
    sparse = by_circuit(
        fit_transfer(build_rounds(offsets, dpwt_shared=1), fit_before=FIT_BEFORE), "KFT", "DPWT"
    )
    rich = by_circuit(fit_transfer(build_rounds(offsets), fit_before=FIT_BEFORE), "DPWT")
    assert sparse["DPWT"][1] > rich["DPWT"][1]
    assert sparse["DPWT"][1] > sparse["KFT"][1]


def test_holdout_cohort_cannot_fit_its_transfer():
    offsets = {"PGAT": 0.0, "KFT": 2.0, "DPWT": -1.5}
    rounds = build_rounds(offsets)
    held = rounds["cohort"] == "cohort-b"
    assert held.any() and rounds.loc[held, "player_id"].isin(shared_ids(rounds, "KFT")).all()
    # cohort-b's KFT scores 6 strokes worse: would move the KFT offset if it took part.
    changed = rounds.assign(
        score=rounds["score"].where(~(held & (rounds["circuit"] == "KFT")), rounds["score"] + 6.0)
    )

    fit_a = fit_transfer(rounds, fit_before=FIT_BEFORE, held_out_cohorts=("cohort-b",))
    fit_b = fit_transfer(changed, fit_before=FIT_BEFORE, held_out_cohorts=("cohort-b",))
    a = by_circuit(fit_a, "PGAT", "KFT", "DPWT")
    b = by_circuit(fit_b, "PGAT", "KFT", "DPWT")
    for c in a:
        assert b[c][0] == pytest.approx(a[c][0], abs=1e-9), c
        assert b[c][1] == pytest.approx(a[c][1], abs=1e-9), c
    assert a["KFT"][0] - a["PGAT"][0] == pytest.approx(-2.0, abs=TOLERANCE)

    # Control: fitted with the cohort in, the same change moves the KFT adjustment.
    in_a = by_circuit(fit_transfer(rounds, fit_before=FIT_BEFORE), "PGAT", "KFT")
    in_b = by_circuit(fit_transfer(changed, fit_before=FIT_BEFORE), "PGAT", "KFT")
    shift = (in_b["KFT"][0] - in_b["PGAT"][0]) - (in_a["KFT"][0] - in_a["PGAT"][0])
    assert shift < -1.0

    # The held-out cohort is still transformed, row for row, with its scores: no survivor filter.
    out = transform(changed, fit_b)
    assert len(out) == len(changed)
    adjusted = out["adjusted_score"].to_numpy()
    assert not pd.isna(adjusted).any()
    kft_held = (held & (changed["circuit"] == "KFT")).to_numpy()
    kft_kept = (~held & (changed["circuit"] == "KFT")).to_numpy()
    raw = changed["score"].to_numpy()
    # Same circuit, same adjustment: adjusted minus raw is one constant across cohorts.
    diffs = adjusted[kft_held | kft_kept] - raw[kft_held | kft_kept]
    assert diffs.max() - diffs.min() == pytest.approx(0.0, abs=1e-9)


def _players(audit):
    frame = audit.players
    return {(r["cohort"], r["player_id"]): r for _, r in frame.iterrows()}


def _cohorts(audit):
    return {r["cohort"]: r for _, r in audit.cohorts.iterrows()}


def test_added_input_audit_distinguishes_gain_from_missingness():
    offsets = {"PGAT": 0.0, "KFT": 2.0, "DPWT": -1.5}
    base = build_rounds(offsets)
    kft_only = sorted(
        set(base.loc[base["circuit"] == "KFT", "player_id"]) - set(shared_ids(base, "KFT"))
    )
    p1 = kft_only[0]
    p2 = shared_ids(base, "DPWT")[0]
    p1_raw = base.loc[base["player_id"] == p1, "score"]
    nan = float("nan")

    # A: the new source lists rounds without usable scores only.
    missing = pd.DataFrame(
        [
            _row(p2, "DPWT", "N1", 1, "2024-09-05", nan, cohort="cohort-a", state="unavailable"),
            _row(
                "syn-rookie-03",
                "KFT",
                "N1",
                1,
                "2024-09-05",
                nan,
                cohort="cohort-c",
                state="unavailable",
            ),
        ],
        columns=COLUMNS,
    )
    audit = audit_added_inputs(base, missing, fit_before=FIT_BEFORE)
    players = _players(audit)
    for key, r in players.items():
        assert r["gained_observed"] == 0, key
        assert r["added_observed"] == r["base_observed"], key
    for key in [k for k in players if k[1] != "syn-rookie-03"]:
        r = players[key]
        assert r["added_score"] == pytest.approx(r["base_score"], abs=1e-9), key
    p2_row = players[("cohort-a", p2)]
    assert p2_row["base_observed"] == 8
    rookie = players[("cohort-c", "syn-rookie-03")]
    assert rookie["base_observed"] == 0 and rookie["added_observed"] == 0
    assert pd.isna(rookie["added_score"]) and pd.isna(rookie["base_score"])  # not a zero score
    assert pd.isna(rookie["added_sd"])
    assert _cohorts(audit)["cohort-c"]["gained_observed"] == 0

    # B: the new source observes a fresh round for a KFT player and for a new rookie.
    gained = pd.DataFrame(
        [
            _row(p1, "KFT", "N1", 1, "2024-09-05", p1_raw.mean() + 10.0, cohort="cohort-a"),
            _row("syn-rookie-04", "KFT", "N1", 1, "2024-09-05", 75.0, cohort="cohort-c"),
        ],
        columns=COLUMNS,
    )
    audit = audit_added_inputs(base, gained, fit_before=FIT_BEFORE)
    players = _players(audit)
    r1 = players[("cohort-a", p1)]
    assert (r1["base_observed"], r1["added_observed"], r1["gained_observed"]) == (4, 5, 1)
    # One round 10 strokes above the player's four-round mean moves the mean by 10 / 5.
    assert r1["score_change"] == pytest.approx(2.0, abs=0.25)
    assert r1["score_change"] == pytest.approx(r1["added_score"] - r1["base_score"], abs=1e-9)
    assert math.isfinite(r1["base_sd"]) and r1["base_sd"] > 0
    assert math.isfinite(r1["added_sd"]) and r1["added_sd"] > 0

    r4 = players[("cohort-c", "syn-rookie-04")]
    assert (r4["base_observed"], r4["added_observed"], r4["gained_observed"]) == (0, 1, 1)
    assert pd.isna(r4["base_score"])
    # Both KFT rounds under one model: their adjusted gap is the raw gap.
    p1_added_raw_mean = (p1_raw.sum() + p1_raw.mean() + 10.0) / 5
    assert r4["added_score"] - r1["added_score"] == pytest.approx(
        75.0 - p1_added_raw_mean, abs=1e-6
    )
    assert math.isfinite(r4["added_sd"]) and r4["added_sd"] > 0

    others = [k for k in players if k not in {("cohort-a", p1), ("cohort-c", "syn-rookie-04")}]
    assert others and all(players[k]["gained_observed"] == 0 for k in others)
    cohorts = _cohorts(audit)
    assert cohorts["cohort-a"]["gained_observed"] == 1
    assert cohorts["cohort-c"]["gained_observed"] == 1
    assert cohorts["cohort-c"]["players"] == 1
    assert cohorts["cohort-b"]["gained_observed"] == 0


def test_design_doc_describes_the_transfer_contract():
    text = (ROOT / "docs" / "design.md").read_text()
    match = re.search(r"^## [^\n]*`fantasygolf\.circuit_transfer`[^\n]*$", text, re.MULTILINE)
    assert match, "no design.md section for fantasygolf.circuit_transfer"
    section = text[match.end() :].split("\n## ", 1)[0]
    for name in (
        "fit_transfer",
        "transform",
        "audit_added_inputs",
        "fit_before",
        "held_out_cohorts",
        "overlap_status",
        "adjustment_sd",
    ):
        assert name in section, name
