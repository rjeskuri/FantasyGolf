"""Circuit transfer: put rounds from different circuits on one scale, with overlap uncertainty.

`fit_transfer` fits one partially pooled stroke adjustment per circuit from the rounds of
players seen on more than one circuit (shared players), using only resolved, observed rounds
dated before the fold's `fit_before` and outside any held-out cohort. `transform` applies it to
any round frame, row for row. `audit_added_inputs` compares a base-input variant with the same
inputs plus a new source, per player and per cohort. docs/design.md ("Circuit transfer")
describes the contract and the frozen training and overlap rules.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Prior sd of a circuit's adjustment (strokes): the ridge prior that partially pools every
# adjustment toward the anchor, and the stated sd of the pooled fallback for a circuit with no
# shared-player path to the anchor. A fitted adjustment is never less certain than this.
PRIOR_SD = 3.0
# Round sd (strokes) used when the fit leaves no residual degrees of freedom to estimate it.
DEFAULT_ROUND_SD = 3.0
# A connected circuit with fewer shared players than this is `weak` (as the international
# coverage report's `min_shared_players` in data/manual/international_sources.json).
MIN_SHARED_PLAYERS = 10
POOLED_OFFSET = 0.0
CONNECTED, WEAK, DISCONNECTED = "connected", "weak", "disconnected"


@dataclass(frozen=True, eq=False)
class TransferModel:
    """A fitted transfer: per-circuit adjustments relative to `anchor`.

    `circuits` is indexed by circuit with `offset` (strokes the circuit plays harder than the
    anchor), `adjustment_sd`, `overlap_status` and `shared_players`; it lists every circuit seen
    in the fit. `covariance` is the covariance of the connected circuits' offsets (the anchor's
    row and column are zero). `round_sd` is the fitted per-round residual sd.
    """

    fit_before: str
    held_out_cohorts: tuple[str, ...]
    anchor: str | None
    circuits: pd.DataFrame
    covariance: pd.DataFrame
    round_sd: float


@dataclass(frozen=True, eq=False)
class InputAudit:
    """Base-input versus added-input variants: `players` per (cohort, player), `cohorts`."""

    players: pd.DataFrame
    cohorts: pd.DataFrame


def _prepare(rounds: pd.DataFrame) -> pd.DataFrame:
    """The columns this module reads, accepting the shared round schema's `circuits` list."""
    frame = rounds.copy()
    if "circuit" not in frame.columns and "circuits" in frame.columns:
        # A co-sanctioned event is its own node: its circuits sorted and joined with `+`.
        frame["circuit"] = frame["circuits"].map(
            lambda cs: "+".join(sorted(cs)) if isinstance(cs, list | tuple) else cs
        )
    if "state" not in frame.columns:
        frame["state"] = "observed"
    if "cohort" not in frame.columns:
        frame["cohort"] = None
    dates = pd.to_datetime(frame["round_date"])
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert("UTC").dt.tz_localize(None)
    frame["round_date"] = dates
    frame["score"] = pd.to_numeric(frame["score"], errors="coerce")
    return frame


def _observed(frame: pd.DataFrame) -> pd.Series:
    return (frame["state"] == "observed") & frame["score"].notna()


def _resolved(frame: pd.DataFrame) -> pd.Series:
    return frame["resolved"].fillna(False).astype(bool) & frame["player_id"].notna()


def _components(edges: pd.DataFrame) -> dict[str, str]:
    """Circuit -> component label of the player-circuit bipartite graph (union-find)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pid, circuit in edges.itertuples(index=False):
        parent[find(f"c:{circuit}")] = find(f"p:{pid}")
    return {node[2:]: find(node) for node in list(parent) if node.startswith("c:")}


def fit_transfer(rounds: pd.DataFrame, *, fit_before: str, held_out_cohorts=()) -> TransferModel:
    """Fit per-circuit adjustments from shared players' rounds before `fit_before`."""
    held = tuple(held_out_cohorts)
    frame = _prepare(rounds)
    use = (
        _resolved(frame)
        & _observed(frame)
        & frame["circuit"].notna()
        & (frame["round_date"] < pd.Timestamp(fit_before))
    )
    eligible = frame.loc[use].sort_values(
        "circuit", kind="stable", key=lambda values: values.astype(str)
    )
    held_out = eligible["cohort"].isin(held)
    if {"event_id", "round"} <= set(eligible):
        keys = eligible[["player_id", "event_id", "round"]]
        complete = keys.notna().all(axis=1)
        # Overlapping cohorts can share a round. Exclude it everywhere if held out anywhere.
        ids = pd.MultiIndex.from_frame(keys)
        held_out |= complete & ids.isin(ids[held_out & complete])
        score_counts = eligible.groupby(list(keys))["score"].transform("nunique")
        held_out |= complete & (keys.duplicated() | score_counts.gt(1))
    fit = eligible.loc[~held_out, ["player_id", "circuit", "score"]].astype(
        {"player_id": str, "circuit": str, "score": float}
    )
    seen = sorted(fit["circuit"].unique())
    edges = fit[["player_id", "circuit"]].drop_duplicates()
    per_player = edges.groupby("player_id")["circuit"].transform("size")
    shared_edges = edges[per_player > 1]
    shared = shared_edges.groupby("circuit")["player_id"].size()

    anchor = None
    connected: list[str] = []
    if not shared.empty:
        anchor = sorted(shared.index, key=lambda c: (-shared[c], c))[0]
        component = _components(shared_edges)
        connected = sorted(c for c in shared.index if component[c] == component[anchor])

    others = [c for c in connected if c != anchor]
    offsets = dict.fromkeys(connected, 0.0)
    covariance = pd.DataFrame(0.0, index=connected, columns=connected)
    round_sd = DEFAULT_ROUND_SD
    if anchor is not None:
        # The anchor component's shared players: all of a player's circuits share a component.
        players = set(shared_edges.loc[shared_edges["circuit"].isin(connected), "player_id"])
        rows = fit[fit["player_id"].isin(players)]
        y = rows["score"].to_numpy()
        dummies = (rows["circuit"].to_numpy()[:, None] == np.array(others)[None, :]).astype(float)
        # Player effects absorbed by demeaning within player (Frisch-Waugh-Lovell).
        groups = rows["player_id"].to_numpy()
        y_d = y - pd.Series(y).groupby(groups).transform("mean").to_numpy()
        x_d = dummies - pd.DataFrame(dummies).groupby(groups).transform("mean").to_numpy()
        df = len(rows) - len(players) - len(others)
        if others:
            beta_ols = np.linalg.lstsq(x_d, y_d, rcond=None)[0]
            resid = y_d - x_d @ beta_ols
        else:
            resid = y_d
        sigma2 = float(resid @ resid) / df if df > 0 else DEFAULT_ROUND_SD**2
        round_sd = float(np.sqrt(sigma2))
        if others:
            ridge = sigma2 / PRIOR_SD**2
            precision = x_d.T @ x_d + ridge * np.eye(len(others))
            cov = sigma2 * np.linalg.inv(precision)
            beta = np.linalg.solve(precision, x_d.T @ y_d)
            offsets.update(zip(others, beta.tolist(), strict=True))
            covariance.loc[others, others] = cov

    records = []
    for circuit in seen:
        n_shared = int(shared.get(circuit, 0))
        if circuit in offsets:
            status = CONNECTED if n_shared >= MIN_SHARED_PLAYERS else WEAK
            sd = float(np.sqrt(max(covariance.loc[circuit, circuit], 0.0)))
            records.append((circuit, offsets[circuit], sd, status, n_shared))
        else:
            records.append((circuit, POOLED_OFFSET, PRIOR_SD, DISCONNECTED, n_shared))
    circuits = pd.DataFrame(
        records,
        columns=["circuit", "offset", "adjustment_sd", "overlap_status", "shared_players"],
    ).set_index("circuit")
    return TransferModel(fit_before, held, anchor, circuits, covariance, round_sd)


def _circuit_terms(circuit: pd.Series, model: TransferModel) -> pd.DataFrame:
    """Per row: offset, adjustment_sd and overlap_status; unknown circuits get the fallback."""
    table = model.circuits.reindex(circuit.to_numpy())
    known = table["overlap_status"].notna().to_numpy()
    return pd.DataFrame(
        {
            "offset": np.where(known, table["offset"].to_numpy(), POOLED_OFFSET),
            "adjustment_sd": np.where(known, table["adjustment_sd"].to_numpy(), PRIOR_SD),
            "overlap_status": np.where(known, table["overlap_status"].to_numpy(), DISCONNECTED),
        },
        index=circuit.index,
    )


def transform(rounds: pd.DataFrame, model: TransferModel) -> pd.DataFrame:
    """The input rows, in order, with `adjusted_score`, `adjustment_sd`, `overlap_status`."""
    frame = _prepare(rounds)
    terms = _circuit_terms(frame["circuit"], model)
    adjusted = (frame["score"] - terms["offset"]).where(_observed(frame))
    return rounds.assign(
        adjusted_score=adjusted.astype(float).to_numpy(),
        adjustment_sd=terms["adjustment_sd"].astype(float).to_numpy(),
        overlap_status=terms["overlap_status"].astype(str).to_numpy(),
    )


def _player_summary(rounds: pd.DataFrame, model: TransferModel) -> pd.DataFrame:
    """Per (cohort, player_id) of resolved rows: observed count, mean adjusted score, its sd."""
    frame = _prepare(rounds)
    frame = frame[_resolved(frame)].copy()
    frame["adjusted_score"] = transform(frame, model)["adjusted_score"].to_numpy()
    frame["observed"] = _observed(frame)
    keys = ["cohort", "player_id"]
    out = []
    for (cohort, pid), group in frame.groupby(keys, dropna=False, sort=True):
        obs = group[group["observed"]]
        n = len(obs)
        if n == 0:
            out.append((cohort, pid, 0, np.nan, np.nan))
            continue
        # sd of the mean: round noise over n rounds plus the circuit mix's adjustment variance.
        weights = obs["circuit"].value_counts(normalize=True)
        known = [c for c in weights.index if c in model.covariance.index]
        cov = model.covariance.loc[known, known].to_numpy()
        w = weights[known].to_numpy()
        adj_var = float(w @ cov @ w)
        unknown = [c for c in weights.index if c not in model.covariance.index]
        # Pooled-fallback circuits: independent, with the prior sd.
        adj_var += float(((weights[unknown].to_numpy() * PRIOR_SD) ** 2).sum())
        sd = float(np.sqrt(model.round_sd**2 / n + adj_var))
        out.append((cohort, pid, n, float(obs["adjusted_score"].mean()), sd))
    return pd.DataFrame(out, columns=[*keys, "observed", "score", "sd"]).set_index(keys)


def audit_added_inputs(
    base_rounds: pd.DataFrame, new_rounds: pd.DataFrame, *, fit_before: str, held_out_cohorts=()
) -> InputAudit:
    """Fit and transform the base and base-plus-new variants on their own and compare them."""
    added_rounds = pd.concat([base_rounds, new_rounds], ignore_index=True)
    variants = {}
    for name, frame in (("base", base_rounds), ("added", added_rounds)):
        model = fit_transfer(frame, fit_before=fit_before, held_out_cohorts=held_out_cohorts)
        variants[name] = _player_summary(frame, model)
    base, added = variants["base"], variants["added"]
    index = base.index.union(added.index)
    base, added = base.reindex(index), added.reindex(index)
    players = pd.DataFrame(
        {
            "base_observed": base["observed"].fillna(0).astype(int),
            "added_observed": added["observed"].fillna(0).astype(int),
            "base_score": base["score"],
            "added_score": added["score"],
            "base_sd": base["sd"],
            "added_sd": added["sd"],
        },
        index=index,
    )
    players["gained_observed"] = players["added_observed"] - players["base_observed"]
    players["score_change"] = players["added_score"] - players["base_score"]
    players = players.reset_index()[
        [
            "cohort",
            "player_id",
            "base_observed",
            "added_observed",
            "gained_observed",
            "base_score",
            "added_score",
            "score_change",
            "base_sd",
            "added_sd",
        ]
    ]
    cohorts = (
        players.groupby("cohort", dropna=False, sort=True)
        .agg(
            players=("player_id", "size"),
            base_observed=("base_observed", "sum"),
            added_observed=("added_observed", "sum"),
            gained_observed=("gained_observed", "sum"),
            players_gaining=("gained_observed", lambda s: int((s > 0).sum())),
            mean_abs_score_change=("score_change", lambda s: float(s.abs().mean())),
            mean_base_sd=("base_sd", "mean"),
            mean_added_sd=("added_sd", "mean"),
        )
        .reset_index()
    )
    return InputAudit(players=players, cohorts=cohorts)
