"""Audit the round evidence added to one registered comparison set."""

from datetime import date

import numpy as np
import pandas as pd

from fantasygolf import circuit_transfer

_REQUIRED = ("player_id", "resolved", "circuit", "round_date", "score")
_ROUND_KEY = ["player_id", "event_id", "round"]
_STATES = ("observed", "missing", "unverified")
_COUNTS = [f"{variant}_{state}" for state in _STATES for variant in ("base", "added", "gained")]
_SCORES = ["base_score", "added_score", "score_change", "base_sd", "added_sd"]


def _present(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().ne("").fillna(False)


def _eligible_rounds(frame: pd.DataFrame, cutoff: date) -> pd.DataFrame:
    dates = pd.to_datetime(
        frame["round_date"].astype("string"), format="mixed", errors="coerce", utc=True
    )
    dates = dates.dt.tz_convert(None)
    # Unknown dates cannot establish eligibility for this fold.
    eligible = dates.lt(pd.Timestamp(cutoff))
    rounds = frame.loc[eligible].copy().reset_index(drop=True)
    rounds["round_date"] = dates.loc[eligible].to_numpy()
    link_flags = rounds["resolved"].astype("string").str.strip().str.casefold()
    rounds["resolved"] = link_flags.isin({"true", "1", "1.0"}) & _present(rounds["player_id"])
    rounds["circuit"] = rounds["circuit"].astype("string").str.strip().replace("", pd.NA)
    scores = pd.to_numeric(rounds["score"], errors="coerce")
    rounds["score"] = scores.where(np.isfinite(scores))
    if "state" not in rounds:
        rounds["state"] = None
    if "round" in rounds:
        rounds["round"] = pd.to_numeric(rounds["round"], errors="coerce")
    observed = (
        rounds["state"].eq("observed").fillna(False)
        & rounds["score"].notna()
        & rounds["circuit"].notna()
    )
    rounds["_coverage"] = np.select(
        [~rounds["resolved"], observed], ["unverified", "observed"], default="missing"
    )
    return rounds


def _distinct_rounds(rounds: pd.DataFrame) -> pd.DataFrame:
    if not set(_ROUND_KEY).issubset(rounds):
        return rounds
    identified = rounds["resolved"] & _present(rounds["event_id"]) & rounds["round"].notna()
    # Prefer usable evidence. With equal coverage, the frozen base precedes additions.
    ranked = rounds.loc[identified].sort_values(
        "_coverage", key=lambda state: state.eq("observed"), ascending=False, kind="stable"
    )
    return rounds.drop(index=ranked.index[ranked.duplicated(_ROUND_KEY)])


def _coverage(base: pd.DataFrame, added: pd.DataFrame, key: str) -> pd.DataFrame:
    variants = []
    for name, rounds in (("base", base), ("added", added)):
        counts = rounds.groupby([key, "_coverage"]).size().unstack(fill_value=0)
        variants.append(counts.reindex(columns=_STATES, fill_value=0).add_prefix(f"{name}_"))
    result = pd.concat(variants, axis=1).fillna(0).astype(int)
    for state in _STATES:
        result[f"gained_{state}"] = result[f"added_{state}"] - result[f"base_{state}"]
    return result[_COUNTS].rename_axis(columns=None)


def audit_source_ablation(
    spec, read_csv, comparison_set, groups, cohorts
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (source_players, source_cohorts, source_circuits) for a v1 source ablation.

    Read ``spec['base_rounds']`` and ``spec['added_rounds']`` via ``read_csv(path, required)``.
    Round files require ``player_id``, ``resolved``, ``circuit``, ``round_date`` and ``score``.
    An explicit ``observed`` state is required to use a score. Optional ``event_id`` and ``round``
    identify verified duplicates. A usable copy can replace missing evidence for the same round.
    The set supplies id, season, timing, evidence, population, validation and an ISO cutoff date.
    Both variants use the supplied history dated strictly before that cutoff.

    Groups supply the registered player_ids. Cohorts map names to season/player_id frames, with
    ``all`` implicit. Return one row per registered player, per cohort in the set's season, and per
    circuit in either variant. Coverage counters distinguish usable, missing and unverified
    evidence. Unverified player counters are attributed to claimed IDs only and do not establish
    cohort membership. Circuit coverage includes eligible history outside the registered groups.
    """
    season = comparison_set["season"]
    fit_before = comparison_set["cutoff"]
    cutoff = date.fromisoformat(fit_before)
    base = _distinct_rounds(_eligible_rounds(read_csv(spec["base_rounds"], _REQUIRED), cutoff))
    new = _eligible_rounds(read_csv(spec["added_rounds"], _REQUIRED), cutoff)
    added = _distinct_rounds(pd.concat([base, new], ignore_index=True))

    # Only verified, usable rows go to the transfer audit. Its two fits use the same
    # observations as the coverage counts, including eligible players outside the form.
    base_observed = base.loc[base["_coverage"].eq("observed")].assign(cohort="all")
    added_observed = added.loc[added["_coverage"].eq("observed")].assign(cohort="all")
    new_observed = added_observed.loc[added_observed.index >= len(base)]
    audit = circuit_transfer.audit_added_inputs(base_observed, new_observed, fit_before=fit_before)
    scores = audit.players.set_index("player_id")[_SCORES]

    ids = groups.loc[_present(groups["player_id"]), "player_id"].drop_duplicates()
    candidates = pd.Index(ids, name="player_id")
    player_counts = _coverage(base, added, "player_id").reindex(candidates, fill_value=0)
    players = player_counts.join(scores).reset_index()

    cohort_rows = []
    for name, members in {"all": None, **cohorts}.items():
        selected = players
        if members is not None:
            member_ids = members.loc[members["season"].eq(season), "player_id"]
            selected = players.loc[players["player_id"].isin(member_ids)]
        cohort_rows.append(
            dict(
                cohort=name,
                players=len(selected),
                players_gaining=int(selected["gained_observed"].gt(0).sum()),
                mean_abs_score_change=selected["score_change"].abs().mean(),
                mean_base_sd=selected["base_sd"].mean(),
                mean_added_sd=selected["added_sd"].mean(),
                **selected[_COUNTS].sum().to_dict(),
            )
        )
    cohort_table = pd.DataFrame(cohort_rows)

    transfer = circuit_transfer.fit_transfer(added_observed, fit_before=fit_before)
    circuit_counts = _coverage(base, added, "circuit")
    circuits = circuit_counts.join(transfer.circuits).fillna(
        {
            "offset": circuit_transfer.POOLED_OFFSET,
            "adjustment_sd": circuit_transfer.PRIOR_SD,
            "overlap_status": circuit_transfer.DISCONNECTED,
            "shared_players": 0,
        }
    )
    circuits["shared_players"] = circuits["shared_players"].astype(int)
    circuits = circuits.reset_index()

    tags = {
        key: comparison_set[key]
        for key in ("season", "timing", "evidence", "population", "validation", "cutoff")
    }
    tags["comparison_set"] = comparison_set["id"]
    return players.assign(**tags), cohort_table.assign(**tags), circuits.assign(**tags)
