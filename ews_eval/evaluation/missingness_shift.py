"""
Does missingness differ between positive and negative encounters?

Whether a handling strategy changes the ranking of encounters depends on it: if both groups
were missing alike, any handling would shift them alike and leave the ranking unchanged.

For every vital d and encounter i, the share of grid slots up to T_max without an
observation,

    p_{i,d} = 1 / |{t in T_i : t <= T_max}| * sum_{t <= T_max} m_{i,t,d},

compared between the label groups per vital:

  * the mean share per group, in percent - the readable scale;
  * Mann-Whitney U (two-sided), p-values Holm-corrected over the vitals of one endpoint;
  * Cliff's delta = P(X > Y) - P(X < Y), X the share of a random positive and Y of a random
    negative encounter, so a positive delta means more missingness in positive encounters,
    with Cliff's analytic 95% interval.

The caller hands over the frame already cut to [t0, T_max] on the grid, one row per slot.
"""

import polars as pl
from imperfekt.analysis.utils.statistics_utils import cliffs_delta_ci
from scipy.stats import mannwhitneyu

from ews_eval.data.contract import ID_COL, LABEL_COL
from ews_eval.evaluation.contrasts import holm

SHIFT_FILE = "missingness_shift.csv"


def missing_shares(frame: pl.DataFrame, vitals: list[str]) -> pl.DataFrame:
    """p_{i,d}: one row per encounter with its label and, per vital, the share of slots missing."""
    return frame.group_by(ID_COL).agg(
        pl.col(LABEL_COL).first(),
        *[pl.col(vital).is_null().mean().alias(vital) for vital in vitals],
    )


def missingness_shift(frame: pl.DataFrame, vitals: list[str]) -> pl.DataFrame:
    """One row per vital: group sizes, the mean share missing per group in percent,
    Mann-Whitney p (raw and Holm) and Cliff's delta with its interval."""
    shares = missing_shares(frame, vitals)
    positive_shares = shares.filter(pl.col(LABEL_COL) == 1)
    negative_shares = shares.filter(pl.col(LABEL_COL) == 0)
    rows = []
    for vital in vitals:
        positives = positive_shares[vital].to_numpy()
        negatives = negative_shares[vital].to_numpy()
        test = mannwhitneyu(positives, negatives, alternative="two-sided")
        delta = cliffs_delta_ci(positives, negatives)
        rows.append(
            {
                "variable": vital,
                "n_pos": len(positives),
                "n_neg": len(negatives),
                "missing_pos_pct": 100 * float(positives.mean()),
                "missing_neg_pct": 100 * float(negatives.mean()),
                "u_statistic": float(test.statistic),
                "p": float(test.pvalue),
                "cliffs_delta": delta["effect_size"],
                "delta_lo": delta["ci_lower"],
                "delta_hi": delta["ci_upper"],
            }
        )
    result = pl.DataFrame(rows)
    return result.with_columns(p_holm=pl.Series(holm(result["p"].to_numpy())))
