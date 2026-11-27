import polars as pl
from earlywarn.scoring.batch_score import score
from earlywarn.rulesets.rulesets import get_ruleset

from ews_eval.data.contract import CLOCK_COL, ID_COL, VITAL_ALIASES


def score_ews(
    df: pl.DataFrame,
    ews_model: str = "NEWS",
    imputation_strategy: str | None = None,
    gap_strategy: str | None = None,
    normalize: bool = False
) -> pl.DataFrame:
    """Compute EWS scores for a given DataFrame using the specified EWS model and strategies.

    A gap strategy fills the missing parameters of a row that holds at least one measured
    vital of the ruleset. A grid row with none of them - a slot nobody measured in - stays
    unscored, as it does without a gap strategy: otherwise `assume-worst` would score every
    empty minute at the maximum and the arm would measure the grid, not the patient (on a
    1-minute EMS grid ~80% of the rows are empty). With an imputation strategy the rows
    from the first measured vital of the ruleset on are filled before scoring and stay
    scored; the rows before it hold nothing to carry, so they stay unscored too.
    """
    scored = score(
            df,
            id_col=ID_COL,
            clock_col=CLOCK_COL,
            ruleset_name=ews_model,
            imputation_strategy=imputation_strategy,
            normalize=normalize,
            score_gap_strategy=gap_strategy,
            aliases=VITAL_ALIASES,
            strict=False,
            suppress_warnings=True,
            keep_only_scored_columns=True
        )
    if not leaves_empty_rows_unscored(imputation_strategy, gap_strategy):
        return scored

    params = [p for p in required_parameters(ews_model) if p in df.columns]
    measured = (
        pl.any_horizontal(pl.col(p).is_not_null() for p in params)
        if params else pl.lit(False)
    )
    if imputation_strategy not in (None, "none"):
        # cum_max turns the first True of each patient into True on every later row:
        # "a vital of the ruleset has been measured by now"
        measured = measured.cum_max().over(ID_COL)
    observed = df.sort(ID_COL, CLOCK_COL).select(
        ID_COL,
        CLOCK_COL,
        measured.alias("_observed"),
    )
    value_cols = [c for c in scored.columns if c not in (ID_COL, CLOCK_COL)]
    return (
        scored.join(observed, on=[ID_COL, CLOCK_COL], how="left", maintain_order="left")
        .with_columns(pl.when(pl.col("_observed")).then(pl.col(c)).alias(c) for c in value_cols)
        .drop("_observed")
    )


def leaves_empty_rows_unscored(imputation_strategy: str | None, gap_strategy: str | None) -> bool:
    """Whether `score_ews` blanks rows without a measured vital (see its docstring): every
    gap-strategy arm, with or without imputation.

    Part of the scored cache key for exactly these arms, so only they are re-scored.
    """
    return gap_strategy not in (None, "none")


def required_parameters(ews_model:str) -> list[str]:
    """Return the required parameters for a given EWS model, as contract column names."""
    required_ews_params = get_ruleset(ews_model).get_parameters()
    return [VITAL_ALIASES.get(param, param) for param in required_ews_params]