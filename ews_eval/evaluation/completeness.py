"""
Time to a complete parameter set: how long after t0 a patient first has every vital an EWS
needs, rather than only some of them.

The cohort clock starts at the first measured vital, but a crew rarely takes every vital at
once: heart rate may come with the first monitor reading and GCS ten minutes later. Until
the last required vital arrives the scorer works with a partial set. This module measures
that delay per patient and turns it into curves of the share of patients complete over time.

Two notions of "complete" at minute t:
  * cumulative - every required vital has been observed at least once by t;
  * fresh      - every required vital has been observed within the last `fresh_min` minutes,
                 so a set held together by a 40-minute-old heart rate does not count.

A trajectory that ends before it is complete is censored, not a failure: missions are short
and the patient may well have been completed after handover. The curves are therefore
Kaplan-Meier estimates (1 - S(t)) over the minutes since t0, next to the plain share of
patients that are complete by the end of their own trajectory.

A required vital the cohort does not carry at all (MC-MED has no `avpu`) cannot hold up
completion and is left out - the same parameters the scorer, run with `strict=False`, can
actually use. Which ones were left out is reported next to every number.
"""
from pathlib import Path

import polars as pl

from ews_eval.data.contract import CLOCK_COL, ID_COL, LABEL_COL

MINUTE_COL = "minute"
FOLLOW_COL = "follow_min"
GROUP_COL = "group"
ALL_GROUP = "all"

CHECKPOINTS_MIN = [0, 5, 10, 15, 30, 60]
RMST_MIN = 60


def item_name(kind: str, item: str, fresh_min: int | None = None) -> str:
    """Column of the per-patient table holding one item's event minute."""
    return f"{kind}_{item}" + (f"_fresh{fresh_min}" if fresh_min else "")


def ews_parameters(
    rulesets: dict[str, list[str]], available: list[str]
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Split every ruleset's parameters into the ones the cohort carries and the absent ones.

    Returns:
        (present, absent): EWS -> parameters. An EWS with nothing present is dropped from
        `present` - it can never be scored, let alone completed.
    """
    present = {ews: [p for p in params if p in available] for ews, params in rulesets.items()}
    absent = {ews: [p for p in params if p not in available] for ews, params in rulesets.items()}
    return {ews: params for ews, params in present.items() if params}, absent


def completion_times(
    df: pl.DataFrame,
    rulesets: dict[str, list[str]],
    fresh_min: int | None = 15,
) -> pl.DataFrame:
    """One row per patient: when each vital was first seen and when each EWS became complete.

    Args:
        df: cohort rows (`patient_id`, `clock`, vitals), optionally with `label`.
        rulesets: EWS -> its parameters, already restricted to the ones `df` carries.
        fresh_min: window of the fresh variant in minutes; None or 0 skips it.

    Returns:
        `patient_id` [+ `label`], `follow_min` (last minute of the trajectory) and, each a
        minute since t0 or null for never: `first_<vital>` for every vital some ruleset
        uses, `ews_<EWS>` (cumulative) and `ews_<EWS>_fresh<W>` (fresh).
    """
    params = sorted({p for features in rulesets.values() for p in features})
    minute = (pl.col(CLOCK_COL) - pl.col(CLOCK_COL).min().over(ID_COL)).dt.total_minutes()

    frame = df.sort([ID_COL, CLOCK_COL]).with_columns(minute.alias(MINUTE_COL))
    aggs = [
        pl.col(MINUTE_COL).max().alias(FOLLOW_COL),
        *[
            pl.col(MINUTE_COL).filter(pl.col(p).is_not_null()).min().alias(item_name("first", p))
            for p in params
        ],
    ]
    if LABEL_COL in frame.columns:
        aggs.insert(0, pl.col(LABEL_COL).first())

    if fresh_min:
        # minute of the latest observation of each vital up to and including this row
        last_seen = {f"_seen_{p}": pl.when(pl.col(p).is_not_null()).then(pl.col(MINUTE_COL))
                     .forward_fill().over(ID_COL) for p in params}
        frame = frame.with_columns(**last_seen)
        for ews, features in rulesets.items():
            fresh = pl.all_horizontal(
                (pl.col(MINUTE_COL) - pl.col(f"_seen_{p}")) <= fresh_min for p in features
            )
            aggs.append(
                pl.col(MINUTE_COL).filter(fresh).min().alias(item_name("ews", ews, fresh_min))
            )

    per_patient = frame.group_by(ID_COL).agg(aggs)

    # cumulative: complete once the last of its vitals has been seen for the first time -
    # never, if one of them never was
    firsts = {ews: [pl.col(item_name("first", p)) for p in features] for ews, features in rulesets.items()}
    per_patient = per_patient.with_columns(
        pl.when(pl.all_horizontal(c.is_not_null() for c in cols))
        .then(pl.max_horizontal(cols))
        .alias(item_name("ews", ews))
        for ews, cols in firsts.items()
    )
    return per_patient.sort(ID_COL)


def to_long(per_patient: pl.DataFrame) -> pl.DataFrame:
    """Per-patient table -> one row per patient, item and group (`all`, `label=0`, `label=1`)."""
    items = [col for col in per_patient.columns if col.startswith(("first_", "ews_"))]
    index = [ID_COL, FOLLOW_COL] + ([LABEL_COL] if LABEL_COL in per_patient.columns else [])
    long = per_patient.unpivot(index=index, on=items, variable_name="item", value_name="event_min")

    groups = [long.with_columns(pl.lit(ALL_GROUP).alias(GROUP_COL))]
    if LABEL_COL in long.columns:
        groups.append(long.with_columns(
            pl.format("label={}", pl.col(LABEL_COL)).alias(GROUP_COL)
        ))
    return pl.concat(groups).select(ID_COL, GROUP_COL, "item", "event_min", FOLLOW_COL)


def completion_curves(long: pl.DataFrame) -> pl.DataFrame:
    """Kaplan-Meier share of patients complete by each minute, per group and item.

    A patient leaves the risk set at their event minute, or - censored - at the last minute
    of their trajectory. The grid is discrete, so a patient censored at t still counts as at
    risk at t: their trajectory includes that minute and they were not complete in it.
    """
    by = [GROUP_COL, "item"]
    times = long.with_columns(
        pl.coalesce("event_min", FOLLOW_COL).alias("t"),
        pl.col("event_min").is_not_null().alias("_event"),
    )
    return (
        times.group_by([*by, "t"])
        .agg(pl.col("_event").sum().alias("events"), pl.len().alias("_leaving"))
        .sort([*by, "t"])
        .with_columns(pl.col("_leaving").cum_sum(reverse=True).over(by).alias("at_risk"))
        .with_columns(
            (1 - (1 - pl.col("events") / pl.col("at_risk")).cum_prod().over(by))
            .alias("complete_share")
        )
        .select(*by, "t", "at_risk", "events", "complete_share")
    )


def completion_summary(
    long: pl.DataFrame,
    curves: pl.DataFrame,
    checkpoints: list[int] = CHECKPOINTS_MIN,
    rmst_min: int = RMST_MIN,
) -> pl.DataFrame:
    """Per group and item, in minutes since t0:

    * `patients`, `complete_by_end`: share complete by the end of their own trajectory;
    * `km_q25_min`, `km_median_min`, `km_q75_min`: first minute the KM share reaches
      25/50/75% - null when it never does ("not reached"). Accounts for censoring, so this
      is the time to report;
    * `rmst<N>_incomplete_min`: restricted mean time without a complete set within the first
      N minutes, the area under the KM survival curve. A censoring-aware mean that exists
      even where the median is not reached, which makes it the number to compare groups by;
    * `completers_{mean,sd,q25,median,q75}_min`: plain statistics over the patients who did
      complete. Descriptive only - they condition on completing, so they say nothing about
      the share that never does and must be read next to `complete_by_end`;
    * `at_<c>min`: KM share complete at each checkpoint minute.
    """
    by = [GROUP_COL, "item"]
    event = pl.col("event_min").drop_nulls()
    observed = long.group_by(by).agg(
        pl.len().alias("patients"),
        pl.col("event_min").is_not_null().mean().alias("complete_by_end"),
        event.mean().alias("completers_mean_min"),
        event.std().alias("completers_sd_min"),
        event.quantile(0.25).alias("completers_q25_min"),
        event.median().alias("completers_median_min"),
        event.quantile(0.75).alias("completers_q75_min"),
    )
    quartiles = curves.group_by(by).agg(
        pl.col("t").filter(pl.col("complete_share") >= q).min().alias(f"km_{name}_min")
        for q, name in [(0.25, "q25"), (0.5, "median"), (0.75, "q75")]
    )
    # area under S(t) = 1 - complete_share up to rmst_min: S holds from one step to the next
    # (1 before the first), and the last step carries on to rmst_min
    rmst_col = f"rmst{rmst_min}_incomplete_min"
    rmst = (
        curves.filter(pl.col("t") <= rmst_min).sort("t")
        .with_columns(
            (1 - pl.col("complete_share")).shift(fill_value=1.0).over(by).alias("_s_before"),
            pl.col("t").shift(fill_value=0).over(by).alias("_t_before"),
        )
        .group_by(by).agg(
            (pl.col("_s_before") * (pl.col("t") - pl.col("_t_before"))).sum().alias("_area"),
            ((1 - pl.col("complete_share").last()) * (rmst_min - pl.col("t").last())).alias("_tail"),
        )
        .select(*by, (pl.col("_area") + pl.col("_tail")).alias(rmst_col))
    )
    # the curve is a step function: the value at a checkpoint is the last step at or before it
    # (no step yet means nobody complete yet)
    steps = curves.sort("t")
    summary = (
        observed.join(quartiles, on=by, how="left")
        .join(rmst, on=by, how="left")
        .with_columns(pl.col(rmst_col).fill_null(float(rmst_min)))
    )
    for c in checkpoints:
        at = (
            steps.filter(pl.col("t") <= c)
            .group_by(by).agg(pl.col("complete_share").last().alias(f"at_{c}min"))
        )
        summary = summary.join(at, on=by, how="left").with_columns(
            pl.col(f"at_{c}min").fill_null(0.0)
        )
    return summary.sort(by)


def print_summary(summary: pl.DataFrame, checkpoints: list[int] = CHECKPOINTS_MIN) -> None:
    """The summary as a table - one block per group. NR: the KM share never reaches it."""
    rmst_col = next(c for c in summary.columns if c.startswith("rmst"))
    marks = "".join(f"{f'{c}min':>8}" for c in checkpoints)

    def minute(value) -> str:
        return "NR" if value is None else f"{value:.0f}"

    for group in summary[GROUP_COL].unique().sort().to_list():
        rows = summary.filter(pl.col(GROUP_COL) == group).rows(named=True)
        print(f"\n  [{group}] KM share complete by minute; KM median [Q1-Q3], NR = not reached; "
              f"{rmst_col.split('_')[0].upper()} = mean minutes incomplete")
        print(f"    {'item':<22} {'patients':>9} {'by end':>8}{marks} {'KM median':>14} {'RMST':>6}")
        for row in rows:
            shares = "".join(f"{row[f'at_{c}min']:>8.1%}" for c in checkpoints)
            km = (f"{minute(row['km_median_min'])} "
                  f"[{minute(row['km_q25_min'])}-{minute(row['km_q75_min'])}]")
            print(f"    {row['item']:<22} {row['patients']:>9,} {row['complete_by_end']:>8.1%}"
                  f"{shares} {km:>14} {row[rmst_col]:>6.1f}")


def plot_curves(
    curves: pl.DataFrame,
    path: Path,
    title: str,
    absent: dict[str, list[str]] | None = None,
    horizon_min: int = 60,
) -> None:
    """One panel per kind of item (EWS cumulative, EWS fresh, first observation per vital);
    one colour per item, solid for label=1 and dashed for label=0. An EWS missing some of its
    parameters says which in its legend entry."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def kind(item: str) -> str:
        if item.startswith("first_"):
            return "first observation"
        return "EWS fresh" if "_fresh" in item else "EWS cumulative"

    panels = [k for k in ["EWS cumulative", "EWS fresh", "first observation"]
              if any(kind(i) == k for i in curves["item"].unique().to_list())]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.2), sharey=True,
                             squeeze=False)
    styles = {"label=1": "-", "label=0": "--", ALL_GROUP: ":"}
    style_names = {"-": "solid", "--": "dashed", ":": "dotted"}
    absent = absent or {}
    groups = [g for g in ["label=1", "label=0"] if g in curves[GROUP_COL].unique().to_list()] \
        or [ALL_GROUP]

    for ax, panel in zip(axes[0], panels):
        items = sorted(i for i in curves["item"].unique().to_list() if kind(i) == panel)
        colors = plt.cm.tab10.colors
        for n, item in enumerate(items):
            label = item.removeprefix("first_").removeprefix("ews_")
            missing = absent.get(label.split("_fresh")[0]) if item.startswith("ews_") else None
            if missing:
                label += f" (no {', '.join(missing)})"
            for group in groups:
                curve = curves.filter(
                    (pl.col("item") == item) & (pl.col(GROUP_COL) == group)
                    & (pl.col("t") <= horizon_min)
                ).sort("t")
                if curve.height == 0:
                    continue
                ax.step(curve["t"], curve["complete_share"], where="post",
                        color=colors[n % len(colors)], linestyle=styles[group],
                        label=label if group == groups[0] else None)
        ax.set_title(panel)
        ax.set_xlabel("minutes since first vital")
        ax.set_xlim(0, horizon_min)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    axes[0][0].set_ylabel("share of patients complete (KM)")
    style_note = ", ".join(f"{style_names[styles[g]]} = {g}" for g in groups)
    fig.suptitle(f"{title}   ({style_note})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_completeness(
    df: pl.DataFrame,
    rulesets: dict[str, list[str]],
    out_dir: Path,
    fresh_min: int | None = 15,
    title: str = "",
) -> dict:
    """Compute, print and write the completeness analysis of one cohort.

    Writes to `out_dir`: `per_patient.parquet`, `curves.csv`, `summary.csv`, `curves.png`.

    Returns:
        what the manifest records: parameters left out per EWS, the fresh window, the files.
    """
    present, absent = ews_parameters(rulesets, list(df.columns))
    for ews, params in absent.items():
        if params:
            print(f"  {ews}: cohort lacks {', '.join(params)} - completeness over "
                  f"{', '.join(present.get(ews, [])) or 'nothing (skipped)'}")
    if not present:
        print("  no EWS has a single parameter in this cohort - completeness skipped")
        return {"skipped": True, "absent_parameters": absent}

    per_patient = completion_times(df, present, fresh_min)
    long = to_long(per_patient)
    curves = completion_curves(long)
    summary = completion_summary(long, curves)
    print_summary(summary)

    out_dir.mkdir(parents=True, exist_ok=True)
    per_patient.write_parquet(out_dir / "per_patient.parquet")
    curves.write_csv(out_dir / "curves.csv")
    summary.write_csv(out_dir / "summary.csv")
    plot_curves(curves, out_dir / "curves.png", title, absent)
    print(f"\n  completeness written to {out_dir}")

    return {
        "fresh_min": fresh_min,
        "parameters": present,
        "absent_parameters": {ews: params for ews, params in absent.items() if params},
        "files": ["per_patient.parquet", "curves.csv", "summary.csv", "curves.png"],
    }
