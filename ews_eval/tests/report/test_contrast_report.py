import polars as pl
import pytest

from ews_eval.contract import OFFSET_COL
from ews_eval.evaluation.contrasts import OUTPUT_SCHEMA
from ews_eval.report.contrasts import (
    OTHER_COLOR,
    PAIR_PALETTE,
    arm_short,
    contrast_table,
    load_contrasts,
    pair_label,
    with_labels,
)

FWD_MAX = "NEWS|none|forward|none|score_raw_max_none"
FWD_MAX_WORST = "NEWS|none|forward|assume-worst|score_raw_max_none"
TRIAGE = "NEWS|none|none|none|score_raw_triage_none"
TRIAGE_WORST = "NEWS|none|none|assume-worst|score_raw_triage_none"


def rows(family, level, offset, arm_a, arm_b, ews="NEWS", diff=0.01, reject=True):
    """The confirmatory and the secondary row of one contrast, as Stage B writes them."""
    base = {key: None for key in OUTPUT_SCHEMA}
    base.update(
        family=family,
        ews_model=ews,
        level=level,
        **{OFFSET_COL: offset},
        arm_a=arm_a,
        arm_b=arm_b,
        contrast=f"{arm_a} vs {arm_b}",
        n=1000,
        n_pos=50,
        cells=40,
        value_a=0.05 + diff,
        value_b=0.05,
        diff=diff,
        diff_lo=diff - 0.005,
        diff_hi=diff + 0.005,
        bias=0.0,
        draws=10000,
        draws_valid=10000,
    )
    return [
        {
            **base,
            "metric": "auprc",
            "role": "confirmatory",
            "p": 0.001,
            "p_holm": 0.002,
            "reject": reject,
        },
        {**base, "metric": "sens_at_fixed_spec", "role": "secondary", "diff": diff * 4},
    ]


@pytest.fixture
def contrasts() -> pl.DataFrame:
    return pl.DataFrame(
        [
            *rows("repeated_measurement_vs_triage", "none", 30, FWD_MAX, TRIAGE),
            *rows(
                "repeated_measurement_vs_triage",
                "assume-worst",
                30,
                FWD_MAX_WORST,
                TRIAGE_WORST,
                diff=-0.02,
            ),
            *rows("over_time", "5", 5, FWD_MAX, TRIAGE, reject=False),
            *rows("over_time", "30", 30, FWD_MAX, TRIAGE),
            *rows("repeated_measurement_vs_triage", "none", 30, FWD_MAX, TRIAGE, ews="MEWS"),
            *rows(
                "ews_vs_news",
                "MEWS",
                30,
                "MEWS|none|none|none|score_raw_triage_none",
                TRIAGE,
                ews="all",
            ),
        ],
        schema=OUTPUT_SCHEMA,
    )


def test_arm_short_names_what_differs():
    assert arm_short(FWD_MAX) == "forward + max"
    assert arm_short(TRIAGE_WORST) == "triage (assume-worst)"
    assert arm_short("NEWS|none|none|none|score_norm_mean_15m") == "mean norm 15m"
    assert (
        pair_label(FWD_MAX_WORST, TRIAGE_WORST)
        == "forward + max (assume-worst) − triage (assume-worst)"
    )
    # arms of different rulesets name them
    assert (
        pair_label("MEWS|none|none|none|score_raw_triage_none", TRIAGE)
        == "MEWS triage − NEWS triage"
    )


def test_with_labels_colours_pairs_not_rows(contrasts):
    got = with_labels(contrasts)
    by_pair = got.group_by("pair").agg(pl.col("color").unique())
    # one colour per pair - across families and EWS - in the order the families list them
    assert all(len(colors) == 1 for colors in by_pair["color"])
    colours = dict(got.select("pair", "color").unique().iter_rows())
    assert colours["forward + max − triage"] == PAIR_PALETTE[0]
    assert colours["forward + max (assume-worst) − triage (assume-worst)"] == PAIR_PALETTE[1]
    # the across-EWS family is shown on its own, so it starts the palette again
    assert colours["MEWS triage − NEWS triage"] == PAIR_PALETTE[0]

    # only the family that varies the offset reads T=<min>
    assert set(got.filter(pl.col("family") == "over_time")["level_label"]) == {"T=5", "T=30"}
    assert set(got.filter(pl.col("family") != "over_time")["level_label"]) == {
        "none",
        "assume-worst",
        "MEWS",
    }
    assert got["family_label"].unique().sort().to_list() == [
        "ews vs news",
        "over time",
        "repeated measurement vs triage",
    ]


def test_with_labels_greys_pairs_beyond_the_palette():
    aggregations = ["max", "mean", "median", "min", "ewm", "std", "latest"]
    contrasts = pl.DataFrame(
        [
            contrast_row
            for aggregation in aggregations
            for contrast_row in rows(
                "repeated_measurement_vs_triage",
                aggregation,
                30,
                f"NEWS|none|forward|none|score_raw_{aggregation}_none",
                TRIAGE,
            )
        ],
        schema=OUTPUT_SCHEMA,
    )
    colours = dict(with_labels(contrasts).select("pair", "color").unique().iter_rows())
    assert [colours[f"forward + {aggregation} − triage"] for aggregation in aggregations] == [
        *PAIR_PALETTE,
        *[OTHER_COLOR] * (len(aggregations) - len(PAIR_PALETTE)),
    ]


def test_contrast_table_is_one_row_per_test(contrasts):
    table = contrast_table(contrasts)
    assert table.height == 6
    assert table.columns[:5] == ["family", "ews_model", "level", OFFSET_COL, "pair"]
    for col in (
        "auprc_a",
        "auprc_b",
        "auprc_diff",
        "auprc_lo",
        "auprc_hi",
        "p",
        "p_holm",
        "reject",
        "draws",
        "sens_at_fixed_spec_diff",
        "sens_at_fixed_spec_lo",
        "sens_at_fixed_spec_hi",
    ):
        assert col in table.columns
    worst = table.filter(pl.col("level") == "assume-worst").row(0, named=True)
    assert worst["auprc_diff"] == pytest.approx(-0.02)
    assert worst["sens_at_fixed_spec_diff"] == pytest.approx(-0.08)


def test_load_contrasts_is_none_without_the_file(tmp_path, contrasts):
    assert load_contrasts(tmp_path) is None
    contrasts.write_parquet(tmp_path / "contrasts.parquet")
    assert load_contrasts(tmp_path).equals(contrasts)


def test_the_section_renders(contrasts):
    from ews_eval.report.contrasts_html import contrast_section, metric_options

    assert metric_options(contrasts) == [
        ("auprc", "AUPRC (tested)"),
        ("sens_at_fixed_spec", "Sensitivity @ fixed Sp (CI only)"),
    ]
    layout, callback = contrast_section(
        contrasts,
        {
            "manifest": {
                "contrasts": {
                    "confirmatory": "auprc",
                    "alpha": 0.05,
                    "draws": 10000,
                    "cohort": "reaching_end",
                    "offset": 30,
                }
            }
        },
    )
    assert callback is not None
    assert "Paired contrasts" in layout.children[0].text
