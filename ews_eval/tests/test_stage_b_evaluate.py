from datetime import datetime

import polars as pl
import pytest

from ews_eval.data.contract import CLOCK_COL, ID_COL, LABEL_COL
from ews_eval.stage_b_evaluate import align

#   pid  scored rows   label   in the aligned frame
#   a    2             1       both rows, label 1 on each
#   b    1             0       its row
#   c    1             -       dropped: no label, nothing to score against
#   d    -             1       dropped: a label without scores has nothing to score
SCORED = pl.DataFrame({
    ID_COL: [1, 1, 2, 3],
    CLOCK_COL: [datetime(2024, 1, 1, 0, m) for m in (0, 5, 0, 0)],
    "NEWS_total_score": [3.0, None, 1.0, 5.0],
})
LABELS = pl.DataFrame({ID_COL: [1, 2, 4], LABEL_COL: [1, 0, 1]}, schema={ID_COL: pl.Int64, LABEL_COL: pl.Int8})


def test_align_is_an_inner_join_on_the_patient():
    got = align(SCORED, LABELS)
    assert got.select(ID_COL, LABEL_COL).rows() == [(1, 1), (1, 1), (2, 0)], got
    # a row with a null score is still a row - the window step decides what it means
    assert got["NEWS_total_score"].to_list() == [3.0, None, 1.0]
    assert got.columns == [*SCORED.columns, LABEL_COL]


@pytest.mark.parametrize("label_dtype", [pl.Float64, pl.String, pl.Int32])
def test_align_refuses_an_id_dtype_mismatch(label_dtype):
    # NEMSIS PcrKeys are Float64; joined against Int64 ids they match nothing, silently
    labels = LABELS.with_columns(pl.col(ID_COL).cast(label_dtype))
    with pytest.raises(TypeError, match="dtype mismatch"):
        align(SCORED, labels)


def test_contrast_columns_lists_every_window_and_triage_column(tmp_path):
    from types import SimpleNamespace

    from ews_eval.stage_b_evaluate import contrast_columns, triage_gaps

    path = tmp_path / "scored.parquet"
    pl.DataFrame({"NEWS_total_score": [1.0], "NEWS_total_score_normalized": [0.1]}).write_parquet(path)
    item = lambda imputation, gap: SimpleNamespace(  # noqa: E731
        ews_model="NEWS", mask_cfg={"id": "none"}, imputation_strategy=imputation,
        gap_strategy=gap, scored_entry=SimpleNamespace(path=path),
    )
    available = [item("forward", None), item("forward", "assume-worst")]
    eval_cfg = {"aggregations": ["max", "latest"], "rolling_window_size": ["none", "15m"]}

    assert triage_gaps(available, "NEWS") == [None, "assume-worst"]

    got = contrast_columns(available, eval_cfg, triage=True, normalize=False)
    assert got[("NEWS", "none", "forward", None)] == {
        f"score_{kind}_{agg}_{size}"
        for kind in ("raw", "norm") for agg in ("max", "latest") for size in ("none", "15m")
    }
    # triage: once per gap strategy, no imputation, raw only without `normalize`
    assert got[("NEWS", "none", None, "assume-worst")] == {"score_raw_triage_none"}
    assert ("NEWS", "none", None, None) in got
    assert contrast_columns(available, eval_cfg, triage=False, normalize=False).keys() == {
        ("NEWS", "none", "forward", None), ("NEWS", "none", "forward", "assume-worst"),
    }


def test_load_eval_cfg_reads_a_referenced_contrasts_file(tmp_path):
    from ews_eval.stage_b_evaluate import contrasts_file, load_eval_cfg

    (tmp_path / "contrasts").mkdir()
    (tmp_path / "contrasts" / "shared.yaml").write_text("draws: 500\nfamilies: []\n")
    eval_path = tmp_path / "endpoint.yaml"
    eval_path.write_text(
        "evaluation:\n  label: {type: mortality}\n  contrasts: contrasts/shared.yaml\n"
    )

    # resolved against the eval config's folder, and read in as if written inline
    assert contrasts_file(eval_path) == tmp_path / "contrasts" / "shared.yaml"
    assert load_eval_cfg(eval_path)["contrasts"] == {"draws": 500, "families": []}

    # an inline block is not a file, and a missing file is refused
    eval_path.write_text("evaluation:\n  label: {type: mortality}\n  contrasts: {draws: 500}\n")
    assert contrasts_file(eval_path) is None
    eval_path.write_text("evaluation:\n  label: {type: mortality}\n  contrasts: contrasts/gone.yaml\n")
    with pytest.raises(SystemExit, match="does not exist"):
        load_eval_cfg(eval_path)


# The sensitivity analysis keeps only patients with enough measured grid slots up to T_max.
#   pid  slots in [t0, t0 + 10]                     measured slots  reaches 10
#   1    0 hr, 5 empty, 10 sbp, 15 hr (after T)     2               yes
#   2    0 hr, 5 o2sat, 10 rr                       3               yes
#   3    0 hr, 5 hr                                 2               no
#   4    0 hr, 5 hr, 10 hr                          3               yes, but no label
GRID = pl.DataFrame(
    {
        ID_COL: [1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4],
        CLOCK_COL: [datetime(2024, 1, 1, 0, m) for m in (0, 5, 10, 15, 0, 5, 10, 0, 5, 0, 5, 10)],
        "hr": [80.0, None, None, 90.0, 80.0, None, None, 80.0, 81.0, 70.0, 71.0, 72.0],
        "sbp": [None, None, 120.0, None, None, None, None, None, None, None, None, None],
        "o2sat": [None, None, None, None, None, 97.0, None, None, None, None, None, None],
        "rr": [None, None, None, None, None, None, 16.0, None, None, None, None, None],
        # not an EWS vital: a slot with only this value counts as empty
        "dbp": [None, 70.0, None, None, None, None, None, None, None, None, None, None],
    }
)
GRID_LABELS = pl.DataFrame(
    {ID_COL: [1, 2, 3], LABEL_COL: [1, 0, 1]}, schema={ID_COL: pl.Int64, LABEL_COL: pl.Int8}
)


def test_restrict_to_observed_slots_counts_measured_slots_up_to_t_max():
    from ews_eval.stage_b_evaluate import restrict_to_observed_slots

    # patient 1: the slot after T_max and the dbp-only slot do not count, so 2 < 3
    got = restrict_to_observed_slots(GRID, GRID_LABELS, t_max=10, minimum=3)
    assert got.rows() == [(2, 0)], got
    # the slot at exactly t0 + T_max counts; patient 3 never reaches T_max but keeps its
    # 2 slots - reaching T_max is the windowing's rule, not this one
    got = restrict_to_observed_slots(GRID, GRID_LABELS, t_max=10, minimum=2)
    assert got.sort(ID_COL).rows() == [(1, 1), (2, 0), (3, 1)], got
    assert got.columns == GRID_LABELS.columns


def test_evaluation_flow_adds_the_observed_slot_step():
    from ews_eval.stage_b_evaluate import evaluation_flow

    flow = evaluation_flow(GRID, GRID_LABELS, t_max=10, minimum_slots=3)
    assert flow.rows() == [
        ("cohort", 4, None),
        ("labelled", 3, 2),
        ("reaching_end (T_max = 10)", 2, 1),
        (">= 3 observed slots up to T_max", 1, 0),
    ], flow
    # without the rule the flow is unchanged
    assert evaluation_flow(GRID, GRID_LABELS, t_max=10).height == 3



def test_arms_by_triage_groups_every_arm_under_its_own_ews_and_gap_strategy():
    from types import SimpleNamespace

    from ews_eval.stage_b_evaluate import arms_by_triage

    def item(ews_model, imputation, gap):
        return SimpleNamespace(
            ews_model=ews_model,
            imputation_strategy=imputation,
            gap_strategy=gap,
        )

    news_forward = item("NEWS", "forward", None)
    news_worst = item("NEWS", "forward", "assume-worst")
    news_none_worst = item("NEWS", None, "assume-worst")
    mews_forward = item("MEWS", "forward", "assume-worst")
    available = [news_worst, mews_forward, news_forward, news_none_worst]

    got = arms_by_triage(available)
    # one group per triage baseline Stage B scores - per EWS every gap strategy its arms use
    # plus none at all, in the order of triage_gaps - each holding the arms that subtract it
    assert list(got) == [
        ("MEWS", None),
        ("MEWS", "assume-worst"),
        ("NEWS", None),
        ("NEWS", "assume-worst"),
    ]
    assert got[("MEWS", None)] == []
    assert got[("MEWS", "assume-worst")] == [mews_forward]
    assert got[("NEWS", None)] == [news_forward]
    assert got[("NEWS", "assume-worst")] == [news_worst, news_none_worst]
