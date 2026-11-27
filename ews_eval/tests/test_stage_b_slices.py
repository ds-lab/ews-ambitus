from ews_eval.stage_b_slices import point_eval_cfg

EVAL_CFG = {
    "aggregations": ["mean", "max", "latest"],
    "rolling_window_size": ["none", "15m"],
    "time_offsets_range": {"start": 0, "end": 30, "step": 5},
}


def test_point_eval_cfg_keeps_only_the_expanding_window_without_value_cols():
    cfg = point_eval_cfg(EVAL_CFG, {"offset": 30, "value_cols": None})
    assert cfg["time_offsets_range"] == {"start": 30, "end": 30, "step": 1}
    assert cfg["aggregations"] == ["mean", "max", "latest"]
    assert cfg["rolling_window_size"] == ["none"]


def test_point_eval_cfg_narrows_to_the_value_cols():
    value_cols = ["score_raw_mean_none", "score_raw_max_15m"]
    cfg = point_eval_cfg(EVAL_CFG, {"offset": 30, "value_cols": value_cols})
    assert cfg["aggregations"] == ["mean", "max"]
    assert cfg["rolling_window_size"] == ["none", "15m"]
