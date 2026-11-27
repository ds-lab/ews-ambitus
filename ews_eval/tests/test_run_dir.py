"""`make_run_dir`: every run gets its own directory, even within one second."""

from datetime import datetime

from ews_eval import stage_a_compute


class _FrozenClock:
    @staticmethod
    def now() -> datetime:
        return datetime(2026, 1, 1, 12, 0, 0)


def test_runs_in_the_same_second_get_their_own_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(stage_a_compute, "datetime", _FrozenClock)
    run_dirs = [
        stage_a_compute.make_run_dir(tmp_path, "experiment.yaml", "compute") for _ in range(3)
    ]
    assert [run_dir.name for run_dir in run_dirs] == [
        "20260101_120000",
        "20260101_120000_02",
        "20260101_120000_03",
    ]
    assert all(run_dir.is_dir() for run_dir in run_dirs)
    # lexical order stays chronological - `newest_run` relies on it
    assert sorted(run_dirs) == run_dirs
