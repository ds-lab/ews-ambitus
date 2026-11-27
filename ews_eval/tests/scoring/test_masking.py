from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ews_eval.data.contract import CLOCK_COL, ID_COL, VITAL_COLS
from ews_eval.scoring.masking import PANEL_GRINDERS, apply_mask

N = 200
FEATURES = ["sbp", "hr", "o2sat", "rr"]
CFG = {"type": "mcar", "rate": 0.3, "seed": 42}


@pytest.fixture(scope="module")
def cohort() -> pl.DataFrame:
    rng = np.random.default_rng(1)

    def with_gaps(values: np.ndarray, rate: float) -> pl.Series:
        """A vital with natural missingness, as null - the contract forbids sentinels."""
        values = values.copy()
        values[rng.random(N) < rate] = np.nan
        return pl.Series(values).fill_nan(None)

    return pl.DataFrame({
        ID_COL: np.repeat(np.arange(20), 10),
        CLOCK_COL: [datetime(2024, 1, 1) + timedelta(minutes=5 * i) for i in range(N)],
        "sbp": with_gaps(rng.normal(120, 20, N), 0.10),
        "hr": with_gaps(rng.normal(80, 15, N), 0.05),
        "o2sat": with_gaps(rng.normal(96, 3, N), 0.40),
        "rr": with_gaps(rng.normal(18, 4, N), 0.20),
        "gcs": with_gaps(rng.normal(15, 1, N), 0.30),
        "avpu": ["Alert"] * N,  # String under the contract: scoreable, never maskable
    })


def test_removes_exactly_the_flagged_cells(cohort):
    masked, mask = apply_mask(cohort, CFG, FEATURES)

    before = cohort.select(FEATURES).to_numpy()
    after = masked.select(FEATURES).to_numpy()
    flagged = mask.select(FEATURES).to_numpy()

    assert np.array_equal(np.isnan(after), np.isnan(before) | flagged), (
        "the mask and the frame disagree about which cells are gone"
    )
    survived = ~np.isnan(after)
    assert np.array_equal(after[survived], before[survived]), "an unflagged value moved"
    assert not (flagged & np.isnan(before)).any(), "a natural gap was flagged as artificial"

    # the two frames are positionally aligned with the cohort - everything downstream
    # joins them on (patient_id, clock) and would silently mis-pair otherwise
    assert masked.height == mask.height == cohort.height
    assert mask[ID_COL].to_list() == cohort[ID_COL].to_list()
    assert mask[CLOCK_COL].to_list() == cohort[CLOCK_COL].to_list()

    assert masked.schema == cohort.schema, "a dtype changed on the way through numpy"
    assert masked["gcs"].to_list() == cohort["gcs"].to_list(), "a non-feature column moved"
    assert masked["avpu"].to_list() == cohort["avpu"].to_list()


def test_only_present_numeric_columns_are_ablated(cohort):
    # Not cosmetic. NEWS and MEWS both score `avpu`, which is a String, so it is scored on
    # every arm and ablated on none; `temp` is in their rulesets and absent from this
    # cohort. Anything reporting "the masked parameters" has to drop both, or it reports a
    # reconstruction error for a parameter that was never reconstructed.
    _, wide = apply_mask(cohort, CFG, list(VITAL_COLS))
    assert wide["avpu"].sum() == 0, "a String column was masked"
    assert wide["temp"].sum() == 0, "a column the cohort does not have was masked"

    # every vital gets a column whatever the feature list was, so a reader can index the
    # mask without knowing which ruleset produced it
    _, narrow = apply_mask(cohort, CFG, ["sbp"])
    assert narrow.columns == wide.columns == [ID_COL, CLOCK_COL, *VITAL_COLS]
    assert narrow["sbp"].sum() > 0 and narrow["hr"].sum() == 0


def test_features_key_in_the_config_is_inert(cohort):
    # stage_a_compute passes the ruleset's parameter list positionally. A `features:` key
    # in a yaml mask block would read as if it narrowed the ablation, would not, and would
    # still change the cache digest through `mask_identity` - a silent full re-score.
    _, mask = apply_mask(cohort, CFG, FEATURES)
    _, ignored = apply_mask(cohort, {**CFG, "features": ["sbp"]}, FEATURES)
    assert ignored["hr"].sum() > 0, "the config key is being honoured now - update callers"
    assert np.array_equal(ignored.select(FEATURES).to_numpy(), mask.select(FEATURES).to_numpy())


def test_the_draw_depends_on_the_feature_list(cohort):
    # `apply_sparse_mcar` flattens `df.select(features_to_mask)`, so adding a column
    # renumbers the observed index and the same seed lands on different cells. This is why
    # CEWS and NEWS hold *different* mcar_10 masks despite one config and one seed, and why
    # a mask must be resolved through the cache entry of its own (mask, feature-set) pair
    # rather than by mask id.
    _, two = apply_mask(cohort, CFG, ["sbp", "hr"])
    _, three = apply_mask(cohort, CFG, ["sbp", "hr", "o2sat"])
    moved = int((two["sbp"].to_numpy() != three["sbp"].to_numpy()).sum())
    assert moved > 0, "adding a feature left the sbp draw alone - the TODO.md note is stale"
    assert two["sbp"].sum() != 0


@pytest.mark.parametrize("grinder", ["mcar", *PANEL_GRINDERS])
def test_grinders_survive_natural_gaps_and_are_seeded(cohort, grinder):
    # Every panel grinder draws from numpy's *global* legacy RNG and takes no seed argument.
    # The cache treats a mask as a function of its config, so if seeding the global RNG
    # ever stops working, an evicted mask would come back different from the one the scores
    # were built on - and nothing downstream would notice.
    cfg = {"type": grinder, "rate": 0.10, "seed": 42}
    ground, flags = apply_mask(cohort, cfg, FEATURES)

    removed = flags.select(FEATURES).to_numpy()
    source = cohort.select(FEATURES).to_numpy()
    result = ground.select(FEATURES).to_numpy()

    assert removed.sum() > 0, f"{grinder} removed nothing"
    assert not (removed & np.isnan(source)).any(), f"{grinder} flagged a natural gap as an artificial one"
    assert np.array_equal(np.isnan(result), np.isnan(source) | removed), f"{grinder}: the mask and the frame disagree"
    alive = ~np.isnan(result)
    assert np.array_equal(result[alive], source[alive]), f"{grinder} altered a value"
    assert ground.schema == cohort.schema

    _, again = apply_mask(cohort, cfg, FEATURES)
    assert np.array_equal(removed, again.select(FEATURES).to_numpy()), (
        f"{grinder} is not reproducible at a fixed seed - the global RNG seeding broke"
    )
    _, other = apply_mask(cohort, {**cfg, "seed": 7}, FEATURES)
    assert not np.array_equal(removed, other.select(FEATURES).to_numpy()), f"{grinder} ignores the seed entirely"


def test_seq_missing_removes_runs_within_a_trajectory(cohort):
    # the temporal grinders have to see whole trajectories, or their mechanism is a no-op -
    # this is precisely what went wrong with mnar_x
    _, runs = apply_mask(cohort, {"type": "seq_missing", "rate": 0.5, "seq_len": 4}, FEATURES)
    per_patient = (runs.group_by(ID_COL)
                   .agg(pl.sum_horizontal(pl.col(FEATURES).cast(pl.Int64)).sum().alias("n")))
    assert per_patient["n"].max() > 4, (
        "seq_missing never removed a run longer than a single step - the cube has no time axis"
    )


def test_guards(cohort):
    assert apply_mask(cohort, {**CFG, "enabled": False}) == (None, None)
    with pytest.raises(ValueError, match="mnar_y"):
        apply_mask(cohort, {"type": "mnar_y"})

    # nothing numeric left to mask: the cohort comes back untouched with an all-False mask,
    # so a caller never has to special-case the empty feature list
    passthrough, empty = apply_mask(cohort, CFG, ["avpu"])
    assert passthrough.equals(cohort)
    assert empty.select(VITAL_COLS).to_numpy().sum() == 0
    assert empty.height == cohort.height

    # a feature with no observed cell has nothing to draw from
    blank = cohort.with_columns(pl.lit(None, pl.Float64).alias("sbp"))
    assert apply_mask(blank, CFG, ["sbp"])[1]["sbp"].sum() == 0
