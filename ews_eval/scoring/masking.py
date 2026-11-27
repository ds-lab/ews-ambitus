import polars as pl
import numpy as np
from pygrinder import block_missing, mnar_nonuniform, mnar_t, rdo, seq_missing

from ews_eval.data.contract import CLOCK_COL, ID_COL, VITAL_COLS

# Grinders whose mechanism is temporal - they mask runs of consecutive steps, so they need
# the trajectory as an axis and get a (patient, step, feature) cube instead of the flat
# matrix. Value -> (function, the mask_cfg keys it reads).
PANEL_GRINDERS = {
    "mnar_t": (mnar_t, lambda cfg: {
        "cycle": cfg.get("cycle", 20), "pos": cfg.get("pos", 10), "scale": cfg.get("scale", 3),
    }),
    "seq_missing": (seq_missing, lambda cfg: {
        "p": cfg.get("rate", 0.10), "seq_len": cfg.get("seq_len", 3),
    }),
    "block_missing": (block_missing, lambda cfg: {
        "factor": cfg.get("factor", 0.10), "block_len": cfg.get("block_len", 3),
        "block_width": cfg.get("block_width", 2),
    }),
    "mnar_nonuniform": (mnar_nonuniform, lambda cfg: {
        "p": cfg.get("rate", 0.10), "increase_factor": cfg.get("increase_factor", 0.5),
    }),
}


def _panel_index(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Row -> its (patient, step) slot in a dense cube, and the cube's shape.
    """
    idx = df.select(
        (pl.col(ID_COL).rank("dense") - 1).cast(pl.Int64).alias("patient"),
        (pl.col(CLOCK_COL).rank("ordinal").over(ID_COL) - 1).cast(pl.Int64).alias("step"),
    )
    patient, step = idx["patient"].to_numpy(), idx["step"].to_numpy()
    return patient, step, int(patient.max()) + 1, int(step.max()) + 1


def _grind_panel(df: pl.DataFrame, X_target: np.ndarray, mask_type: str, mask_cfg: dict) -> np.ndarray:
    """Run a panel grinder on the (patient, step, feature) cube, back to (row, feature)."""
    grinder, read_cfg = PANEL_GRINDERS[mask_type]
    patient, step, n_patients, n_steps = _panel_index(df)

    cube = np.full((n_patients, n_steps, X_target.shape[1]), np.nan)
    cube[patient, step] = X_target
    ground = grinder(cube, **read_cfg(mask_cfg))
    if isinstance(ground, tuple):
        ground = ground[0]  # mnar_nonuniform also hands back the probabilities it used
    return ground[patient, step]


def apply_mask(df: pl.DataFrame, mask_cfg: dict, features_to_mask: list[str] = VITAL_COLS) -> tuple[pl.DataFrame, pl.DataFrame]:
    if not mask_cfg.get("enabled", True):
        return None, None

    mask_type = mask_cfg["type"]
    experiment_seed = mask_cfg.get("seed", 42)

    np.random.seed(experiment_seed)

    # only mask numerics
    features_to_mask = [
        c for c in features_to_mask
        if c in df.columns and df.schema[c].is_numeric()
    ]
    if not features_to_mask:
        return df, df.select([ID_COL, CLOCK_COL]).with_columns(
            [pl.lit(False).alias(c) for c in VITAL_COLS]
        )

    X_target = df.select(features_to_mask).to_numpy().astype(np.float64)
    
    # if all of X_target is NaN, the grinders will fail to draw anything, so return the original df and an all-False mask
    if np.isnan(X_target).all():
        return df, df.select([ID_COL, CLOCK_COL]).with_columns(
            [pl.lit(False).alias(c) for c in VITAL_COLS]
        )

    if mask_type == "mcar":
        X_masked = rdo(X_target, p=mask_cfg.get("rate", 0.10))
    elif mask_type in PANEL_GRINDERS:
        X_masked = _grind_panel(df, X_target, mask_type, mask_cfg)
    else:
        raise ValueError(f"unknown mask type: {mask_type}")

    final_artificial_mask = np.isnan(X_masked) & ~np.isnan(X_target)

    masked_df = df.with_columns(
        [
            pl.Series(name, X_masked[:, i])
            .fill_nan(None)
            .cast(df.schema[name])
            .alias(name)
            for i, name in enumerate(features_to_mask)
        ]
    )
    
    mask_exprs = []
    for col in dict.fromkeys([*VITAL_COLS, *features_to_mask]):
        if col in features_to_mask:
            idx = features_to_mask.index(col)
            mask_exprs.append(pl.Series(col, final_artificial_mask[:, idx]))
        else:
            mask_exprs.append(pl.lit(False).alias(col))
            
    artificial_mask_df = df.select([ID_COL, CLOCK_COL]).with_columns(mask_exprs)
    
    return masked_df, artificial_mask_df
