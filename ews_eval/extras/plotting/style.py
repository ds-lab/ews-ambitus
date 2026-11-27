"""Sizes, fonts and colours the figures of `ews_eval.extras.plotting` share.

Figures drawn at their printed size: 16 cm wide (a full text width) with 7 pt text, so a
document includes them unscaled. Colours are Okabe-Ito, and every series also has its own
marker shape, so a figure reads in greyscale and under colour-vision deficiency.
"""

CENTIMETRE = 1 / 2.54  # in inches, the unit of figsize
FIGURE_WIDTH = 16 * CENTIMETRE
FIGURE_FONT = {
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
}
DPI = 600
GRID_COLOR = "#e6e6e6"

ENDPOINT_LABELS = {
    "mortality": "48-hour mortality",
    "sepsis": "Sepsis",
    "icu": "ICU admission",
}
ENDPOINT_COLORS = {
    "mortality": "#0072B2",
    "sepsis": "#D55E00",
    "icu": "#009E73",
}
ENDPOINT_MARKERS = {
    "mortality": "o",
    "sepsis": "s",
    "icu": "^",
}
EWS_COLORS = {
    "NEWS": "#0072B2",
    "MEWS": "#D55E00",
    "CEWS": "#009E73",
    "qSOFA": "#CC79A7",
}
EWS_MARKERS = {
    "NEWS": "o",
    "MEWS": "s",
    "CEWS": "^",
    "qSOFA": "D",
}
METRIC_LABELS = {
    "auprc": "AUPRC",
    "auroc": "AUROC",
}
