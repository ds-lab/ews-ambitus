"""Stage C presentation layer for a technical-error run: one self-contained HTML page.

Same construction as `html.py` - bokeh with `file_html(..., INLINE, ...)`, so the
result is a single file that opens offline, and every interaction is a CustomJS callback
over one ColumnDataSource holding the whole metrics frame.

The form differs because the data does. There is no time axis here, so nothing is a curve:
a tech run is a grid of (arm x target) cells, pinned to one (ews, mask, reference, level).

The grid is drawn as several panels rather than one, and the rule is one panel per *unit*.
A parameter target is a sub-score on a 0-3 scale and a `total` is their sum on a 0-20 one;
a single colour ramp stretched across both paints every parameter cell in one flat step
and hides the comparison the stage is for. Each panel therefore carries its own mapper and
its own colour bar, and the footnotes say so - the gap between panels means "do not
compare across me".

The two BokehJS constraints from `html.py` apply unchanged: a python dict handed to
`CustomJS(args=...)` arrives as a JS `Map`, so lookup tables are passed as lists indexed
positionally; and a `Div` renders into a shadow root, so its content is styled inline.
"""
import polars as pl
from bokeh.document import Document
from bokeh.embed import file_html
from bokeh.events import DocumentReady
from bokeh.layouts import column, row
from bokeh.models import (
    ColorBar,
    ColumnDataSource,
    CustomJS,
    Div,
    FactorRange,
    HoverTool,
    LinearColorMapper,
    Select,
    Spacer,
)
from bokeh.plotting import figure
from bokeh.resources import INLINE

from ews_eval.evaluation.technical_error import (
    LEVEL_COL,
    PARAM_REFERENCE,
    REF_COL,
    SPREAD_COLS,
    TARGET_COL,
)
from ews_eval.report.notes import notes_html, questions_table
from ews_eval.report.tech import (
    ARM_COL,
    ARM_COLS,
    BASELINE_ARM,
    DIVERGING_METRICS,
    PIN_COLS,
    TECH_METRIC_CHOICES,
    arm_order,
    target_order,
)

# --- palette ------------------------------------------------------------------------
# Sequential: one hue, light -> dark, for a magnitude that starts at zero. These are the
# documented blue ramp's steps 100..700.
SEQUENTIAL = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
]

# Diverging: the same blue against a red arm mirrored step for step on it (equal OKLCH
# lightness and chroma at the red hue), around a neutral gray midpoint. Used for `bias`
# alone, where the sign is the finding: blue = the arm under-scores against the reference,
# red = it over-scores. A hue at the midpoint would read as a value rather than as zero.
DIVERGING = [
    "#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4",
    "#f0efec",
    "#f1aea8", "#e4857e", "#d75853", "#b13f3c", "#892b2a",
]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#898781"
INK_ON_DARK = "#ffffff"
# A cell with no covered observation is not a small error - it is no measurement at all,
# so it is drawn out of the ramp entirely rather than as the ramp's lightest step.
BLANK_FILL = "#f4f3f0"
BLANK_HATCH = "#d5d4cd"

# How many arms the ranking line names. The grid itself is left alone: the arms are
# already ordered by how many levers they pull, and marking rows inside that order fights
# with it - the line under the pins says who won without moving anything.
RANK_TOP_N = 3

# Room for one column of cells plus the panel's own colour bar.
SCORE_PANEL_WIDTH = 210
_ROW_HEIGHT = 34
_CHROME_HEIGHT = 110


def _needs_light_ink(hex_color: str) -> bool:
    """Whether white text out-contrasts black text on this step (WCAG relative luminance).

    A value printed on a ramp step has to stay readable at both ends of it, so the ink is
    chosen per step rather than fixed - white on the dark half, near-black on the light.
    """
    channels = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    on_white = 1.05 / (luminance + 0.05)
    on_black = (luminance + 0.05) / 0.05
    return on_white > on_black


# The callback replicates LinearColorMapper's own step arithmetic to pick the label ink,
# so these ride along with the palettes rather than being guessed from the value.
SEQUENTIAL_INK = [_needs_light_ink(step) for step in SEQUENTIAL]
DIVERGING_INK = [_needs_light_ink(step) for step in DIVERGING]

# The column names are the vocabulary of the pipeline, not of the person reading the page.
DIM_LABELS = {
    "ews_model": "EWS",
    "mask_id": "Masking",
    REF_COL: "Reference",
    LEVEL_COL: "Pooling",
}

METRIC_LABELS = {
    "mae": "MAE",
    "rmse": "RMSE",
    "bias": "Bias (signed)",
}

# The slice the page opens on: the reference that carries every target, and the pooling
# that weights each masked cell once - the plainest reading of "how wrong was it".
OPENING_PINS = {REF_COL: "unimputed", LEVEL_COL: "row"}

# Everything the source carries per cell, floats via numpy so a null survives as NaN.
_FLOAT_COLS = ["coverage", "bias", "mae", "rmse", *SPREAD_COLS]
_COUNT_COLS = ["n_patients", "n_patients_covered", "n_masked", "n_reference", "n_covered"]

_LABEL_CSS = ("font-size:11px;letter-spacing:.08em;text-transform:uppercase;"
              f"color:{INK_MUTED};margin:14px 0 0 0;")
# The callback fills the three braces. The reference is named twice on purpose: the
# parameter panel and the score panels do not use the same one, and that asymmetry is the
# single most confusing thing about this page if it is not said out loud.
_STATUS_HTML = (
    f"<div style='{_LABEL_CSS}font-family:system-ui,-apple-system,sans-serif'>"
    "reconstruction error &nbsp;&middot;&nbsp; {metric} &nbsp;&middot;&nbsp; "
    "parameters vs {param_ref} &nbsp;&middot;&nbsp; scores vs {ref}</div>"
)
# The ranking line. `{basis}` names what the arms were ranked on, because "best" is
# meaningless without it - the answer moves with the metric and the pins.
_BEST_HTML = (
    f"<div style='{_LABEL_CSS}font-family:system-ui,-apple-system,sans-serif;"
    "margin:6px 0 0 0;text-transform:none;letter-spacing:0'>"
    "best {n} by {basis} &nbsp;&nbsp; {arms}</div>"
)
_NOTE_CSS = "color:#52514e;font-size:12px;line-height:1.7;margin-top:12px;"
_CODE_CSS = "background:#f0f0f0;padding:1px 4px;border-radius:3px;font-family:monospace;"

_UPDATE_JS = """
const D = full.data;
const N = D[TARGET].length;
const metric = metric_select.value;
const label = METRIC_LABELS[METRICS.indexOf(metric)];
const diverging = DIVERGING_METRICS.includes(metric);
const reference = pins[REF_PIN].value;

// --- filter -------------------------------------------------------------------
// Every pin is an equality: unlike the clinical report nothing here is split into
// series, so one page state is one grid. The `reference` pin is the exception - it is
// applied per panel below rather than here, because the parameter panel has only ever
// one reference to show (see PARAM_REF).
const keep = [];
for (let i = 0; i < N; i++) {
    let ok = true;
    for (let d = 0; d < PINS.length; d++) {
        if (d === REF_PIN) { continue; }
        if (D[PINS[d]][i] !== pins[d].value) { ok = false; break; }
    }
    if (ok) { keep.push(i); }
}

// --- axes ---------------------------------------------------------------------
// The arms keep the order python decided and drop what this slice does not contain. The
// columns do not: a panel always draws all of its targets, so one the slice happens not
// to carry shows up as a hatched column rather than silently narrowing the grid.
const arm_present = new Set();
const index = new Map();
for (const i of keep) {
    arm_present.add(D[ARM][i]);
    index.set(D[REF][i] + "\u0000" + D[ARM][i] + "\u0000" + D[TARGET][i], i);
}
const arms = ARM_ORDER.filter((a) => arm_present.has(a));
const factors = arms.slice().reverse();  // a categorical y axis builds upwards

// --- rank ---------------------------------------------------------------------
// Which arms this slice favours. Named in a line rather than marked in the grid: the y
// axis is ordered by `arm_order` and fixed, deliberately, so that a row stays where it
// was as you move the pins - and a highlight that jumps between rows inside a fixed
// order is harder to read than a sentence naming them.
//
// Ranked on the *score* target, not on the parameters: the number the ruleset emits is
// the claim a paper makes, and a mean over the parameter panel would average sub-scores
// that a strategy can trade against each other. Only the first score target is used -
// today there is only one, and should a second ever be added it would be on its own
// scale, where averaging the two MAEs would let the coarser one decide alone. A run that
// scored no total at all falls back to the parameter panel, where the 0-3 scale is shared.
//
// `Math.abs` is what makes this work for `bias` too: signed, best is nearest zero, and
// an arm that under-scores by 2 is no better than one that over-scores by 2.
//
// The baseline arm is not in the running. It repairs nothing - it is the reading of what
// the mask alone did to the score, which is the quantity every other arm is trying to
// beat - so ranking it against them would answer a different question, and it can win one
// it was never entered in: doing nothing books no error on the cells it declined to
// answer. It stays drawn, on the top row, because that is what the others are read against.
const rank_score = PANEL_TARGETS.length > 1;
const rank_targets = rank_score ? [PANEL_TARGETS[1][0]] : PANEL_TARGETS[0];
const rank_ref = rank_score ? reference : PARAM_REF;

const ranked = [];
for (const arm of arms) {
    if (arm === BASELINE) { continue; }
    let sum = 0, n = 0;
    for (const target of rank_targets) {
        const i = index.get(rank_ref + "\u0000" + arm + "\u0000" + target);
        if (i !== undefined && isFinite(D[metric][i])) { sum += Math.abs(D[metric][i]); n++; }
    }
    // an arm with nothing measured on the ranked target cannot be best at it - it is
    // unranked rather than last, and stays unmarked
    if (n > 0) { ranked.push([sum / n, arm]); }
}
ranked.sort((a, b) => a[0] - b[0]);
const top = ranked.slice(0, TOP_N);

function fmt(value, decimals, signed) {
    if (!isFinite(value)) { return ""; }
    const text = value.toFixed(decimals);
    return signed && value > 0 ? "+" + text : text;
}

// Replicates LinearColorMapper's own bucketing, so the label ink matches the step the
// cell is actually painted with rather than an estimate of it.
function step_of(value, low, high, palette_length) {
    const t = (value - low) / (high - low);
    return Math.max(0, Math.min(palette_length - 1, Math.floor(t * palette_length)));
}

// --- one panel ----------------------------------------------------------------
// `field` is the metric the panel paints - the heatmaps paint the selected metric, the
// coverage grid always paints coverage - and `fixed_domain` is what keeps the coverage
// ramp anchored at 0..1 whatever is selected. Everything else about them is identical.
function fill(targets, ref, field, cell_source, blank_source, mapper, fixed_domain) {
    const cells = {
        x: [], y: [], value: [], text: [], text_color: [], target: [], arm: [],
        coverage: [], counts: [], patients: [], spread: [],
    };
    const blanks = {x: [], y: []};

    const at = (arm, target) => index.get(ref + "\u0000" + arm + "\u0000" + target);

    let extreme = 0;
    for (const target of targets) {
        for (const arm of arms) {
            const i = at(arm, target);
            if (i !== undefined && isFinite(D[field][i])) {
                extreme = Math.max(extreme, Math.abs(D[field][i]));
            }
        }
    }
    // A degenerate domain (one cell, every cell zero, or a panel this slice does not
    // carry at all) would put every step at the same colour and divide by zero below.
    const scaled = fixed_domain === null;
    const domain = scaled ? (extreme > 0 ? extreme : 1) : fixed_domain;
    const low = diverging && scaled ? -domain : 0;
    const high = domain;
    const palette = diverging && scaled ? DIV_PALETTE : SEQ_PALETTE;
    const ink = diverging && scaled ? DIV_INK : SEQ_INK;
    // Three decimals on every panel. The scales differ by an order of magnitude, so a
    // per-panel precision would print the same arm to three digits in one column and two
    // in the next, and the eye reads that difference as a difference in the numbers.
    const decimals = 3;

    for (const target of targets) {
        for (const arm of arms) {
            const i = at(arm, target);
            const value = i === undefined ? NaN : D[field][i];
            if (!isFinite(value)) {
                // no row at all, or every masked cell uncovered - either way nothing
                // was measured, and a zero-looking cell would say the opposite
                blanks.x.push(target);
                blanks.y.push(arm);
                continue;
            }
            cells.x.push(target);
            cells.y.push(arm);
            cells.value.push(value);
            cells.text.push(fmt(value, decimals, field === "bias"));
            cells.text_color.push(
                ink[step_of(value, low, high, palette.length)] ? INK_ON_DARK : INK
            );
            cells.target.push(target);
            cells.arm.push(arm);
            cells.coverage.push(D["coverage"][i]);
            cells.counts.push(
                D["n_covered"][i].toLocaleString() + " of " +
                D["n_reference"][i].toLocaleString() + " measurable" +
                (D["n_masked"][i] !== D["n_reference"][i]
                    ? " (" + D["n_masked"][i].toLocaleString() + " masked)" : "")
            );
            cells.patients.push(
                D["n_patients_covered"][i].toLocaleString() + " of " +
                D["n_patients"][i].toLocaleString()
            );
            // Both levels quantile, but not the same population: `row` takes the tail of
            // the masked cells, `trajectory` the tail of the per-patient metrics. The
            // tooltip has to say which, or a p99 of 6 is unreadable. Null only when no
            // cell was covered - there was nothing to quantile, same as the mean.
            cells.spread.push(
                isFinite(D["mae_p50"][i])
                    ? "over " + (D[LEVEL][i] === "trajectory" ? "patients" : "cells") +
                      " - MAE p50 " + D["mae_p50"][i].toFixed(3) +
                      " / p90 " + D["mae_p90"][i].toFixed(3) +
                      " / p99 " + D["mae_p99"][i].toFixed(3) +
                      "   bias p10 " + D["bias_p10"][i].toFixed(3) +
                      " / p90 " + D["bias_p90"][i].toFixed(3)
                    // two different nulls: nothing was measured, or the run predates the
                    // percentiles and `load_tech_metrics` backfilled them. Saying "no
                    // covered cell" about a cell with 900k of them would be a lie.
                    : (D["n_covered"][i] > 0
                        ? "not recorded - re-run Stage B-tech for this run"
                        : "no covered cell to quantile")
            );
        }
    }

    mapper.palette = palette;
    mapper.low = low;
    mapper.high = high;
    cell_source.data = cells;
    blank_source.data = blanks;
}

// --- draw ---------------------------------------------------------------------
// Panel 0 holds every masked parameter and is pinned to PARAM_REF whatever the reference
// dropdown says; each later panel holds one score target, on its own scale, against the
// reference that was picked. Nothing is hidden - a panel with nothing to show draws its
// columns hatched, which is the same statement without a layout that moves under you.
for (let p = 0; p < PANEL_TARGETS.length; p++) {
    const ref = p === 0 ? PARAM_REF : reference;
    fill(PANEL_TARGETS[p], ref, metric, panel_cells[p], panel_blanks[p],
         panel_mappers[p], null);
    panel_figs[p].x_range.factors = PANEL_TARGETS[p];
    panel_figs[p].y_range.factors = factors;
    panel_bars[p].title = label;
}

// Which metric, and which reference each half of the grid used - on one line above them,
// because a score panel is one column wide and a title of its own would not fit.
status.text = STATUS_HTML
    .replace("{metric}", label)
    .replace("{param_ref}", PARAM_REF)
    .replace("{ref}", reference);

// Under the pins rather than in the grid, and it names the basis: "best" is a different
// answer for every metric and every pin, and a bare list of arms would not say so.
best.text = top.length === 0 ? "" : BEST_HTML
    .replace("{n}", String(top.length))
    .replace("{basis}", label + " on " + rank_targets.join(" + "))
    .replace("{arms}", top.map(
        (r, k) => "<b>" + (k + 1) + "</b>&nbsp; " + r[1] +
                  " <span style='color:" + INK_MUTED + "'>" + r[0].toFixed(3) + "</span>"
    ).join(" &nbsp;&nbsp;&middot;&nbsp;&nbsp; "));

// The coverage grid keeps its own 0..1 domain, so a pale cell means the same thing on
// every page whatever the selected metric is.
fill(PANEL_TARGETS[0], PARAM_REF, "coverage", cov_cells, cov_blanks, cov_mapper, 1);
cov_fig.x_range.factors = PANEL_TARGETS[0];
cov_fig.y_range.factors = factors;
"""


def _source_data(metrics: pl.DataFrame) -> dict:
    """The metrics frame as plain arrays, floats via numpy so nulls survive as NaN."""
    columns = [*PIN_COLS, *ARM_COLS, ARM_COL, TARGET_COL, *_COUNT_COLS, *_FLOAT_COLS]
    return {
        col: metrics[col].to_numpy() if col in _FLOAT_COLS else metrics[col].to_list()
        for col in columns
    }


def _header(context: dict) -> Div:
    """Which run, which cohort, how many ablations - so a saved page stays self-explaining."""
    manifest = context.get("manifest") or {}
    dataset = (context.get("config") or {}).get("dataset") or {}
    ablations = manifest.get("ablations") or []
    cohort = (manifest.get("cohort") or {}).get("hash", "?")

    return Div(text=(
        "<div style='font-family:system-ui,-apple-system,sans-serif;color:#1c1c1c'>"
        f"<div style='font-size:20px;font-weight:600'>{context.get('run', 'ews_eval run')}</div>"
        f"<div style='color:#52514e;font-size:13px;margin-top:3px'>"
        "reconstruction error of the masked runs against their unmasked reference "
        "&nbsp;|&nbsp; "
        f"dataset: {dataset.get('name', '?')} {dataset.get('year', '')} &nbsp;|&nbsp; "
        f"{len(ablations)} ablations &nbsp;|&nbsp; cohort {cohort}</div></div>"
    ), sizing_mode="stretch_width")


def _group_label(text: str) -> Div:
    return Div(text=f"<div style='{_LABEL_CSS}'>{text}</div>", sizing_mode="stretch_width")


def _footnotes() -> Div:
    """What the grid answers, then the things about it that would otherwise be read as a bug."""
    code = f"<code style='{_CODE_CSS}'>%s</code>"
    mae, rmse, bias = (METRIC_LABELS[m] for m in ("mae", "rmse", "bias"))
    questions = questions_table(
        "What this page answers", ("Question", "Metric", "Reference", "Pooling"), [
            ("Which repair strategy reconstructs the masked values best?",
             mae, code % "unimputed", code % "row"),
            ("Does a strategy systematically over- or under-score?",
             bias, code % "unimputed", code % "row"),
            ("Does it make rare large errors?",
             f"{rmse} vs {mae}, tooltip p99", code % "unimputed", code % "row"),
            ("Is the error carried by a few long trajectories?",
             mae, code % "unimputed", f"{code % 'trajectory'} vs {code % 'row'}"),
            ("How much error does the mask cause with the strategy held fixed?",
             mae, code % "matched", code % "row"),
        ])
    details = [
        f"A row is an <b>arm</b> ({code % 'imputation / gap strategy'}). {code % BASELINE_ARM} "
        "repairs nothing: it shows what the mask alone did, and is drawn but never ranked.",
        f"{code % 'Reference'}: {code % 'unimputed'} = the untouched cohort; {code % 'matched'} = "
        "the same cohort through the same strategy, so only the mask differs. The parameter "
        f"panel always uses {code % 'unimputed'}.",
        f"{code % 'Pooling'}: {code % 'row'} weights every masked cell once; "
        f"{code % 'trajectory'} averages per-patient metrics, so a long trajectory cannot "
        "outvote many short ones. The tooltip percentiles follow the pooling.",
        "Each panel has its own colour scale (a sub-score is 0-3, the total 0-20) - compare "
        "within a panel, never across.",
        f"{code % 'Bias'} is signed: red over-scores, blue under-scores. Near-zero bias with a "
        "large MAE is wrong in both directions, not right.",
        f"{code % 'Coverage'} = {code % 'n_covered / n_reference'}. An arm that answers few cells "
        "can win on the ones it answered - read the best-arms line together with coverage.",
        f"The best-arms line ranks the {RANK_TOP_N} best arms on the score target by the selected "
        f"metric ({code % '|bias|'} for bias), for the current pins only.",
        "A <b>hatched</b> cell was never measured - undefined, not zero error.",
        f"earlywarn's {code % 'total_normalized'} is not shown: the mask moves its denominator "
        "too, so its error is not a reconstruction error.",
    ]
    style = f"{_NOTE_CSS}font-family:system-ui,-apple-system,sans-serif"
    return Div(text=notes_html(style, [questions], details), sizing_mode="stretch_width")


def _heatmap(title: str, arms: list[str], targets: list[str], width: int | None,
             show_y_axis: bool = True) -> tuple:
    """One grid: rect fills carrying the value, hatched rects where nothing was measured.

    The title is seeded non-empty even though the callback rewrites it - a bokeh figure
    built with an empty title lays out with no room for one, and the text the callback
    writes there would have nowhere to appear.
    """
    cells = ColumnDataSource({k: [] for k in (
        "x", "y", "value", "text", "text_color", "target", "arm",
        "coverage", "counts", "patients", "spread")})
    blanks = ColumnDataSource({"x": [], "y": []})
    mapper = LinearColorMapper(palette=SEQUENTIAL, low=0, high=1)

    fig = figure(
        title=title,
        x_range=FactorRange(*targets), y_range=FactorRange(*reversed(arms)),
        x_axis_location="above", toolbar_location=None, tools="",
        height=_CHROME_HEIGHT + _ROW_HEIGHT * max(len(arms), 1),
        width=width, sizing_mode="fixed" if width else "stretch_width",
        background_fill_color=SURFACE, border_fill_color=SURFACE,
        outline_line_color=None,
    )
    fig.grid.visible = False
    fig.axis.axis_line_color = None
    fig.axis.major_tick_line_color = None
    fig.axis.major_label_text_color = INK_MUTED
    fig.axis.major_label_text_font_size = "11px"
    fig.title.text_color = INK
    fig.title.text_font_size = "13px"
    fig.yaxis.visible = show_y_axis

    # 2px of surface between fills, which is what keeps a run of similar steps legible
    # as separate cells rather than as one band.
    fig.rect(x="x", y="y", width=1, height=1, source=blanks,
             fill_color=BLANK_FILL, line_color=SURFACE, line_width=2,
             hatch_pattern="/", hatch_color=BLANK_HATCH, hatch_alpha=0.9, hatch_scale=9)
    glyph = fig.rect(x="x", y="y", width=1, height=1, source=cells,
                     fill_color={"field": "value", "transform": mapper},
                     line_color=SURFACE, line_width=2)
    fig.text(x="x", y="y", text="text", source=cells,
             text_color="text_color", text_font_size="11px",
             text_align="center", text_baseline="middle")

    fig.add_tools(HoverTool(renderers=[glyph], tooltips=[
        ("target", "@target"),
        ("arm", "@arm"),
        ("value", "@value{0.000}"),
        ("coverage", "@coverage{0.000}"),
        ("cells", "@counts"),
        ("patients", "@patients"),
        ("spread", "@spread"),
    ]))

    bar = ColorBar(color_mapper=mapper, width=10, padding=8, title_text_font_size="11px",
                   major_label_text_color=INK_MUTED, background_fill_color=SURFACE)
    fig.add_layout(bar, "right")

    return fig, cells, blanks, mapper, bar


def build_tech_report(metrics: pl.DataFrame, values: dict[str, list[str]],
                      context: dict, title: str) -> str:
    """Render the whole page and return it as HTML.

    Args:
        metrics: the normalized frame from `tech.load_tech_metrics`.
        values: `tech.dimension_values(metrics)` - the pin dropdown contents.
        context: the run context from `tech.load_tech_run`, used for the header.
        title: the browser title.
    """
    arms = arm_order(metrics)
    params, scores = target_order(metrics)

    # Parameters are only ever measured against `unimputed` - a gap strategy fills the
    # sub-score on both sides of the `matched` comparison, which books a free zero error -
    # so the Reference pin does not apply to the parameter panel and it is fixed here
    # instead. The fallback exists for a run that somehow carries no `unimputed` at all;
    # the panel titles name whichever reference each panel actually used.
    param_reference = (PARAM_REFERENCE if PARAM_REFERENCE in values[REF_COL]
                       else values[REF_COL][0])

    # One panel per unit: every parameter shares the sub-score scale, each score target
    # gets its own. See the module docstring for why they cannot share a ramp.
    panel_targets = [params or ["-"]] + [[score] for score in scores]
    panel_titles = ["masked parameters"] + ["\u00a0"] * len(scores)
    panel_widths = [None] + [SCORE_PANEL_WIDTH] * len(scores)

    # A score panel is one column wide, so its title is a blank line rather than text -
    # the x axis already names the target and the status line carries the rest. It has to
    # be non-empty all the same: a bokeh figure built with an empty title lays out with no
    # room for one, and the panels would then start at different heights.
    panels = [
        _heatmap(panel_title, arms, targets, width, show_y_axis=(i == 0))
        for i, (panel_title, targets, width)
        in enumerate(zip(panel_titles, panel_targets, panel_widths))
    ]
    panel_figs, panel_cells, panel_blanks, panel_mappers, panel_bars = map(list, zip(*panels))

    cov_fig, cov_cells, cov_blanks, cov_mapper, cov_bar = _heatmap(
        "coverage  -  the fraction of measurable masked cells the arm answered for",
        arms, params or ["-"], width=None)
    cov_bar.title = "coverage"

    # The score panels share the parameter panel's arms, and the coverage grid its
    # columns, so the whole page reads as one grid rather than as separate charts. The
    # spacer is what keeps the coverage columns under the parameter columns despite the
    # score panels sitting to the right of only one of them.
    for fig in panel_figs[1:]:
        fig.y_range = panel_figs[0].y_range
    cov_fig.x_range = panel_figs[0].x_range
    cov_fig.y_range = panel_figs[0].y_range
    cov_row = row(cov_fig, Spacer(width=SCORE_PANEL_WIDTH * len(scores)),
                  sizing_mode="stretch_width")

    pins = [
        Select(title=DIM_LABELS[dim], options=values[dim],
               value=(OPENING_PINS[dim] if OPENING_PINS.get(dim) in values[dim]
                      else values[dim][0]),
               width=165)
        for dim in PIN_COLS
    ]
    metric_select = Select(
        title="Metric",
        options=[(m, METRIC_LABELS.get(m, m)) for m in TECH_METRIC_CHOICES],
        value=TECH_METRIC_CHOICES[0], width=185,
    )
    status = Div(text="", sizing_mode="stretch_width")
    best = Div(text="", sizing_mode="stretch_width")

    callback = CustomJS(
        args=dict(
            full=ColumnDataSource(_source_data(metrics)),
            pins=pins, metric_select=metric_select,
            panel_figs=panel_figs, panel_cells=panel_cells, panel_blanks=panel_blanks,
            panel_mappers=panel_mappers, panel_bars=panel_bars,
            cov_fig=cov_fig, cov_cells=cov_cells, cov_blanks=cov_blanks,
            cov_mapper=cov_mapper,
            PINS=list(PIN_COLS), ARM=ARM_COL, TARGET=TARGET_COL, REF=REF_COL, LEVEL=LEVEL_COL,
            REF_PIN=PIN_COLS.index(REF_COL), PARAM_REF=param_reference,
            ARM_ORDER=arms, PANEL_TARGETS=panel_targets, status=status,
            best=best, STATUS_HTML=_STATUS_HTML, BEST_HTML=_BEST_HTML, TOP_N=RANK_TOP_N,
            BASELINE=BASELINE_ARM,
            METRICS=list(TECH_METRIC_CHOICES),
            METRIC_LABELS=[METRIC_LABELS.get(m, m) for m in TECH_METRIC_CHOICES],
            DIVERGING_METRICS=list(DIVERGING_METRICS),
            SEQ_PALETTE=SEQUENTIAL, DIV_PALETTE=DIVERGING,
            SEQ_INK=SEQUENTIAL_INK, DIV_INK=DIVERGING_INK,
            INK=INK, INK_ON_DARK=INK_ON_DARK, INK_MUTED=INK_MUTED,
        ),
        code=_UPDATE_JS,
    )
    for widget in (*pins, metric_select):
        widget.js_on_change("value", callback)

    layout = column(
        _header(context),
        _group_label("pin"),
        row(*pins, metric_select),
        status,
        best,
        row(*panel_figs, sizing_mode="stretch_width"),
        cov_row,
        _footnotes(),
        sizing_mode="stretch_width",
    )

    # The page starts with empty sources: the same callback draws the first frame.
    doc = Document(title=title)
    doc.add_root(layout)
    doc.js_on_event(DocumentReady, callback)
    return file_html(doc, INLINE, title)
