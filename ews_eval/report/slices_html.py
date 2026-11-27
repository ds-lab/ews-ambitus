"""Stage C presentation layer for a slice run: three forest panels, self-contained.

Built the same way as html.py - BokehJS inlined, every interaction a CustomJS
callback over one ColumnDataSource - and bound by the same two BokehJS constraints: a
python dict reaches JS as a `Map`, so lookup tables go in as lists, and `Div` content
renders into a shadow root, so it is styled inline.

One combined, tall axis mixing every slice variable read badly - too much to scan, and a
missingness level sitting next to an age band invites comparing numbers that share
nothing but an axis. So the page is three independent panels instead - Demographics (age
and sex), Trajectory length, Missingness - each its own y-range, sized to its own row
count. The whole population (`slice_var == "all"`) is repeated at the top of every panel
for orientation; a group is compared with its variable's reference group (its first
level), not with "all", which contains the group itself.

It opens on the comparison the slices are read for first: forward fill + max against the
triage baseline, in every group, with the unrepaired arm alongside. With "Series by (none)"
the imputation and gap pins pick the one arm shown - set both to none for the case-mix
question, whether a slice correlates with the raw score at all. Switching "Series by" to
imputation or gap strategy is what turns a panel into the repair comparison.

The rows within a panel are slice levels; the series are the values of one repair
dimension (imputation or gap strategy) with the other pinned, or the one pinned arm when
neither is split. Every series' dot sits exactly on its level's row - no
vertical dodge - so which bin a point belongs to is never in question; series are read
apart by colour and by their x position alone. Each series is its own pre-built renderer,
reused across all three panels so the same series is the same colour everywhere.

Comparing imputation or gap strategies also injects one extra reference point: "none" in
whichever normalization the Normalization pin is *not* currently showing - the cheapest
possible answer to missingness, normalizing and nothing else, sitting next to the
unrepaired "none" baseline so an actual repair strategy is judged against both "do
nothing" and "just normalize". Reading it as the pin's complement rather than a fixed
"norm" means it can never duplicate the "none" `rows` already contributes, whichever way
the pin is set, and both baselines stay in view together.

The contrasts (see slices.py) are recomputed in the callback from the level rows,
so the page carries one frame rather than four.
"""
import polars as pl
from bokeh.document import Document
from bokeh.embed import file_html
from bokeh.events import DocumentReady
from bokeh.layouts import column, row
from bokeh.models import (
    CheckboxGroup,
    ColumnDataSource,
    CustomJS,
    Div,
    FactorRange,
    HoverTool,
    Select,
    Span,
)
from bokeh.palettes import Colorblind8
from bokeh.plotting import figure
from bokeh.resources import INLINE

from ews_eval.evaluation.slicing import ALL, AGE_VAR, LENGTH_VAR, SEX_VAR
from ews_eval.evaluation.triage import TRIAGE_AGG
from ews_eval.evaluation.windowing import EXPANDING_LABEL
from ews_eval.report.notes import notes_html, questions_table
from ews_eval.report.runs import DIM_LABELS, METRIC_LABELS, NA, no_skill_levels
from ews_eval.report.slices import (
    ARM_COLS,
    BASE_FACETS,
    FACETS,
    SLICE_METRIC_CHOICES,
    with_level_labels,
)

# What each view answers, in the words of the question rather than of the subtraction.
VIEWS = [
    ("levels", "How well does the score work in each group?"),
    ("vs_reference", "Does a group differ from the reference group? (95% CI)"),
    ("vs_unrepaired", "How much does the repair add in each group?"),
    ("interaction", "Does the repair add more in this group than overall?"),
]
# Z for a two-sided 95% interval - the vs_reference view combines two levels' intervals
Z_95 = 1.959964

# "Series by (none)": no repair dimension is split, both pins pick the one arm shown - the
# same sentinel html.py's dash dropdown uses for "not split into series".
NO_SERIES = "(none)"

# One panel per slice family, in reading order; `key` is what the JS callback tests
# `slice_var` against (the demographics pair, LENGTH_VAR exactly, or "the rest" for
# missingness). Age and sex share a panel: both are case mix the data quality panel would
# otherwise be read as, and neither has enough levels to fill a panel of its own.
DEMOGRAPHIC_VARS = (AGE_VAR, SEX_VAR)
PANELS = [("age", "Demographics"), ("length", "Trajectory length"), ("missing", "Missingness")]

# The page opens on forward fill + max next to the triage baseline; a run without one of
# these opens on "none" (see _values).
OPENING_PINS = {
    "ews_model": "NEWS",
    "mask_id": "none",
    "imputation_strategy": "forward",
    "gap_strategy": NA,
    "score_kind": "raw",
    "aggregation": "max",
    "window": EXPANDING_LABEL,
}

_LABEL_CSS = ("font-size:11px;letter-spacing:.08em;text-transform:uppercase;"
              "color:#888;margin:14px 0 0 0;")
_NOTE_CSS = "color:#666;font-size:12px;line-height:1.7;margin-top:12px;"
_CODE_CSS = "background:#f0f0f0;padding:1px 4px;border-radius:3px;font-family:monospace;"

_ROW_PX = 22
_PANEL_MIN_PX = 200

_UPDATE_JS = """
const D = full.data;
const N = D["ews_model"].length;
const SEP = "\\u0000";

const metric = metric_select.value;
const view = view_select.value;
const series_dim = series_select.value;
const no_series = series_dim === NO_SERIES;
const other_dim = series_dim === "imputation_strategy" ? "gap_strategy" : "imputation_strategy";

// The dimension split into series is not pinned; with no split, both repair pins are.
for (let d = 0; d < DIMS.length; d++) {
    pins[d].disabled = DIMS[d] === series_dim;
}
const pin = (dim) => pins[DIMS.indexOf(dim)].value;

// With no split the series is the one pinned arm, named after its two pins; "none" stays
// the name of the unrepaired arm, so the baseline toggle hides it whichever way it arrives.
const pinnedArm = ARM.every((dim) => pin(dim) === NA)
    ? NA
    : pin("imputation_strategy") + ", gaps " + pin("gap_strategy");
const seriesOf = (row) => (no_series ? pinnedArm : String(D[series_dim][row]));

// --- the rows of the pinned score: every arm, every slice ---------------------------
const base = [];
for (let i = 0; i < N; i++) {
    let ok = true;
    for (const dim of BASE) { if (D[dim][i] !== pin(dim)) { ok = false; break; } }
    if (ok) { base.push(i); }
}
// (imputation, gap, slice_var, slice_level) -> row, for the contrasts' reference rows
const index = new Map();
for (const i of base) {
    index.set([D["imputation_strategy"][i], D["gap_strategy"][i],
               D["slice_var"][i], D["slice_level"][i]].join(SEP), i);
}
const at = (imp, gap, v, l) => {
    const i = index.get([imp, gap, v, l].join(SEP));
    return i === undefined ? NaN : D[metric][i];
};

// every row by its facets and slice, so any row - a reference series too - finds its own
// whole-population row
const rowKey = (i, v, l) => [...FACETS.map((dim) => D[dim][i]), v, l].join(SEP);
const byKey = new Map();
for (let i = 0; i < N; i++) { byKey.set(rowKey(i, D["slice_var"][i], D["slice_level"][i]), i); }
const ownWhole = (i) => {
    const j = byKey.get(rowKey(i, ALL, ALL));
    return j === undefined ? NaN : D[metric][j];
};

// The reference level of every (row's facets, slice variable): the one
// `slices.reference_levels` names, else its first level in reading order - the same rule
// as slices.level_differences.
const configuredReference = new Map(REFERENCE_VARS.map((variable, index) => [variable, REFERENCE_LEVELS[index]]));
const referenceKey = (row) => [...FACETS.map((dim) => D[dim][row]), D["slice_var"][row]].join(SEP);
const referenceRow = new Map();
for (let row = 0; row < N; row++) {
    const variable = D["slice_var"][row];
    if (variable === ALL) { continue; }
    const key = referenceKey(row);
    if (configuredReference.has(variable)) {
        if (D["slice_level"][row] === configuredReference.get(variable)) { referenceRow.set(key, row); }
        continue;
    }
    const current = referenceRow.get(key);
    if (current === undefined || D["level_order"][row] < D["level_order"][current]) {
        referenceRow.set(key, row);
    }
}
const ownReference = (row) => referenceRow.get(referenceKey(row));
const isReference = (row) => ownReference(row) === row;

// Two levels are different patients, so their standard errors add in quadrature.
const standardError = (row) => (D[metric + "_hi"][row] - D[metric + "_lo"][row]) / (2 * Z_95);

// The same subtractions as slices.slice_deltas and slices.level_differences.
function shown(i) {
    const v = D["slice_var"][i], l = D["slice_level"][i];
    const x = D[metric][i];
    if (view === "levels") { return x; }
    if (view === "vs_reference") {
        const reference = ownReference(i);
        return reference === undefined ? NaN : x - D[metric][reference];
    }
    const whole = ownWhole(i);
    const gain = x - at(NA, NA, v, l);
    if (view === "vs_unrepaired") { return gain; }
    return gain - (whole - at(NA, NA, ALL, ALL));
}

// the interval a row is drawn with: its own, the combined one of a difference, or none
function interval(row, value) {
    if (view === "levels") { return [D[metric + "_lo"][row], D[metric + "_hi"][row]]; }
    if (view !== "vs_reference") { return [NaN, NaN]; }
    const reference = ownReference(row);
    const halfWidth = Z_95 * Math.sqrt(standardError(row) ** 2 + standardError(reference) ** 2);
    return [value - halfWidth, value + halfWidth];
}

// the whole population has no reference group, and the interaction is zero on it by
// construction; a reference group is zero against itself
const keep_whole = view === "levels" || view === "vs_unrepaired";
const rows = base.filter((row) => (no_series
        ? ARM.every((dim) => D[dim][row] === pin(dim))
        : D[other_dim][row] === pin(other_dim))
    && (keep_whole || D["slice_var"][row] !== ALL));

// The unrepaired arm next to a pinned repair arm, as the baseline it is read against
const unrepairedRows = no_series && pinnedArm !== NA
    ? base.filter((row) => ARM.every((dim) => D[dim][row] === NA)
                           && (keep_whole || D["slice_var"][row] !== ALL))
    : [];

// The triage baseline: the first value of each vital up to T, scored once, for the pinned
// EWS and normalization. It has no aggregation, imputation or window of its own; its gap
// strategy follows the gap pin, so an arm is read next to the triage scored the same way.
const triageGap = series_dim === "gap_strategy" ? NA : pin("gap_strategy");
const triageLabel = "triage" + (triageGap === NA ? "" : " (" + triageGap + ")");
const triageRows = [];
for (let i = 0; i < N; i++) {
    if (D["aggregation"][i] !== TRIAGE || D["gap_strategy"][i] !== triageGap) { continue; }
    if (!keep_whole && D["slice_var"][i] === ALL) { continue; }
    if (["ews_model", "mask_id", "score_kind"].every((dim) => D[dim][i] === pin(dim))) {
        triageRows.push(i);
    }
}

// The extra reference point, only when comparing imputation or gap strategies: "none",
// but read in whichever normalization the pin is *not* showing, so it never duplicates
// the "none" `rows` already contributes and both baselines are visible together.
const otherKind = pin("score_kind") === "raw" ? "norm" : "raw";
const complementLabel = "none (" + otherKind + ")";
const complementBase = [];
if (!no_series) {
    for (let i = 0; i < N; i++) {
        let ok = D["imputation_strategy"][i] === NA && D["gap_strategy"][i] === NA
            && D["score_kind"][i] === otherKind && (keep_whole || D["slice_var"][i] !== ALL);
        for (const dim of BASE) {
            if (dim === "score_kind") { continue; }
            if (D[dim][i] !== pin(dim)) { ok = false; break; }
        }
        if (ok) { complementBase.push(i); }
    }
}

// The reference series drawn next to the arms: label -> their rows.
const extras = new Map();
if (!no_series && complementBase.length) { extras.set(complementLabel, complementBase); }
if (unrepairedRows.length) { extras.set(NA, unrepairedRows); }
if (triageRows.length) { extras.set(triageLabel, triageRows); }

// One series list for all three panels, so "forward" is the same colour in every one of
// them - a colour means the same thing everywhere.
const series = [...extras.keys()];
for (const row of rows) {
    const name = seriesOf(row);
    if (!series.includes(name)) { series.push(name); }
}
series.sort((a, b) => {
    const rank = (s) => (s === NA ? 0 : s === complementLabel ? 1 : s === triageLabel ? 2 : 3);
    const ra = rank(a), rb = rank(b);
    return ra !== rb ? ra - rb : a.localeCompare(b);
});
const n_series = series.length;

// The two baselines can be switched off when they cover the arms. A hidden series keeps its
// slot in `series`, so every other series keeps its colour.
const show_triage = baseline_toggle.active.includes(0);
const show_unrepaired = baseline_toggle.active.includes(1);
const is_hidden = (name) => (name === triageLabel && !show_triage)
    || ((name === NA || name === complementLabel) && !show_unrepaired);

// Which panel a slice variable belongs to; "all" (the whole population) belongs to every
// panel, repeated at the top as the reference the panel's levels are read against.
function inPanel(v, p) {
    if (v === ALL) { return true; }
    if (p === 0) { return DEMOGRAPHIC_VARS.includes(v); }
    if (p === 1) { return v === LENGTH_VAR; }
    return !DEMOGRAPHIC_VARS.includes(v) && v !== LENGTH_VAR;
}

function buildPanel(prows, pExtras, sources, ciSources, renderers, ciRenderers, yRange) {
    const rank = new Map();
    for (const i of [prows, ...pExtras.values()].flat()) {
        rank.set(D["slice_var"][i] + SEP + D["level_label"][i], D["row_rank"][i]);
    }
    // a categorical y axis runs bottom to top, so the highest rank goes first
    const factors = Array.from(rank.keys())
        .sort((a, b) => rank.get(b) - rank.get(a))
        .map((k) => k.split(SEP));
    yRange.factors = factors.length ? factors : [["-", "nothing matches"]];

    for (let j = 0; j < sources.length; j++) {
        const data = {y: [], x: [], lo: [], hi: [], series: [], slice: [],
                      n: [], n_pos: [], prevalence: []};
        const ci = {y: [], x0: [], x1: []};
        if (j < n_series) {
            const s = series[j];
            const extra = pExtras.has(s);
            for (const i of extra ? pExtras.get(s) : prows) {
                if (!extra && seriesOf(i) !== s) { continue; }
                if (view === "vs_reference" && isReference(i)) { continue; }
                const x = shown(i);
                if (!isFinite(x)) { continue; }  // gated by min_positives, or no reference
                const y = [D["slice_var"][i], D["level_label"][i]];
                const [lo, hi] = interval(i, x);
                data.y.push(y);
                data.x.push(x);
                data.lo.push(lo);
                data.hi.push(hi);
                data.series.push(s);
                data.slice.push(D["slice_var"][i] + "  /  " + D["level_label"][i]
                    + (view === "vs_reference" ? "  vs  " + D["level_label"][ownReference(i)] : ""));
                data.n.push(D["n"][i]);
                data.n_pos.push(D["n_pos"][i]);
                data.prevalence.push(D["prevalence"][i]);
                if (isFinite(lo) && isFinite(hi)) { ci.y.push(y); ci.x0.push(lo); ci.x1.push(hi); }
            }
        }
        const visible = j < n_series && !is_hidden(series[j]);
        renderers[j].visible = visible;
        ciRenderers[j].visible = visible;
        sources[j].data = data;
        ciSources[j].data = ci;
    }
}

const m_i = METRICS.indexOf(metric);
const v_i = VIEW_KEYS.indexOf(view);
const seriesNote = (no_series ? "arm " + pinnedArm
    : "series by " + series_dim + " (" + other_dim + " = " + pin(other_dim) + ")")
    + [...extras.keys()].filter((name) => !is_hidden(name)).map((name) => " + " + name).join("");

function updateChrome(refSpan, xAxis, titleEl, label) {
    const level = view === "levels" ? NOSKILL[m_i] : 0;
    refSpan.visible = level !== null;
    if (level !== null) { refSpan.location = level; }
    xAxis.axis_label = view === "levels" ? METRIC_LABELS[m_i] : "difference in " + METRIC_LABELS[m_i];
    titleEl.text = label + ":  " + VIEW_LABELS[v_i] + "  -  " + METRIC_LABELS[m_i]
        + "  [" + seriesNote + "]"
        + (view === "vs_reference" ? "  - the empty row is the reference group" : "");
}

for (let p = 0; p < 3; p++) {
    buildPanel(
        rows.filter((i) => inPanel(D["slice_var"][i], p)),
        new Map([...extras].map(([s, ix]) => [s, ix.filter((i) => inPanel(D["slice_var"][i], p))])),
        PANEL_SOURCES[p], PANEL_CI_SOURCES[p],
        PANEL_RENDERERS[p], PANEL_CI_RENDERERS[p], PANEL_YRANGE[p],
    );
    updateChrome(PANEL_REFERENCE[p], PANEL_XAXIS[p], PANEL_TITLE[p], PANEL_LABELS[p]);
}

// --- legend, shared: the series mean the same thing in every panel --------------------
const swatches = series
    .map((name, slot) => [name, slot])
    .filter(([name]) => !is_hidden(name))
    .map(([name, slot]) =>
        '<span style="display:inline-block;margin:0 18px 4px 0;white-space:nowrap">' +
        '<span style="display:inline-block;width:10px;height:10px;border-radius:50%;' +
        'vertical-align:middle;margin-right:6px;background:' + PALETTE[slot % PALETTE.length] +
        '"></span>' + name + "</span>");
legend.text = swatches.length
    ? '<div style="font-size:13px;margin:8px 0 2px 0">' + swatches.join("") + "</div>"
    : '<div style="font-size:13px;color:#999;margin:8px 0 2px 0">' +
      "nothing matches the current selection</div>";
"""


def _source_data(metrics: pl.DataFrame) -> dict:
    """The labelled metrics as plain arrays; floats through numpy so a null is a NaN."""
    frame = with_level_labels(metrics)
    for m in SLICE_METRIC_CHOICES:
        for bound in ("lo", "hi"):
            if f"{m}_{bound}" not in frame.columns:
                frame = frame.with_columns(pl.lit(None, dtype=pl.Float64).alias(f"{m}_{bound}"))
    floats = ["prevalence", *SLICE_METRIC_CHOICES,
              *(f"{m}_{b}" for m in SLICE_METRIC_CHOICES for b in ("lo", "hi"))]
    data = {col: frame[col].cast(pl.Float64).to_numpy() for col in floats}
    for col in (*FACETS, "slice_var", "slice_level", "level_label"):
        data[col] = frame[col].cast(pl.String).to_list()
    for col in ("row_rank", "level_order", "n", "n_pos"):
        data[col] = frame[col].fill_null(0).to_list()
    return data


def _values(metrics: pl.DataFrame, dim: str) -> list[str]:
    values = sorted(metrics[dim].cast(pl.String).unique().drop_nulls().to_list())
    if dim == "aggregation":
        values = [v for v in values if v != TRIAGE_AGG]
    # the opening pin where the run has it, else "none" - a run without forward fill opens
    # on the unrepaired arm rather than on whichever strategy sorts first
    preferred = next((value for value in (OPENING_PINS.get(dim), NA) if value in values), None)
    return ([preferred] if preferred else []) + [v for v in values if v != preferred]


def _panel_key(var: str) -> str:
    """Which of `PANELS` a slice variable belongs to - "all" belongs to none on its own."""
    if var in DEMOGRAPHIC_VARS:
        return "age"
    if var == LENGTH_VAR:
        return "length"
    return "missing"


def _panel_row_counts(data: dict) -> dict[str, int]:
    """How many (level) rows each panel shows by default - the "all" row counts in all three."""
    pairs = set(zip(data["slice_var"], data["level_label"]))
    counts = {key: 0 for key, _ in PANELS}
    has_all = False
    for var, _level in pairs:
        if var == ALL:
            has_all = True
            continue
        counts[_panel_key(var)] += 1
    if has_all:
        for key in counts:
            counts[key] += 1
    return counts


def _panel_renderers(plot, n_renderers: int, palette: list[str]):
    """One (source, ci_source, renderer, ci_renderer) set per potential series.

    No dodge: every series' dot sits exactly on its level's row, so which bin a point
    belongs to is read off the axis label directly rather than off how far a point has
    drifted from it. Overlapping series at one level are told apart by colour and by
    where they fall on x, the same way any other forest plot overlays several arms.
    """
    sources, ci_sources, renderers, ci_renderers = [], [], [], []
    for j in range(n_renderers):
        source = ColumnDataSource({k: [] for k in ("y", "x", "lo", "hi", "series", "slice",
                                                   "n", "n_pos", "prevalence")})
        ci_source = ColumnDataSource({"y": [], "x0": [], "x1": []})
        color = palette[j % len(palette)]
        ci_renderers.append(plot.segment(
            x0="x0", x1="x1", y0="y", y1="y",
            line_color=color, line_width=2, line_alpha=0.6, source=ci_source,
        ))
        renderers.append(plot.scatter(
            x="x", y="y", size=8, fill_color=color, line_color="white",
            source=source,
        ))
        sources.append(source)
        ci_sources.append(ci_source)
    return sources, ci_sources, renderers, ci_renderers


def _make_panel(label: str, height: int, n_renderers: int, palette: list[str]):
    """One figure plus its renderer set and its own hover tool."""
    plot = figure(
        height=height, sizing_mode="stretch_width",
        y_range=FactorRange(factors=[(ALL, ALL)], group_padding=0.8, factor_padding=0.1),
        x_axis_label="AUPRC lift", tools="pan,box_zoom,wheel_zoom,reset,save", title=label,
    )
    plot.yaxis.major_label_text_font_size = "11px"
    plot.yaxis.group_text_font_size = "11px"
    # a stronger line between different slice variables sharing a panel (Missingness has
    # "all" plus one group per vital and per ruleset, Demographics "all" plus age and sex)
    plot.yaxis.separator_line_color = "#bbbbbb"
    plot.yaxis.separator_line_width = 1
    # no line through the row centre - it would cut across the dodged points - but a
    # faint alternating tint so a busy row of overlapping dots still reads as one row
    plot.ygrid.grid_line_color = None
    plot.ygrid.band_fill_color = "#000000"
    plot.ygrid.band_fill_alpha = 0.05
    reference = Span(location=1.0, dimension="height", line_color="#999",
                     line_dash="dashed", line_width=1)
    plot.add_layout(reference)

    sources, ci_sources, renderers, ci_renderers = _panel_renderers(plot, n_renderers, palette)
    plot.add_tools(HoverTool(renderers=renderers, tooltips=[
        ("series", "@series"),
        ("slice", "@slice"),
        ("value", "@x{0.000}"),
        ("95% CI", "@lo{0.000} - @hi{0.000}"),
        ("n / positives", "@n{0,0} / @n_pos{0,0}"),
        ("prevalence", "@prevalence{0.00%}"),
    ]))
    return plot, reference, sources, ci_sources, renderers, ci_renderers


def _header(context: dict) -> Div:
    """Which run, endpoint and population - so a saved page stays self-explaining."""
    manifest = context.get("manifest") or {}
    eval_cfg = (context.get("eval_config") or {}).get("evaluation") or {}
    dataset = (context.get("config") or {}).get("dataset") or {}
    population = manifest.get("population") or {}
    label_cfg = eval_cfg.get("label") or {}
    endpoint = ", ".join(f"{k}={v}" for k, v in label_cfg.items()) or "unknown endpoint"
    patients, positive = population.get("patients"), population.get("positive")
    share = f" ({positive / patients:.2%} positive)" if patients and positive is not None else ""

    return Div(text=(
        "<div style='font-family:system-ui,-apple-system,sans-serif;color:#1c1c1c'>"
        f"<div style='font-size:20px;font-weight:600'>{context.get('run', 'ews_eval slices')}</div>"
        f"<div style='color:#666;font-size:13px;margin-top:3px'>"
        f"endpoint: {endpoint} &nbsp;|&nbsp; "
        f"dataset: {dataset.get('name', '?')} {dataset.get('year', '')} &nbsp;|&nbsp; "
        f"T = {manifest.get('offset', '?')} min &nbsp;|&nbsp; "
        f"{patients if patients is not None else '?':,} labelled patients reaching T{share}"
        "</div></div>"
    ), sizing_mode="stretch_width")


def _group_label(text: str) -> Div:
    return Div(text=f"<div style='{_LABEL_CSS}'>{text}</div>", sizing_mode="stretch_width")


def _footnotes() -> Div:
    code = f"<code style='{_CODE_CSS}'>%s</code>"
    views = dict(VIEWS)
    auroc = METRIC_LABELS["auroc"]
    questions = questions_table(
        "What this page answers", ("Question", "View", "Series by", "Metric"), [
            ("Does the raw score work equally well in every group?",
             views["levels"], f"{code % NO_SERIES}, imputation and gaps {code % NA}", auroc),
            ("Does it work better or worse in one group than in the reference group?",
             views["vs_reference"], f"{code % NO_SERIES}, imputation and gaps {code % NA}", auroc),
            ("Does a repair strategy help within a group?",
             views["vs_unrepaired"], "a strategy", "any"),
            ("Does it help more in this group than overall?",
             views["interaction"], "a strategy", "any"),
            ("Does watching the trajectory beat a single triage assessment in this group?",
             views["levels"], f"{code % NO_SERIES}, the opening pins (forward + max)", "any"),
        ])
    details = [
        f"Read a level's prevalence first ({code % 'slice_summary.csv'}): "
        "missingness is informative, so a slice mixes case mix and data quality.",
        "Across levels prefer AUROC: AUPRC lift is capped at 1/prevalence, so a rare-outcome level "
        "can reach a higher lift by construction. Within one level every metric is fine.",
        "Slices are cut from the unmasked cohort: within a level all arms hold the same patients.",
        f"{code % 'all'} = every labelled patient whose trajectory reaches T; it heads each panel "
        "for orientation.",
        f"The reference group of each variable is the one {code % 'slices.reference_levels'} "
        "names, else its first level (female, the youngest age band, the lowest missingness "
        "tertile, the shortest trajectories). The comparison is against that group, not against "
        f"{code % 'all'}, which contains the group itself.",
        f"{code % 'missing:&lt;vital&gt;'}: share of grid slots in [t0, t0+T] without a value, in tertiles, "
        "labelled with the number of values the level spans; "
        f"{code % 'never'} = not a single value. {code % 'missing_per_occasion:&lt;EWS&gt;'}: share of "
        "the ruleset's vitals missing per occasion - a grid slot with at least one of them - averaged "
        f"over the occasions, in tertiles; {code % 'never'} = not a single occasion.",
        f"{code % 'trajectory_min'} is the length of the whole trajectory, including after T - "
        "descriptive only, not known at prediction time.",
        f"{code % 'sex'} is what the source recorded; {code % 'unknown'} = nothing recorded.",
        f"With a strategy series, {code % 'none (norm)'} is the normalized score without repair - "
        "a strategy should beat both baselines.",
        f"{code % 'triage'} = the first value of each vital up to T, scored once, with the pinned "
        "gap strategy. Below zero in the arm - unrepaired view means the time-aggregated score "
        "beats it. Compare under forward fill, otherwise triage wins by construction.",
        f"Levels below {code % 'min_positives'} have no point.",
        "Whiskers: in the first view each group's own bootstrap interval; in the reference view "
        "the 95% interval of the difference - two groups are different patients, so their "
        "standard errors add up (exploratory, no test). The two repair views are point "
        "estimates: two arms of one group are the same patients, so overlapping whiskers are no "
        "test of their difference.",
    ]
    style = f"{_NOTE_CSS}font-family:system-ui,-apple-system,sans-serif"
    return Div(text=notes_html(style, [questions], details), sizing_mode="stretch_width")


def build_slice_report(metrics: pl.DataFrame, context: dict, title: str) -> str:
    """Render the slice page and return it as HTML.

    Args:
        metrics: `slices.load_slice_metrics` - the strategy columns spelled "none".
        context: `slices.load_slice_run`, for the header.
        title: the browser title.
    """
    data = _source_data(metrics)
    full_source = ColumnDataSource(data)
    # slices.reference_levels, read by `load_slice_run`; a variable left out uses its first level
    reference_level_of = context.get("reference_levels") or {}

    arm_values = {dim: _values(metrics, dim) for dim in ARM_COLS}
    # +2: the reference series injected next to the strategies (see _UPDATE_JS) - "none" in
    # the other normalization, and the triage baseline - need a renderer slot each too.
    n_renderers = max(len(v) for v in arm_values.values()) + 2
    palette = list(Colorblind8)
    row_counts = _panel_row_counts(data)

    panels = [
        _make_panel(label, max(_PANEL_MIN_PX, _ROW_PX * row_counts[key] + 90), n_renderers, palette)
        for key, label in PANELS
    ]
    plots, references, sources, ci_sources, renderers, ci_renderers = zip(*panels)

    dims = ["ews_model", "mask_id", *ARM_COLS, "score_kind", "aggregation", "window"]
    pins = [
        Select(title=DIM_LABELS.get(dim, dim), options=_values(metrics, dim),
               value=_values(metrics, dim)[0], width=155)
        for dim in dims
    ]
    metric_select = Select(
        title="Metric", value=SLICE_METRIC_CHOICES[0], width=210,
        options=[(m, METRIC_LABELS.get(m, m)) for m in SLICE_METRIC_CHOICES],
    )
    view_select = Select(title="View", value=VIEWS[0][0], options=VIEWS, width=430)
    series_select = Select(
        title="Series by", value=NO_SERIES, width=195,
        options=[(NO_SERIES, "(none) - the pinned arm"),
                 *[(dim, DIM_LABELS.get(dim, dim)) for dim in ARM_COLS]],
    )
    legend = Div(text="", sizing_mode="stretch_width")
    # both baselines shown by default; untick one when it covers the arms
    baseline_toggle = CheckboxGroup(
        labels=["show the triage baseline", "show the unrepaired baseline (none)"],
        active=[0, 1],
        inline=True,
    )

    eval_cfg = (context.get("eval_config") or {}).get("evaluation")
    levels = no_skill_levels(eval_cfg)
    callback = CustomJS(
        args=dict(
            full=full_source, pins=pins,
            metric_select=metric_select, view_select=view_select, series_select=series_select,
            legend=legend,
            baseline_toggle=baseline_toggle,
            PANEL_SOURCES=list(sources), PANEL_CI_SOURCES=list(ci_sources),
            PANEL_RENDERERS=list(renderers), PANEL_CI_RENDERERS=list(ci_renderers),
            PANEL_YRANGE=[plot.y_range for plot in plots],
            PANEL_REFERENCE=list(references),
            PANEL_XAXIS=[plot.xaxis[0] for plot in plots],
            PANEL_TITLE=[plot.title for plot in plots],
            PANEL_LABELS=[label for _key, label in PANELS],
            DIMS=dims, BASE=BASE_FACETS, ARM=list(ARM_COLS), ALL=ALL, NA=NA,
            FACETS=list(FACETS), TRIAGE=TRIAGE_AGG,
            DEMOGRAPHIC_VARS=list(DEMOGRAPHIC_VARS), LENGTH_VAR=LENGTH_VAR,
            NO_SERIES=NO_SERIES,
            METRICS=list(SLICE_METRIC_CHOICES),
            METRIC_LABELS=[METRIC_LABELS.get(m, m) for m in SLICE_METRIC_CHOICES],
            NOSKILL=[levels.get(m) for m in SLICE_METRIC_CHOICES],
            VIEW_KEYS=[key for key, _ in VIEWS], VIEW_LABELS=[label for _, label in VIEWS],
            Z_95=Z_95,
            # positional lists, not a dict - CustomJS hands a python dict to JS as a Map
            REFERENCE_VARS=list(reference_level_of),
            REFERENCE_LEVELS=list(reference_level_of.values()),
            PALETTE=palette,
        ),
        code=_UPDATE_JS,
    )
    for widget in (*pins, metric_select, view_select, series_select):
        widget.js_on_change("value", callback)
    baseline_toggle.js_on_change("active", callback)

    layout = column(
        _header(context),
        _group_label("score and repair arm"),
        row(*[pins[dims.index(dim)] for dim in [*BASE_FACETS, *ARM_COLS]]),
        _group_label("compare strategies (optional)"),
        row(series_select),
        _group_label("reading"),
        row(metric_select, view_select),
        baseline_toggle,
        legend,
        *plots,
        _footnotes(),
        sizing_mode="stretch_width",
    )

    doc = Document(title=title)
    doc.add_root(layout)
    doc.js_on_event(DocumentReady, callback)
    return file_html(doc, INLINE, title)
