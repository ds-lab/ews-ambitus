"""Stage C presentation layer: the metrics of a run as one self-contained HTML page.

Bokeh rather than a served dashboard on purpose - `file_html(..., INLINE, ...)` inlines
BokehJS, so the result is a single file that opens offline and can be handed around.
Everything interactive is a CustomJS callback over one ColumnDataSource holding the whole
(small) metrics frame; no python process stands behind the page.

Two constraints of BokehJS shape the code below and are easy to trip over again:
a python dict handed to `CustomJS(args=...)` arrives as a JS `Map`, not an object, so
every lookup table is passed as a list indexed in `FACET_COLS` order; and Bokeh 3 renders
`Div` content into a shadow root, so a page-level stylesheet cannot reach it - anything
inside a Div is styled inline.
"""
import json

import polars as pl
from bokeh.core.properties import field
from bokeh.document import Document
from bokeh.embed import file_html
from bokeh.events import DocumentReady
from bokeh.layouts import column, row
from bokeh.models import (
    Button, CheckboxGroup, ColumnDataSource, CustomJS, Div, HoverTool, Select, Span,
)
from bokeh.palettes import Colorblind8
from bokeh.plotting import figure
from bokeh.resources import INLINE

from ews_eval.contract import OFFSET_COL
from ews_eval.evaluation.triage import TRIAGE_AGG
from ews_eval.evaluation.windowing import EXPANDING_LABEL
from ews_eval.report.contrasts_html import contrast_section
from ews_eval.report.notes import notes_html, questions_table
from ews_eval.report.runs import (
    CONTEXT_COLS,
    DIM_LABELS,
    EXEMPT_FROM_PIN,
    FACET_COLS,
    MASK_WITHOUT_MISSINGNESS,
    METRIC_CHOICES,
    METRIC_LABELS,
    NA,
    no_skill_levels,
)

# The "this dimension is not split into series" entry of the dash dropdown.
NO_DASH = "(none)"

DASH_PATTERNS = ["solid", "dashed", "dotdash", "dashdot"]
# CSS has no dotdash/dashdot, and the legend only has to say "not the solid one".
CSS_DASH = ["solid", "dashed", "dashed", "dashed"]
# Reserved for the triage overlay, so a triage line never shares a pattern with a series.
TRIAGE_DASH = "dotted"

# The dimensions a triage row has no value of its own for: it is its own aggregation, has
# nothing to impute and no window. With the overlay on, these pins do not apply to it.
TRIAGE_FREE = ["aggregation", "imputation_strategy", "window"]

# The slice the page opens on: the plainest thing the run contains, so the first frame is
# the untouched data and every later comparison is read as a departure from it.
OPENING_PINS = {
    "ews_model": "NEWS",
    "mask_id": "none",
    "imputation_strategy": NA,
    "gap_strategy": NA,
    "aggregation": "mean",
    "window": EXPANDING_LABEL,
    "cohort": "reaching_end",
}

# The comparisons the run exists to answer. Each preset names the two dimensions it splits
# into series and, where the question is about a subset, the values a dimension is allowed
# to take while it is active (`limit`) - a pin picks one value, a limit keeps several.
PRESETS = [
    # do the scores differ at all, with nothing else varying
    dict(label="1a  EWS models", color="ews_model", dash=NO_DASH),
    #recent vitals vs the whole trajectory
    dict(label="2a  EWS x window", color="ews_model", dash="window"),
    # extreme-value vs central-tendency summaries of the trajectory
    dict(label="2b  Aggregations", color="aggregation", dash=NO_DASH),
    # mputation, read separately for the raw and the normalized score
    # complete cases against the observed data; the synthetic masks are not the
    # question here, so they are filtered out rather than pinned away
    dict(label="3a  Complete case", color="ews_model", dash="mask_id",
         limit={"mask_id": [MASK_WITHOUT_MISSINGNESS, NA]}),
    dict(label="3b  Imputation x normalization", color="imputation_strategy",
         dash="score_kind"),
    # what filling an untouched vital sign with an assumption costs
    dict(label="3c  Gap strategies", color="gap_strategy", dash=NO_DASH),
    # does normalizing the sum of available sub-scores rescue a sparse interval
    dict(label="3d  Normalization x EWS", color="score_kind", dash="ews_model"),
    # does watching the trajectory (an aggregation over it) beat the first assessment: each gap
    # strategy next to the triage scored with the same gap strategy. Forward fill, so both
    # sides score the latest known value of every vital and a gap strategy only fills
    # what was not measured yet - without it a minute holds ~3 of 6 vitals and the
    # comparison measures per-minute completeness instead. The only presets that move
    # pins - without them the comparison is not the one the label names.
    dict(label="4a  Repeated measurement x gap vs triage", color="gap_strategy",
         dash=NO_DASH, triage=True, pins={"imputation_strategy": "forward", "aggregation": "mean"}),
]

# Float columns go through numpy so a null survives as NaN and breaks the curve there.
_FLOAT_COLS = [
    "coverage", "prevalence",
    "net_benefit", "net_benefit_all", "nb_threshold",
    "ppv_at_fixed_sens", "thresh_at_fixed_sens",
    "ppv_at_fixed_spec", "thresh_at_fixed_spec",
    *METRIC_CHOICES,
]

_LABEL_CSS = ("font-size:11px;letter-spacing:.08em;text-transform:uppercase;"
              "color:#888;margin:14px 0 0 0;")
_NOTE_CSS = "color:#666;font-size:12px;line-height:1.7;margin-top:12px;"
_CODE_CSS = "background:#f0f0f0;padding:1px 4px;border-radius:3px;font-family:monospace;"

_UPDATE_JS = """
const D = full.data;
const N = D[OFFSET].length;

const metric = metric_select.value;
const color_dim = color_select.value;
// Splitting one dimension two ways would silently halve the series; fall back to no dash.
const dash_dim = dash_select.value === color_dim ? NO_DASH : dash_select.value;

const free = [color_dim];
if (dash_dim !== NO_DASH) { free.push(dash_dim); }

// A dimension that is split into series is not pinned - say so in the UI.
for (let d = 0; d < DIMS.length; d++) { pins[d].disabled = free.includes(DIMS[d]); }

// A preset may restrict a split dimension to a subset of its values (complete-case
// analysis is "full and none", not one mask), which no pin can express. The restriction
// lives in `limit_source` and only ever applies to dimensions that are split into series
// - a pinned dimension already has exactly one value.
const limit = limit_source.data;
const limited = Object.keys(limit).filter((dim) => free.includes(dim));

// --- filter -------------------------------------------------------------------
// A strategy pin does not apply to the mask without missingness: there is nothing for
// imputation or gap handling to act on there, so those rows only ever carry the
// baseline and would otherwise vanish from a full-vs-none comparison.
// The triage baseline is an overlay: off, its rows never show; on, each one ignores the
// pins it has no value for (TRIAGE_FREE) and is drawn dotted in the colour of its series.
const show_triage = triage_toggle.active.includes(0);
const keep = [];
for (let i = 0; i < N; i++) {
    const is_triage = D["aggregation"][i] === TRIAGE;
    if (is_triage && !show_triage) { continue; }
    let ok = true;
    for (let d = 0; d < DIMS.length; d++) {
        const dim = DIMS[d];
        if (free.includes(dim)) { continue; }
        if (is_triage && TRIAGE_FREE.includes(dim)) { continue; }
        if (D[dim][i] === pins[d].value) { continue; }
        if (EXEMPT.includes(dim) && D["mask_id"][i] === FULL_MASK) { continue; }
        ok = false;
        break;
    }
    for (const dim of limited) {
        if (!ok) { break; }
        if (is_triage && TRIAGE_FREE.includes(dim)) { continue; }
        if (!limit[dim].includes(D[dim][i])) { ok = false; }
    }
    if (ok) { keep.push(i); }
}

// --- group into series --------------------------------------------------------
const groups = new Map();
const color_values = [];
const dash_values = dash_dim === NO_DASH ? [""] : [];
for (const i of keep) {
    const cv = String(D[color_dim][i]);
    const dv = dash_dim === NO_DASH ? "" : String(D[dash_dim][i]);
    if (!color_values.includes(cv)) { color_values.push(cv); }
    if (!dash_values.includes(dv)) { dash_values.push(dv); }
    const key = cv + "\\u0000" + dv + (D["aggregation"][i] === TRIAGE ? "\\u0000t" : "");
    if (!groups.has(key)) { groups.set(key, []); }
    groups.get(key).push(i);
}
color_values.sort();
dash_values.sort();

const lines = {xs: [], ys: [], cov: [], color: [], dash: [], label: []};
const points = {
    x: [], value: [], coverage: [], label: [], color: [],
    n: [], n_cohort: [], n_pos: [], prevalence: [], ppv_sens: [], nne_sens: [],
    nb: [], nb_all: [],
};

const keys = Array.from(groups.keys()).sort();
for (const key of keys) {
    const idx = groups.get(key);
    idx.sort((a, b) => D[OFFSET][a] - D[OFFSET][b]);

    const parts = key.split("\\u0000");
    const color = PALETTE[color_values.indexOf(parts[0]) % PALETTE.length];
    const dash_i = Math.max(0, dash_values.indexOf(parts[1]));
    const triage_line = parts.length > 2;
    const label = (dash_dim === NO_DASH ? parts[0] : parts[0] + "  /  " + parts[1])
        + (triage_line ? "  (triage)" : "");

    lines.xs.push(idx.map((i) => D[OFFSET][i]));
    lines.ys.push(idx.map((i) => D[metric][i]));
    lines.cov.push(idx.map((i) => D["coverage"][i]));
    lines.color.push(color);
    lines.dash.push(triage_line ? TRIAGE_DASH : DASHES[dash_i % DASHES.length]);
    lines.label.push(label);

    for (const i of idx) {
        if (!isFinite(D[metric][i])) { continue; }  // an unevaluable stratum has no marker
        points.x.push(D[OFFSET][i]);
        points.value.push(D[metric][i]);
        points.coverage.push(D["coverage"][i]);
        points.label.push(label);
        points.color.push(color);
        points.n.push(D["n"][i]);
        points.n_cohort.push(D["n_cohort"][i]);
        points.n_pos.push(D["n_pos"][i]);
        points.prevalence.push(D["prevalence"][i]);
        // NNE - patients flagged per true case - is what a PPV of 0.002 actually costs
        const ppv = D["ppv_at_fixed_sens"][i];
        points.ppv_sens.push(ppv);
        points.nne_sens.push(isFinite(ppv) && ppv > 0 ? 1 / ppv : NaN);
        points.nb.push(D["net_benefit"][i]);
        points.nb_all.push(D["net_benefit_all"][i]);
    }
}

line_source.data = lines;
point_source.data = points;

// --- chrome -------------------------------------------------------------------
// Every metric carries its own no-skill level, so a curve can be read without already
// knowing what "good" means for it. Most levels are constants - AUROC 0.5, BSS 0, lift
// 1x, and the complement of an operating point's target. AUPRC's is the prevalence,
// which is three orders of magnitude smaller and *drifts across offsets* in the
// reaching_t cohort; a flat line there flatters a curve that is only tracking its own
// shrinking baseline, so it gets a per-offset curve instead of a Span.
const m_i = METRICS.indexOf(metric);
const level = NOSKILL[m_i];
if (level === null) {
    const by_x = new Map();
    for (let i = 0; i < points.x.length; i++) {
        const v = points.prevalence[i];
        if (!isFinite(v)) { continue; }
        if (!by_x.has(points.x[i])) { by_x.set(points.x[i], []); }
        by_x.get(points.x[i]).push(v);
    }
    const xs = Array.from(by_x.keys()).sort((a, b) => a - b);
    reference.visible = false;
    reference_source.data = {
        x: xs,
        y: xs.map((x) => by_x.get(x).reduce((a, b) => a + b, 0) / by_x.get(x).length),
    };
} else {
    reference.location = level;
    reference.visible = true;
    reference_source.data = {x: [], y: []};
}

const m_label = METRIC_LABELS[m_i];
metric_axis.axis_label = m_label;
// An active subset restriction is not visible in any dropdown, so the title carries it.
const restriction = limited.length
    ? "  [" + limited.map((dim) => dim + " in " + limit[dim].join("/")).join(", ") + "]"
    : "";
metric_title.text = groups.size
    ? m_label + " over time  -  " + groups.size + " series, "
      + (dash_dim === NO_DASH ? color_dim : color_dim + " x " + dash_dim) + restriction
    : m_label + " over time  -  nothing matches this selection" + restriction;

const swatches = [];
for (let j = 0; j < keys.length; j++) {
    const css = lines.dash[j] === TRIAGE_DASH
        ? "dotted" : CSS_DASHES[DASHES.indexOf(lines.dash[j]) % CSS_DASHES.length];
    swatches.push(
        '<span style="display:inline-block;margin:0 18px 4px 0;white-space:nowrap">' +
        '<span style="display:inline-block;width:26px;vertical-align:middle;' +
        'margin-right:6px;border-top:3px ' + css + " " + lines.color[j] + '"></span>' +
        lines.label[j] + "</span>"
    );
}
legend.text = swatches.length
    ? '<div style="font-size:13px;margin:8px 0 2px 0">' + swatches.join("") + "</div>"
    : '<div style="font-size:13px;color:#999;margin:8px 0 2px 0">' +
      "no series match the current selection</div>";
"""


def _source_data(metrics: pl.DataFrame) -> dict:
    """The metrics frame as plain arrays, floats via numpy so nulls survive as NaN."""
    columns = [OFFSET_COL, *FACET_COLS, *CONTEXT_COLS, *METRIC_CHOICES]
    return {
        col: metrics[col].to_numpy() if col in _FLOAT_COLS else metrics[col].to_list()
        for col in columns
    }


def _header(context: dict) -> Div:
    """Which run, which endpoint, which cohort - so a saved page stays self-explaining."""
    manifest = context.get("manifest") or {}
    eval_cfg = (context.get("eval_config") or {}).get("evaluation") or {}
    dataset = (context.get("config") or {}).get("dataset") or {}
    labels = manifest.get("labels") or {}

    label_cfg = eval_cfg.get("label") or {}
    endpoint = ", ".join(f"{k}={v}" for k, v in label_cfg.items()) or "unknown endpoint"
    positives, patients = labels.get("positive"), labels.get("patients")
    prevalence = f" ({positives / patients:.2%} positive)" if positives and patients else ""

    return Div(text=(
        "<div style='font-family:system-ui,-apple-system,sans-serif;color:#1c1c1c'>"
        f"<div style='font-size:20px;font-weight:600'>{context.get('run', 'ews_eval run')}</div>"
        f"<div style='color:#666;font-size:13px;margin-top:3px'>"
        f"endpoint: {endpoint} &nbsp;|&nbsp; "
        f"dataset: {dataset.get('name', '?')} {dataset.get('year', '')} &nbsp;|&nbsp; "
        f"{patients or '?'} labelled patients{prevalence}</div></div>"
    ), sizing_mode="stretch_width")


def _group_label(text: str) -> Div:
    return Div(text=f"<div style='{_LABEL_CSS}'>{text}</div>", sizing_mode="stretch_width")


def _footnotes() -> Div:
    """What the page answers, then the things about this data that would otherwise be read as a bug."""
    code = f"<code style='{_CODE_CSS}'>%s</code>"
    preset = {p["label"][:2]: f"<b>{p['label']}</b>" for p in PRESETS}
    questions = questions_table("What this page answers", ("Question", "Preset"), [
        ("Do the EWS differ at all?", preset["1a"]),
        ("Do recent vitals beat the whole trajectory?", preset["2a"]),
        ("Which summary of the trajectory works best?", preset["2b"]),
        ("Does restricting to complete cases change the result?", preset["3a"]),
        ("Does imputation help, for the raw and the normalized score?", preset["3b"]),
        ("What does filling an unmeasured vital with an assumption cost?", preset["3c"]),
        ("Does normalization rescue a sparsely measured interval?", preset["3d"]),
        ("Does watching the trajectory beat a single triage assessment?", preset["4a"]),
    ])
    label = METRIC_LABELS
    metrics = questions_table("Which metric", ("Question", "Metric"), [
        ("How well does the score rank patients?",
         f"{label['auprc']} ({label['auprc_lift']} on {code % 'reaching_t'})"),
        ("Is it worth using at the threshold probability p_t?",
         f"{label['net_benefit_std']}, {label['pt_max']}"),
        ("What does it cost at a fixed sensitivity / specificity?",
         f"{label['spec_at_fixed_sens']}, {label['sens_at_fixed_spec']} (hover: PPV)"),
    ])
    details = [
        f"{code % 'Cohort'}: {code % 'reaching_end'} = the same patients at every T, so a trend is "
        f"real; {code % 'reaching_t'} = everyone present at T, so the population changes along "
        "the curve.",
        f"{code % 'Normalization'}: {code % 'raw'} = sum of the sub-scores; {code % 'norm'} = "
        "rescaled by the sub-scores actually available, so a missing vital no longer deflates "
        "the total.",
        f"The {code % MASK_WITHOUT_MISSINGNESS} mask has no missingness, so Imputation and Gap "
        "strategy pins do not apply to it - it always shows the baseline.",
        f"{code % 'triage'} = the first value of each vital up to T, scored once; dotted, and it "
        "ignores the aggregation, imputation and window pins. Compare it under forward fill "
        "(4a) - otherwise a 1-minute row holds about half the vitals and triage wins by "
        "construction.",
        f"{code % 'ewm'} ignores the window size; {code % 'latest'} is empty once the window "
        "holds no measurement.",
        "AUPRC rather than AUROC: at these prevalences AUROC mostly reports how easy the case "
        "mix is. AUPRC's no-skill line is the prevalence.",
        f"Net benefit is standardised: 0 = alert nobody, 1 = the best any model could do. "
        f"{code % 'p_t max'} = the threshold probability above which no cutoff beats doing "
        "nothing.",
        "Operating points are interpolated along the ROC curve, because a coarse score often "
        f"cannot hit the target exactly; {code % 'thresh_at_*'} names the score bucket.",
    ]
    style = f"{_NOTE_CSS}font-family:system-ui,-apple-system,sans-serif"
    return Div(text=notes_html(style, [questions, metrics], details), sizing_mode="stretch_width")


def _hover(renderer, y_field: str, y_label: str, operating_point: bool = False) -> HoverTool:
    tooltips = [
        ("series", "@label"),
        ("offset", "@x min"),
        (y_label, f"@{y_field}{{0.0000}}"),
        ("n / cohort", "@n{0,0} / @n_cohort{0,0}"),
        ("coverage", "@coverage{0.0%}"),
        ("positives", "@n_pos{0,0} (@prevalence{0.000%})"),
    ]
    if operating_point:
        # what the fixed-sensitivity operating point costs, in the units a clinician pays
        tooltips.append(("PPV @ fixed Se", "@ppv_sens{0.0000} (NNE @nne_sens{0,0})"))
        # the decision-analytic side: what the score earns, and against which alternative
        tooltips.append(("net benefit", "@nb{0.000000} (treat-all @nb_all{0.000000})"))
    return HoverTool(renderers=[renderer], tooltips=tooltips)


def _no_skill(eval_cfg: dict | None) -> list:
    """The no-skill level of each metric, in METRIC_CHOICES order - what the callback needs.

    `None` means "not a constant": AUPRC's baseline is the prevalence, which drifts across
    offsets in the reaching_t cohort (0.00139 -> 0.00095 over the first hour of the full
    NEMSIS run), so the callback draws it as a curve instead of a flat Span.
    """
    levels = no_skill_levels(eval_cfg)
    return [levels.get(metric) for metric in METRIC_CHOICES]


def _default_pin(dim: str, options: list[str]) -> str:
    """The value this dimension opens on: `OPENING_PINS` where the run offers it.

    Falls back to the first baseline-ish option, then to whatever the run does have - a
    run configured without, say, the expanding window still has to open on something.
    """
    preferred = OPENING_PINS.get(dim)
    if preferred in options:
        return preferred
    for fallback in (NA, "raw", "mean", "full"):
        if fallback in options:
            return fallback
    return options[0]


def _preset_button(preset: dict, color_select: Select, dash_select: Select,
                   limit_source: ColumnDataSource, callback: CustomJS,
                   pins: list[Select], triage_toggle: CheckboxGroup) -> Button:
    """A preset moves the series dropdowns and sets its subset restriction, if any.

    The pins stay where the user put them - a preset answers "which comparison", not
    "which slice" - unless the preset names `pins` its comparison cannot do without (a
    pin the run does not offer is left alone). It switches the triage overlay to its
    `triage` value, off by default, so the buttons stay independent of the order they are
    pressed in. `limit_source` is written directly rather than through a widget, so the
    callback has to be fired by hand afterwards.
    """
    # positional against FACET_COLS, like `pins` itself
    pin_values = [[FACET_COLS.index(dim), value] for dim, value in (preset.get("pins") or {}).items()]
    button = Button(label=preset["label"], button_type="light", width=195)
    button.js_on_click(CustomJS(
        args=dict(color_select=color_select, dash_select=dash_select,
                  limit_source=limit_source, callback=callback,
                  pins=pins, pin_values=pin_values, triage_toggle=triage_toggle,
                  triage=bool(preset.get("triage")),
                  color_dim=preset["color"], dash_dim=preset["dash"],
                  # as JSON, not as a dict: CustomJS hands a python dict to JS as a Map,
                  # which is not what `ColumnDataSource.data` may be assigned
                  limit_json=json.dumps(preset.get("limit") or {})),
        code="""
        // A preset without a restriction clears the previous one, so the buttons stay
        // independent of the order they are pressed in.
        limit_source.data = JSON.parse(limit_json);
        for (const [d, value] of pin_values) {
            if (pins[d].options.includes(value)) { pins[d].value = value; }
        }
        triage_toggle.active = triage ? [0] : [];
        color_select.value = color_dim;
        dash_select.value = dash_dim;
        callback.execute();
        """,
    ))
    return button


def _preset_rows(buttons: list[Button], per_row: int = 4) -> list[list[Button]]:
    """Wrap the preset buttons - a single row of them runs off the side of the page."""
    return [buttons[i:i + per_row] for i in range(0, len(buttons), per_row)]


def build_report(metrics: pl.DataFrame, values: dict[str, list[str]],
                 context: dict, title: str, contrasts: pl.DataFrame | None = None) -> str:
    """Render the whole page and return it as HTML.

    Args:
        metrics: the normalized frame from `report.load_metrics`.
        values: `report.dimension_values(metrics)` - the dropdown contents.
        context: the run context from `report.load_run`, used for the header.
        title: the browser title.
        contrasts: Stage B's `contrasts.parquet`, if the run has one - appended as the
            paired-contrasts section (contrasts_html.py).
    """
    full_source = ColumnDataSource(_source_data(metrics))
    line_source = ColumnDataSource(
        {k: [] for k in ("xs", "ys", "cov", "color", "dash", "label")}
    )
    point_source = ColumnDataSource(
        {k: [] for k in ("x", "value", "coverage", "label", "color",
                         "n", "n_cohort", "n_pos", "prevalence",
                         "ppv_sens", "nne_sens", "nb", "nb_all")}
    )
    # the AUPRC no-skill baseline is a curve, not a constant - see the callback
    reference_source = ColumnDataSource({"x": [], "y": []})
    # not really a data source: the {dimension: allowed values} restriction a preset can
    # set, held here because it is the one container CustomJS can both read and write
    limit_source = ColumnDataSource(data={})

    metric_figure = figure(
        height=420, sizing_mode="stretch_width",
        x_axis_label="offset from first observation (min)", y_axis_label="AUROC",
        tools="pan,box_zoom,wheel_zoom,reset,save", title="AUROC over time",
    )
    reference = Span(location=0.5, dimension="width", line_color="#999",
                     line_dash="dashed", line_width=1)
    metric_figure.add_layout(reference)
    metric_figure.line(x="x", y="y", source=reference_source, line_color="#999",
                       line_dash="dashed", line_width=1)
    metric_figure.multi_line(xs="xs", ys="ys", line_color="color",
                             line_dash=field("dash"), line_width=2, source=line_source)
    metric_points = metric_figure.scatter(x="x", y="value", size=7, fill_color="color",
                                          line_color="white", source=point_source)
    metric_figure.add_tools(_hover(metric_points, "value", "metric", operating_point=True))

    coverage_figure = figure(
        height=180, sizing_mode="stretch_width", x_range=metric_figure.x_range,
        x_axis_label="offset from first observation (min)", y_axis_label="coverage",
        tools="pan,box_zoom,wheel_zoom,reset,save",
        title="fraction of the cohort with a score at T",
    )
    coverage_figure.y_range.start, coverage_figure.y_range.end = 0, 1.02
    coverage_figure.multi_line(xs="xs", ys="cov", line_color="color",
                               line_dash=field("dash"), line_width=2, source=line_source)
    coverage_points = coverage_figure.scatter(x="x", y="coverage", size=6,
                                              fill_color="color", line_color="white",
                                              source=point_source)
    coverage_figure.add_tools(_hover(coverage_points, "coverage", "coverage"))

    # --- widgets --------------------------------------------------------------
    # A list, not a dict: CustomJS hands a python dict to JS as a Map, so the callback
    # indexes these positionally against FACET_COLS instead.
    pins = [
        Select(title=DIM_LABELS[dim], options=values[dim],
               value=_default_pin(dim, values[dim]), width=155)
        for dim in FACET_COLS
    ]
    metric_select = Select(
        title="Metric", options=[(m, METRIC_LABELS.get(m, m)) for m in METRIC_CHOICES],
        value=METRIC_CHOICES[0], width=185,
    )
    # The page opens on the first preset - the plain "do the scores differ" comparison.
    color_select = Select(title="Colour by", options=FACET_COLS,
                          value=PRESETS[0]["color"], width=175)
    dash_select = Select(title="Dash by", options=[NO_DASH, *FACET_COLS],
                         value=PRESETS[0]["dash"], width=175)
    legend = Div(text="", sizing_mode="stretch_width")
    triage_toggle = CheckboxGroup(labels=["show the triage baseline (dotted)"], active=[])

    callback = CustomJS(
        args=dict(
            full=full_source, line_source=line_source, point_source=point_source,
            pins=pins, metric_select=metric_select, color_select=color_select,
            dash_select=dash_select, reference=reference, legend=legend,
            triage_toggle=triage_toggle, TRIAGE=TRIAGE_AGG, TRIAGE_FREE=TRIAGE_FREE,
            TRIAGE_DASH=TRIAGE_DASH,
            reference_source=reference_source, limit_source=limit_source,
            METRICS=list(METRIC_CHOICES),
            METRIC_LABELS=[METRIC_LABELS.get(m, m) for m in METRIC_CHOICES],
            NOSKILL=_no_skill((context.get("eval_config") or {}).get("evaluation")),
            # the python-side figure helpers (`fig.yaxis`) do not exist in BokehJS
            metric_axis=metric_figure.yaxis[0], metric_title=metric_figure.title,
            DIMS=FACET_COLS, EXEMPT=list(EXEMPT_FROM_PIN),
            FULL_MASK=MASK_WITHOUT_MISSINGNESS, NO_DASH=NO_DASH, OFFSET=OFFSET_COL,
            PALETTE=list(Colorblind8), DASHES=DASH_PATTERNS, CSS_DASHES=CSS_DASH,
        ),
        code=_UPDATE_JS,
    )
    for widget in (*pins, metric_select, color_select, dash_select):
        widget.js_on_change("value", callback)
    triage_toggle.js_on_change("active", callback)

    layout = column(
        _header(context),
        _group_label("pin"),
        row(*pins[:4]),
        row(*pins[4:]),
        _group_label("series"),
        row(metric_select, color_select, dash_select),
        triage_toggle,
        _group_label("presets"),
        *[row(*buttons) for buttons in _preset_rows(
            [_preset_button(preset, color_select, dash_select, limit_source, callback,
                            pins, triage_toggle)
             for preset in PRESETS])],
        legend,
        metric_figure,
        coverage_figure,
        _footnotes(),
        sizing_mode="stretch_width",
    )
    section_callback = None
    if contrasts is not None and contrasts.height:
        section, section_callback = contrast_section(contrasts, context)
        layout.children.append(section)

    # The page starts with empty sources: the same callbacks draw the first frame.
    doc = Document(title=title)
    doc.add_root(layout)
    doc.js_on_event(DocumentReady, callback)
    if section_callback is not None:
        doc.js_on_event(DocumentReady, section_callback)
    return file_html(doc, INLINE, title)
