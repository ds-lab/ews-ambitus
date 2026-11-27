"""Stage C presentation layer for the paired contrasts: one section of the clinical page.

Built like html.py - every interaction a CustomJS callback over one ColumnDataSource, bound
by the same BokehJS constraints (a python dict reaches JS as a `Map`, `Div` content renders
into a shadow root and is styled inline). It is a section of `report.html` rather than a
page of its own, because a contrast only means something next to the curves of the two
arms it compares.

A chart and a table, both for one EWS and one metric:
  - a forest of the tests: one row per (family, level), the paired difference arm_a − arm_b
    and its 95% interval. Filled = rejected after Holm, open = not rejected, diamond = a
    secondary metric, which is bracketed but never tested. A family over offsets reads as
    its rows T=5 ... T=30.
  - the forest's rows as a table, so no value has to be read off a colour.
A colour is a pair of arms, the same in both and for every EWS.
"""

import polars as pl
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, CustomJS, Div, FactorRange, HoverTool, Select, Span
from bokeh.plotting import figure

from ews_eval.contract import OFFSET_COL
from ews_eval.evaluation.contrasts import ACROSS_EWS
from ews_eval.report.contrasts import with_labels
from ews_eval.report.notes import notes_html, questions_table
from ews_eval.report.runs import METRIC_LABELS

_LABEL_CSS = (
    "font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:#888;margin:14px 0 0 0;"
)
_NOTE_CSS = "color:#666;font-size:12px;line-height:1.7;margin-top:12px;"
_CODE_CSS = "background:#f0f0f0;padding:1px 4px;border-radius:3px;font-family:monospace;"
_FONT = "font-family:system-ui,-apple-system,sans-serif;"

_ROW_PX = 24
_FOREST_MIN_PX = 220

_FLOAT_COLS = ["value_a", "value_b", "diff", "diff_lo", "diff_hi", "bias", "p", "p_holm"]
_TEXT_COLS = [
    "family",
    "family_label",
    "level_label",
    "ews_model",
    "metric",
    "role",
    "pair",
    "color",
]

_UPDATE_JS = """
const data = full.data;
const n_rows = data["family"].length;
const ews = ews_select.value;
const ews_label = ews === ACROSS ? "across EWS" : ews;
const metric = metric_select.value;
const metric_label = METRIC_LABELS[METRICS.indexOf(metric)];

const fmt = (value, digits = 4) => (isFinite(value) ? value.toFixed(digits) : "–");
const signed = (value) => (isFinite(value) ? (value >= 0 ? "+" : "") + value.toFixed(4) : "–");
// p is never 0: the observed sample counts as a draw, so it is at least 2 / (draws + 1)
const fmt_p = (value) => (!isFinite(value) ? "–"
    : value < 0.001 ? value.toExponential(1) : value.toFixed(3));
const verdict = (row) => (data["role"][row] !== "confirmatory" ? "CI only"
    : data["reject"][row] === "yes" ? "rejected"
    : data["reject"][row] === "no" ? "not rejected" : "–");
const fill = (row) => (data["role"][row] !== "confirmatory" || data["reject"][row] === "yes"
    ? data["color"][row] : "white");
const marker = (row) => (data["role"][row] === "confirmatory" ? "circle" : "diamond");

// --- forest: the tests of this EWS and metric, in config order ----------------------
const rows = [];
for (let row = 0; row < n_rows; row++) {
    if (data["ews_model"][row] === ews && data["metric"][row] === metric) { rows.push(row); }
}
// a categorical axis runs bottom to top, so the first family goes last
const factors = rows.map((row) => [data["family_label"][row], data["level_label"][row]]).reverse();
forest_range.factors = factors.length ? factors : [["-", "nothing to show"]];

const forest = {y: [], x: [], lo: [], hi: [], color: [], fill: [], marker: [], pair: [], test: [],
                value_a: [], value_b: [], p: [], p_holm: [], verdict: [], n_pos: [], cells: []};
for (const row of rows) {
    if (!isFinite(data["diff"][row])) { continue; }  // gated by min_positives
    forest.y.push([data["family_label"][row], data["level_label"][row]]);
    forest.x.push(data["diff"][row]);
    forest.lo.push(data["diff_lo"][row]);
    forest.hi.push(data["diff_hi"][row]);
    forest.color.push(data["color"][row]);
    forest.fill.push(fill(row));
    forest.marker.push(marker(row));
    forest.pair.push(data["pair"][row]);
    forest.test.push(data["family_label"][row] + "  /  " + data["level_label"][row]
                     + "  (T=" + data[OFFSET][row] + ")");
    forest.value_a.push(fmt(data["value_a"][row]));
    forest.value_b.push(fmt(data["value_b"][row]));
    forest.p.push(fmt_p(data["p"][row]));
    forest.p_holm.push(fmt_p(data["p_holm"][row]));
    forest.verdict.push(verdict(row));
    forest.n_pos.push(data["n_pos"][row]);
    forest.cells.push(data["cells"][row]);
}
forest_source.data = forest;
forest_axis.axis_label = "difference in " + metric_label + " (arm_a − arm_b)";
forest_title.text = metric_label + " at the test offsets  -  " + ews_label
    + (rows.length && data["role"][rows[0]] !== "confirmatory" ? "  [secondary: intervals only, no test]" : "");

// --- legend and table: the pairs, then every forest row as text -----------------------
const pairs = [];
for (const row of rows) {
    if (!pairs.some(([pair]) => pair === data["pair"][row])) { pairs.push([data["pair"][row], data["color"][row]]); }
}
const swatch = (color) => '<span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
    + 'vertical-align:middle;margin-right:6px;background:' + color + '"></span>';
legend.text = pairs.length
    ? '<div style="font-size:13px;margin:8px 0 2px 0">'
      + pairs.map(([pair, color]) => '<span style="display:inline-block;margin:0 18px 4px 0;white-space:nowrap">'
                  + swatch(color) + pair + "</span>").join("")
      + '<div style="font-size:12px;color:#666;margin-top:2px">filled = rejected after Holm, '
      + "open = not rejected, diamond = secondary metric (interval only)</div></div>"
    : '<div style="font-size:13px;color:#999;margin:8px 0 2px 0">no contrasts for this selection</div>';

const text_cell = "padding:3px 12px 3px 0;text-align:left;white-space:nowrap;";
const number_cell = "padding:3px 12px 3px 0;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums;";
const headers = ["family", "level", "T", "pair", "arm_a", "arm_b", "difference", "95% CI", "p", "p (Holm)", ""];
// columns 4 to 9 hold numbers
const head = headers.map((header, column) => "<th style='" + (column >= 4 && column <= 9 ? number_cell : text_cell)
                                             + "'>" + header + "</th>").join("");
const body = rows.map((row) => "<tr>"
    + "<td style='" + text_cell + "'>" + data["family_label"][row] + "</td>"
    + "<td style='" + text_cell + "'>" + data["level_label"][row] + "</td>"
    + "<td style='" + text_cell + "'>" + data[OFFSET][row] + "</td>"
    + "<td style='" + text_cell + "'>" + swatch(data["color"][row]) + data["pair"][row] + "</td>"
    + "<td style='" + number_cell + "'>" + fmt(data["value_a"][row]) + "</td>"
    + "<td style='" + number_cell + "'>" + fmt(data["value_b"][row]) + "</td>"
    + "<td style='" + number_cell + "'>" + signed(data["diff"][row]) + "</td>"
    + "<td style='" + number_cell + "'>" + signed(data["diff_lo"][row]) + " to " + signed(data["diff_hi"][row]) + "</td>"
    + "<td style='" + number_cell + "'>" + fmt_p(data["p"][row]) + "</td>"
    + "<td style='" + number_cell + "'>" + fmt_p(data["p_holm"][row]) + "</td>"
    + "<td style='" + text_cell + "'>" + verdict(row) + "</td></tr>").join("");
table.text = rows.length
    ? "<div style='" + FONT + "font-size:12px;color:#1c1c1c;overflow-x:auto'>"
      + "<table style='border-collapse:collapse;margin:6px 0'><tr>" + head + "</tr>" + body + "</table></div>"
    : "";
"""


def metric_options(contrasts: pl.DataFrame) -> list[tuple[str, str]]:
    """(metric, dropdown label) - the confirmatory metric first, flagged as the tested one."""
    roles = contrasts.select("metric", "role").unique(maintain_order=True)
    ordered = roles.sort(pl.col("role") != "confirmatory", maintain_order=True)
    return [
        (
            metric,
            f"{METRIC_LABELS.get(metric, metric)}"
            + (" (tested)" if role == "confirmatory" else " (CI only)"),
        )
        for metric, role in ordered.iter_rows()
    ]


def _source_data(contrasts: pl.DataFrame) -> dict:
    """The labelled contrasts as plain arrays; floats through numpy so a null is a NaN."""
    frame = with_labels(contrasts)
    data = {col: frame[col].cast(pl.Float64).to_numpy() for col in _FLOAT_COLS}
    for col in _TEXT_COLS:
        data[col] = frame[col].cast(pl.String).fill_null("").to_list()
    data["reject"] = [
        "" if rejected is None else "yes" if rejected else "no"
        for rejected in frame["reject"].to_list()
    ]
    for col in (OFFSET_COL, "n_pos", "cells", "draws"):
        data[col] = frame[col].fill_null(0).to_list()
    return data


def _forest_height(contrasts: pl.DataFrame) -> int:
    """Tall enough for the most rows any (EWS, metric) selection shows."""
    rows = contrasts.group_by("ews_model", "metric").len()["len"].max() or 1
    return max(_FOREST_MIN_PX, _ROW_PX * rows + 110)


def _heading(contrasts: pl.DataFrame, context: dict) -> Div:
    settings = (context.get("manifest") or {}).get("contrasts") or {}
    tested = sorted(contrasts[OFFSET_COL].unique().to_list())
    detail = ""
    if settings:
        metric = METRIC_LABELS.get(settings.get("confirmatory"), settings.get("confirmatory"))
        detail = (
            f"{metric} tested, Holm per family and EWS at α = {settings.get('alpha')} "
            f"&nbsp;|&nbsp; {settings.get('draws'):,} paired draws per pair and offset "
            f"&nbsp;|&nbsp; cohort reaching_end, tests at T = {', '.join(map(str, tested))} min"
        )
    return Div(
        text=(
            f"<div style='{_FONT}color:#1c1c1c;margin-top:28px;border-top:1px solid #ddd;padding-top:18px'>"
            "<div style='font-size:18px;font-weight:600'>Paired contrasts</div>"
            f"<div style='color:#666;font-size:13px;margin-top:3px'>{detail}</div></div>"
        ),
        sizing_mode="stretch_width",
    )


def _group_label(text: str) -> Div:
    return Div(text=f"<div style='{_LABEL_CSS}'>{text}</div>", sizing_mode="stretch_width")


def _footnotes() -> Div:
    code = f"<code style='{_CODE_CSS}'>%s</code>"
    questions = questions_table(
        "What this section answers",
        ("Question", "Where"),
        [
            (
                "Does arm_a beat its baseline arm_b, beyond chance and after multiplicity?",
                "forest, filled points (and the table)",
            ),
            ("How large is the difference, and how certain?", "forest, point and whisker"),
            ("When does the difference appear?", "a family over offsets, its rows T=5 ... T=30"),
        ],
    )
    details = [
        "Each difference is arm_a − arm_b on the same patients, resampled together: every drawn "
        "patient brings their score in both arms. That is why these intervals are narrower than "
        "the per-arm intervals suggest - overlapping per-arm whiskers are no test.",
        f"Only the tested metric carries p-values; Holm runs within one family and EWS over its "
        f"levels. {code % 'p &lt; 2/D'} means none of the D draws fell on the far side of zero.",
        f"Cohort {code % 'reaching_end'}: the same patients at every T, so a trend over the rows "
        "T=5 ... T=30 is the score, not a changing population.",
        "A pair tested in several families is one contrast with one set of draws.",
        "The point is the difference on the observed data, not the bootstrap mean; the bootstrap "
        f"bias is in {code % 'contrasts.parquet'}.",
    ]
    return Div(
        text=notes_html(f"{_NOTE_CSS}{_FONT}", [questions], details), sizing_mode="stretch_width"
    )


def contrast_section(contrasts: pl.DataFrame, context: dict):
    """The section as a bokeh layout, plus the callback that draws its first frame.

    Args:
        contrasts: `report.contrasts.load_contrasts` - Stage B's `contrasts.parquet`.
        context: the run context from `report.runs.load_run`, for the heading.
    """
    full = ColumnDataSource(_source_data(contrasts))
    forest_source = ColumnDataSource(
        {
            key: []
            for key in (
                "y",
                "x",
                "lo",
                "hi",
                "color",
                "fill",
                "marker",
                "pair",
                "test",
                "value_a",
                "value_b",
                "p",
                "p_holm",
                "verdict",
                "n_pos",
                "cells",
            )
        }
    )

    forest_range = FactorRange(factors=[("-", "-")], group_padding=0.8, factor_padding=0.15)
    forest = figure(
        height=_forest_height(contrasts),
        sizing_mode="stretch_width",
        y_range=forest_range,
        x_axis_label="difference",
        tools="pan,box_zoom,wheel_zoom,reset,save",
        title="",
    )
    forest.yaxis.major_label_text_font_size = "11px"
    forest.yaxis.group_text_font_size = "11px"
    # the family names are longer than their few rows are tall: rotated, neighbours overlap
    forest.yaxis.group_label_orientation = "horizontal"
    forest.yaxis.separator_line_color = "#bbbbbb"
    forest.ygrid.grid_line_color = None
    forest.ygrid.band_fill_color = "#000000"
    forest.ygrid.band_fill_alpha = 0.04
    forest.add_layout(
        Span(location=0, dimension="height", line_color="#999", line_dash="dashed", line_width=1)
    )
    forest.segment(
        x0="lo", x1="hi", y0="y", y1="y", line_color="color", line_width=2, source=forest_source
    )
    points = forest.scatter(
        x="x",
        y="y",
        marker="marker",
        size=10,
        fill_color="fill",
        line_color="color",
        line_width=2,
        source=forest_source,
    )
    forest.add_tools(
        HoverTool(
            renderers=[points],
            tooltips=[
                ("pair", "@pair"),
                ("test", "@test"),
                ("arm_a / arm_b", "@value_a / @value_b"),
                ("difference", "@x{+0.0000}"),
                ("95% CI", "@lo{+0.0000} to @hi{+0.0000}"),
                ("p / Holm", "@p / @p_holm (@verdict)"),
                ("positives", "@n_pos{0,0}"),
                ("joint-table cells", "@cells{0,0}"),
            ],
        )
    )

    options = metric_options(contrasts)
    # the per-EWS families first, then the family that compares the rulesets
    ews_values = sorted(
        ews for ews in contrasts["ews_model"].unique().to_list() if ews != ACROSS_EWS
    )
    ews_options = [(ews, ews) for ews in ews_values]
    if ACROSS_EWS in contrasts["ews_model"].to_list():
        ews_options.append((ACROSS_EWS, "across EWS"))
    ews_select = Select(
        title="EWS",
        options=ews_options,
        value="NEWS" if "NEWS" in ews_values else ews_options[0][0],
        width=155,
    )
    metric_select = Select(title="Metric", options=options, value=options[0][0], width=240)
    legend = Div(text="", sizing_mode="stretch_width")
    table = Div(text="", sizing_mode="stretch_width")

    callback = CustomJS(
        args=dict(
            full=full,
            forest_source=forest_source,
            forest_range=forest_range,
            ews_select=ews_select,
            metric_select=metric_select,
            legend=legend,
            table=table,
            forest_axis=forest.xaxis[0],
            forest_title=forest.title,
            METRICS=[metric for metric, _label in options],
            METRIC_LABELS=[METRIC_LABELS.get(metric, metric) for metric, _label in options],
            OFFSET=OFFSET_COL,
            FONT=_FONT,
            ACROSS=ACROSS_EWS,
        ),
        code=_UPDATE_JS,
    )
    for widget in (ews_select, metric_select):
        widget.js_on_change("value", callback)

    layout = column(
        _heading(contrasts, context),
        _group_label("selection"),
        row(ews_select, metric_select),
        legend,
        forest,
        _group_label("the tests as a table"),
        table,
        _footnotes(),
        sizing_mode="stretch_width",
    )
    return layout, callback
