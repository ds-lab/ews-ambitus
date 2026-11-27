"""The notes under every report page, in one shape: the questions it answers, then the details.

A question row says which controls answer it, so a reader starts from what they want to know
instead of from a wall of caveats. The details are the caveats, one bullet each.

Plain HTML strings with inline styles - a bokeh `Div` renders into a shadow root, so a
stylesheet would not reach it.
"""
_CELL = "padding:3px 14px 3px 0;vertical-align:top;text-align:left;"


def questions_table(title: str, header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    """A titled table: one row per question, one column per control that answers it."""
    head = "".join(f"<th style='{_CELL}'>{h}</th>" for h in header)
    body = "".join(
        "<tr>" + "".join(f"<td style='{_CELL}'>{cell}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return (f"<b>{title}</b>"
            f"<table style='border-collapse:collapse;margin:4px 0 10px 0'>"
            f"<tr>{head}</tr>{body}</table>")


def details_list(items: list[str]) -> str:
    """The caveats, one bullet each."""
    bullets = "".join(f"<li>{item}</li>" for item in items)
    return f"<b>Details</b><ul style='margin:4px 0 0 0;padding-left:18px'>{bullets}</ul>"


def notes_html(style: str, tables: list[str], details: list[str]) -> str:
    """The whole notes block: the question tables, then the details."""
    return f"<div style='{style}'>{''.join(tables)}{details_list(details)}</div>"
