"""Pictures and charts of the dashboard.

Colours follow a rule from real control rooms: the screen is gray, and strong colours are kept for
what needs attention. Green and red only ever mean accept and reject, always with a word next to it.
"""

import base64
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image, ImageDraw

CRITICAL = "#dc3c3d"
SERIES = ("#338ced", "#e76624", "#00a888", "#d28e05")  # fixed order, safe for colour blindness
TEXT, MUTED, LINES, SURFACE = "#efefef", "#9c9c9c", "#33373b", "#121416"
SIDE = 512


def picture(text: str) -> Image.Image:
    """Decode a base64 picture and enlarge it for the screen."""
    image = Image.open(BytesIO(base64.b64decode(text))).convert("RGB")
    return image.resize((SIDE, SIDE), Image.Resampling.BILINEAR)


def marked_photo(result: dict) -> Image.Image:
    """Return the photo with the boxes. A rejected part without a box gets a circle instead."""
    photo = picture(result["photo_png"])
    zoom = SIDE / Image.open(BytesIO(base64.b64decode(result["photo_png"]))).width
    draw = ImageDraw.Draw(photo)
    for box in result["boxes"]:
        left, top = box["left"] * zoom, box["top"] * zoom
        corner = (left + box["width"] * zoom, top + box["height"] * zoom)
        draw.rectangle((left, top, *corner), outline=CRITICAL, width=3)
    if result["decision"] == "reject" and not result["boxes"]:
        x, y = (value * zoom for value in result["peak"])
        draw.ellipse((x - 24, y - 24, x + 24, y + 24), outline=CRITICAL, width=3)
    return photo


def heatmap(result: dict, opacity: float) -> Image.Image:
    """Lay the heatmap over the photo."""
    return Image.blend(picture(result["photo_png"]), picture(result["heatmap_png"]), opacity)


def banner(result: dict) -> str:
    """Return the large decision line as HTML. It holds no text from the user."""
    rejected = result["decision"] == "reject"
    # Darker than usual, so that the small white text stays readable.
    colour, word = ("#b92b2c", "✕ REJECT") if rejected else ("#0a7a1a", "✓ ACCEPT")
    return (
        f'<div style="background:{colour};color:#fff;padding:14px 20px;border-radius:4px;'
        'display:flex;justify-content:space-between;align-items:center">'
        f'<span style="font-size:28px;font-weight:700;letter-spacing:1px">{word}</span>'
        f'<span style="font-size:17px">score {result["anomaly_score"]:.2f} &nbsp; '
        f"limit {result['threshold']:.2f}</span></div>"
    )


def _style(figure: go.Figure, x: str, y: str, height: int = 280) -> go.Figure:
    axis = {"gridcolor": LINES, "zeroline": False, "tickfont": {"color": MUTED}}
    figure.update_layout(
        height=height,
        margin={"l": 8, "r": 8, "t": 28, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT, "size": 13},
        legend={"orientation": "h", "y": 1.15, "x": 0},
        xaxis={**axis, "title": x, "showgrid": False},
        yaxis={**axis, "title": y},
        hoverlabel={"bgcolor": "#1e2124", "font": {"color": TEXT}},
        bargap=0.3,
        barcornerradius=4,
    )
    return figure


def reject_rate(history: pd.DataFrame, window: int = 20) -> go.Figure:
    """Show the share of rejected parts among the last ``window``, oldest part on the left."""
    # The share of the first one or two parts would only be noise, so the line starts at the fifth.
    share = history["rejected"].astype(float).rolling(window, min_periods=5).mean() * 100
    numbers = np.arange(1, len(history) + 1)
    figure = go.Figure(
        go.Scatter(
            x=numbers,
            y=share,
            mode="lines",
            line={"color": SERIES[0], "width": 2},
            customdata=history["local_time"].dt.strftime("%d %b, %H:%M:%S"),
            hovertemplate="Part %{x}, %{customdata}<br>%{y:.0f}% rejected<extra></extra>",
        )
    )
    figure.update_yaxes(range=[0, 102], ticksuffix="%")
    return _style(figure, "Part, in order of inspection", f"Rejected, last {window} parts")


def score_distribution(history: pd.DataFrame) -> go.Figure:
    """Show how far scores are from the limit. Every category has its own limit, so divide by it."""
    figure = go.Figure(
        go.Histogram(
            x=history["score"] / history["threshold"],
            xbins={"start": 0, "size": 0.05},  # so that the limit falls between two bars
            autobinx=False,
            marker={"color": SERIES[0], "line": {"color": SURFACE, "width": 2}},
            hovertemplate="Score %{x} of the limit<br>%{y} parts<extra></extra>",
        )
    )
    figure.add_vline(x=1, line={"color": MUTED, "dash": "dash"})
    figure.add_annotation(
        x=1, y=1.08, yref="paper", text="limit: rejected from here →", xanchor="left",
        showarrow=False, font={"color": MUTED},
    )  # fmt: skip
    return _style(figure, "Score divided by the limit", "Parts").update_layout(bargap=0)


def latency(history: pd.DataFrame) -> go.Figure:
    """Show the time per inspection."""
    figure = go.Figure(
        go.Scatter(
            x=np.arange(1, len(history) + 1),
            y=history["latency_ms"],
            mode="lines",
            line={"color": SERIES[0], "width": 2},
            hovertemplate="Part %{x}<br>%{y:.0f} ms<extra></extra>",
        )
    )
    figure.update_yaxes(rangemode="tozero", ticksuffix=" ms")
    return _style(figure, "Part, in order of inspection", "Time")


def unseen_types(table: pd.DataFrame) -> go.Figure:
    """Compare defects of known and of unseen types. One group of bars per model."""
    figure = go.Figure()
    for colour, column in zip(SERIES, ("Type known", "Type never seen"), strict=False):
        figure.add_bar(
            x=table["Model"],
            y=table[column],
            name=column,
            marker={"color": colour},
            text=[f"{value:.0f}%" for value in table[column]],
            textposition="outside",
            hovertemplate="%{x}<br>%{y:.1f}% caught<extra>" + column + "</extra>",
        )
    figure.update_yaxes(range=[0, 112], ticksuffix="%", tickvals=[0, 25, 50, 75, 100])
    figure.update_layout(barmode="group", bargroupgap=0.05)
    return _style(figure, "", "Defects caught", height=340)


def time_per_step(table: pd.DataFrame) -> go.Figure:
    """Show which step takes how long. One bar per runtime."""
    figure = go.Figure()
    for colour, step in zip(SERIES, table.columns, strict=True):
        figure.add_bar(
            y=table.index,
            x=table[step],
            name=step,
            orientation="h",
            marker={"color": colour, "line": {"color": SURFACE, "width": 2}},
            hovertemplate="%{y}<br>" + step + ": %{x:.1f} ms<extra></extra>",
        )
    figure.update_layout(barmode="stack", legend_traceorder="normal")
    figure = _style(figure, "Typical time per image (ms)", "", height=260)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure.update_xaxes(showgrid=True).update_layout(barcornerradius=0)
