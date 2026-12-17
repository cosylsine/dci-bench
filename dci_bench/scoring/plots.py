"""Zero-dependency SVG plotting for DCI-Bench Precision-Recall + Iso-F1 charts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape
from math import ceil, cos, dist, radians, sin
from pathlib import Path
from typing import Any


_PALETTE = ("#2563eb", "#00856b", "#dd7212", "#8654cf", "#ce3867", "#0897b6", "#8c593e")


def _label_position(
    point: tuple[float, float],
    occupied: list[tuple[float, float]],
    labels: list[tuple[float, float]],
    bounds: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Find a nearby free spot for the number without moving the measurement."""
    x, y = point
    left, top, right, bottom = bounds
    for radius in (22, 32, 44, 58, 76):
        # Prefer horizontal and vertical leaders before trying diagonals.
        for degrees in (0, 180, -90, 90, 30, -30, 150, -150, 60, -60, 120, -120):
            angle = radians(degrees)
            pos = x + radius * cos(angle), y + radius * sin(angle)
            if not (left + 12 <= pos[0] <= right - 12 and top + 12 <= pos[1] <= bottom - 12):
                continue
            if any(dist(pos, other) < 25 for other in labels):
                continue
            if all(dist(pos, other) >= 16 for other in occupied):
                return pos
    return point


def render_pr_iso_f1_svg(
    baselines: Sequence[Mapping[str, Any]],
    agents: Sequence[Mapping[str, Any]],
    *,
    title: str = "Precision-Recall Curve with Iso-F1 Contours",
    output_path: str | Path | None = None,
    iso_levels: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
) -> str:
    """Plot baseline PR curves and agent points with a shared, numbered score table.

    Each baseline has a name and a curve of points with k, recall and precision.
    Agents have a name, recall and precision. Optional f1 values are query means,
    distinct from the harmonic mean of the plotted coordinates.
    """
    curves = [
        (str(entry["name"]), sorted(entry["curve"], key=lambda pt: int(pt["k"])))
        for entry in baselines
        if entry.get("curve")
    ]
    points = [pt for _, curve in curves for pt in curve] + list(agents)
    # Keep the 0.8 contour in view and use the full axis for higher precisions.
    peak = max((float(pt["precision"]) for pt in points), default=0.0)
    max_p = 1.0 if peak > 0.8 or max(iso_levels, default=0) > 0.8 else 0.8
    left, top, right = 72, 94, 784
    row_height = 30
    bottom = top + max(530, row_height * (len(curves) + len(agents)) + 78)
    table_x = right + 34
    longest_name = max((len(str(item["name"])) for item in [*baselines, *agents]), default=0)
    name_width = max(320, 8 * longest_name)
    width = table_x + 42 + name_width + 264
    columns = (width - 205, width - 110, width - 30)
    height = bottom + 68

    def to_xy(recall: float, precision: float) -> tuple[float, float]:
        recall = max(0.0, min(1.0, float(recall)))
        precision = max(0.0, min(1.0, float(precision)))
        return left + recall * (right - left), bottom - precision / max_p * (bottom - top)

    endpoints = {(int(curve[0]["k"]), int(curve[-1]["k"])) for _, curve in curves}
    first, last = "first k", "last k"
    if len(endpoints) == 1:
        start_k, end_k = endpoints.pop()
        first, last = f"k = {start_k}", f"k = {end_k}"

    guide = []
    if agents:
        guide.append("Numbered dots show agents.")
    if curves:
        guide.append(f"Baseline curves run from {first} (circle) to {last} (square).")

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'font-family="system-ui, sans-serif" font-size="14" fill="#172e48">',
        f"<title>{escape(title)}</title>",
        "<style>"
        "text { font-variant-numeric: tabular-nums }"
        ".series:nth-child(even) .row { fill: #f4f7fa }"
        ".series:hover .row { fill: #dcecff }"
        ".series:hover .badge { fill: #b34010 }"
        ".series:hover .trace { stroke-width: 4 }"
        ".series:hover .marker { stroke: #101c30; stroke-width: 2 }"
        "</style>",
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="35" font-size="23" font-weight="700">{escape(title)}</text>',
        f'<text x="{left}" y="64" fill="#51647a">{" ".join(guide)}</text>',
        f'<rect x="{left}" y="{top}" width="{right - left}" height="{bottom - top}" fill="#f8fafc"/>',
    ]
    for tick in range(11):
        x = left + tick / 10 * (right - left)
        lines.append(f'<path d="M{x:.1f} {top} V{bottom}" stroke="#dfe6ed"/>')
        lines.append(f'<text x="{x:.1f}" y="{bottom + 23}" text-anchor="middle">{tick * 10}%</text>')
        if tick / 10 <= max_p:
            y = bottom - tick / 10 / max_p * (bottom - top)
            lines.append(f'<path d="M{left} {y:.1f} H{right}" stroke="#dfe6ed"/>')
            lines.append(f'<text x="{left - 10}" y="{y + 5:.1f}" text-anchor="end">{tick * 10}%</text>')
    lines.extend(
        [
            f'<text x="{(left + right) / 2}" y="{bottom + 51}" text-anchor="middle" font-weight="600">Recall</text>',
            f'<text transform="translate(18 {(top + bottom) / 2}) rotate(-90)" text-anchor="middle" font-weight="600">Precision</text>',
        ]
    )

    # Solve P = F1 * R / (2R - F1), starting where the contour enters the plot.
    for level in iso_levels:
        if not 0 < level < 2 * max_p / (1 + max_p):
            continue
        start = level * max_p / (2 * max_p - level)
        contour = []
        for i in range(101):
            r = start + (1 - start) * i / 100
            x, y = to_xy(r, level * r / (2 * r - level))
            contour.append(f"{x:.1f},{y:.1f}")
        lines.append(
            f'<polyline points="{" ".join(contour)}" fill="none" stroke="#97a7ba" stroke-width="1.3" stroke-dasharray="5 5"/>'
        )
        lines.append(
            f'<text x="{right - 7}" y="{y + 16:.1f}" text-anchor="end" font-size="13" fill="#61758b">F1={level:.1f}</text>'
        )

    def table_heading(y: int, label: str) -> None:
        lines.append(f'<g font-weight="600"><text x="{table_x}" y="{y}">{label}</text>')
        for x, column in zip(columns, ("Recall", "Precision", "F1")):
            lines.append(f'<text x="{x}" y="{y}" text-anchor="end">{column}</text>')
        lines.append(f'<path d="M{table_x} {y + 10} H{width - 24}" stroke="#b9c6d6"/></g>')

    def table_row(y: int, name: str, pt: Mapping[str, Any]) -> None:
        lines.append(
            f'<rect class="row" x="{table_x}" y="{y - 15}" width="{width - table_x - 24}" height="{row_height}" fill="white"/>'
        )
        lines.append(f'<text x="{table_x + 42}" y="{y + 5}">{escape(name)}</text>')
        for x, key in zip(columns, ("recall", "precision", "f1")):
            value = f"{pt[key]:.2%}" if key in pt else "—"
            lines.append(f'<text x="{x}" y="{y + 5}" text-anchor="end">{value}</text>')

    def number(x: float, y: float, index: int) -> str:
        return (
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" class="badge" fill="#193755" stroke="white" stroke-width="1.5"/>'
            f'<text x="{x:.1f}" y="{y + 4.5:.1f}" text-anchor="middle" fill="white" font-size="12" font-weight="700">{index}</text>'
        )

    agent_points = [to_xy(pt["recall"], pt["precision"]) for pt in agents]
    occupied = agent_points.copy()
    lines.append("<g>")
    row_y = top + 6
    if curves:
        table_heading(row_y, f"Baselines at {last}")
    for i, (name, curve) in enumerate(curves):
        row_y += row_height
        color = _PALETTE[i % len(_PALETTE)]
        coords = [to_xy(pt["recall"], pt["precision"]) for pt in curve]
        # Sample every 10 px so labels also avoid lines between cutoffs.
        occupied.extend(coords)
        for (x1, y1), (x2, y2) in zip(coords, coords[1:]):
            steps = ceil(dist((x1, y1), (x2, y2)) / 10)
            for step in range(1, steps):
                t = step / steps
                occupied.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
        coords_attr = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        lines.append('<g class="series">')
        table_row(row_y, name, curve[-1])
        lines.append(f'<path d="M{table_x + 4} {row_y} h28" stroke="{color}" stroke-width="3"/>')
        lines.append(
            f'<polyline class="trace" points="{coords_attr}" fill="none" stroke="{color}" stroke-width="2.5"/>'
        )
        for j, (pt, (x, y)) in enumerate(zip(curve, coords)):
            tooltip = f"{escape(name)} k={pt['k']}: P={pt['precision']:.2%}, R={pt['recall']:.2%}"
            style = f'fill="{color}" stroke="white"'
            if j == len(curve) - 1:
                lines.append(
                    f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" {style}>'
                    f"<title>{tooltip}</title></rect>"
                )
            else:
                radius = 5 if j == 0 else 3
                lines.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" {style}><title>{tooltip}</title></circle>'
                )
        lines.append("</g>")

    if agents:
        if curves:
            row_y += 54
        table_heading(row_y, "Agents")
    labels: list[tuple[float, float]] = []
    for index, (entry, point) in enumerate(zip(agents, agent_points), start=1):
        row_y += row_height
        name = str(entry["name"])
        x, y = point
        lx, ly = _label_position(point, occupied, labels, (left, top, right, bottom))
        labels.append((lx, ly))
        lines.append('<g class="series">')
        table_row(row_y, name, entry)
        lines.append(number(table_x + 18, row_y, index))
        lines.append(f'<path d="M{x:.1f} {y:.1f} L{lx:.1f} {ly:.1f}" stroke="#193755" stroke-width="1.5"/>')
        lines.append(number(lx, ly, index))
        lines.append(
            f'<circle class="marker" cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#193755" stroke="white" stroke-width="1.5">'
            f"<title>{escape(name)}: P={entry['precision']:.2%}, R={entry['recall']:.2%}</title></circle></g>"
        )

    lines.append("</g>")
    lines.append(
        f'<text x="{table_x}" y="{bottom + 33}" fill="#51647a">Iso-F1 lines use the plotted means. The table averages per-query F1.</text>'
    )
    lines.append("</svg>")
    svg = "\n".join(lines) + "\n"
    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(svg, encoding="utf-8")
    return svg
