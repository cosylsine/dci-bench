"""Zero-dependency SVG plotting for DCI-Bench Precision-Recall + Iso-F1 charts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path
from typing import Any


_PALETTE = (
    "#2563eb",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#dc2626",
    "#0891b2",
    "#be185d",
    "#4f46e5",
    "#0f766e",
    "#b45309",
    "#334155",
)


def _iso_f1_polyline(f1: float, x0: float, y0: float, width: float, height: float) -> tuple[str, tuple[float, float]] | None:
    """Compute SVG polyline points for F1 = 2PR / (P + R) inside [0, 1]^2."""
    min_r = f1 / (2.0 - f1) + 1e-4
    if min_r >= 1.0:
        return None
    pts: list[tuple[float, float]] = []
    steps = 80
    for i in range(steps + 1):
        r = min_r + (1.0 - min_r) * (i / steps)
        p = (f1 * r) / (2.0 * r - f1)
        if 0.0 <= p <= 1.0:
            sx = x0 + r * width
            sy = y0 + height - p * height
            pts.append((sx, sy))
    if len(pts) < 2:
        return None
    points_attr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return points_attr, pts[-1]


def render_pr_iso_f1_svg(
    baselines: Sequence[Mapping[str, Any]],
    agents: Sequence[Mapping[str, Any]],
    *,
    title: str = "Precision-Recall Curve with Iso-F1 Contours",
    output_path: str | Path | None = None,
    iso_levels: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
) -> str:
    """Render a standalone SVG Precision-Recall chart with Iso-F1 dashed contours.

    Args:
        baselines: Sequence of ``{"name": str, "curve": [{"k": int, "recall": float, "precision": float}, ...]}``.
        agents: Sequence of ``{"name": str, "recall": float, "precision": float, "f1": float (optional)}``.
        title: Chart title.
        output_path: Optional file path to write the SVG text to.
        iso_levels: Background F1 contour levels.
    """
    svg_w, svg_h = 900, 560
    plot_x, plot_y = 80, 62
    plot_w, plot_h = 540, 420
    legend_x = plot_x + plot_w + 26

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" style="font-family: system-ui, -apple-system, sans-serif; background: #ffffff;">',
        f'  <text x="{plot_x + plot_w / 2:.1f}" y="34" text-anchor="middle" font-size="16" font-weight="600" fill="#111827">{escape(title)}</text>',
        f'  <rect x="{plot_x}" y="{plot_y}" width="{plot_w}" height="{plot_h}" fill="#f9fafb" stroke="#d1d5db" stroke-width="1.2"/>',
    ]

    # Grid lines and ticks
    for idx in range(6):
        frac = idx * 0.2
        gx = plot_x + frac * plot_w
        gy = plot_y + plot_h - frac * plot_h
        lines.append(f'  <line x1="{gx:.1f}" y1="{plot_y}" x2="{gx:.1f}" y2="{plot_y + plot_h}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'  <line x1="{plot_x}" y1="{gy:.1f}" x2="{plot_x + plot_w}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'  <text x="{gx:.1f}" y="{plot_y + plot_h + 20}" text-anchor="middle" font-size="11" fill="#4b5563">{frac:.1f}</text>')
        lines.append(f'  <text x="{plot_x - 10}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{frac:.1f}</text>')

    lines.append(f'  <text x="{plot_x + plot_w / 2:.1f}" y="{plot_y + plot_h + 46}" text-anchor="middle" font-size="13" font-weight="500" fill="#1f2937">Recall</text>')
    lines.append(f'  <text x="24" y="{plot_y + plot_h / 2:.1f}" text-anchor="middle" font-size="13" font-weight="500" fill="#1f2937" transform="rotate(-90 24 {plot_y + plot_h / 2:.1f})">Precision</text>')

    # Iso-F1 contours
    for f1 in iso_levels:
        contour = _iso_f1_polyline(float(f1), plot_x, plot_y, plot_w, plot_h)
        if contour is None:
            continue
        pts_attr, (lx, ly) = contour
        lines.append(
            f'  <polyline fill="none" stroke="#9ca3af" stroke-width="1.1" stroke-dasharray="5,4" points="{pts_attr}"/>'
        )
        lines.append(
            f'  <text x="{lx - 4:.1f}" y="{max(plot_y + 12, ly - 5):.1f}" text-anchor="end" font-size="10" fill="#6b7280">F1={f1:.1f}</text>'
        )

    def to_xy(recall: float, precision: float) -> tuple[float, float]:
        r = max(0.0, min(1.0, float(recall)))
        p = max(0.0, min(1.0, float(precision)))
        return plot_x + r * plot_w, plot_y + plot_h - p * plot_h

    legend_items: list[tuple[str, str, str]] = []
    color_idx = 0

    # Baselines: k=1..10 curves
    for entry in baselines:
        color = _PALETTE[color_idx % len(_PALETTE)]
        color_idx += 1
        name = str(entry["name"])
        curve = sorted(entry.get("curve", []), key=lambda pt: int(pt["k"]))
        if not curve:
            continue
        coords = [to_xy(pt["recall"], pt["precision"]) for pt in curve]
        pts_attr = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        lines.append(f'  <polyline fill="none" stroke="{color}" stroke-width="2.2" points="{pts_attr}"/>')
        for pt, (sx, sy) in zip(curve, coords):
            k_val = int(pt["k"])
            radius = 3.5 if k_val in (1, 5, 10) else 2.2
            lines.append(
                f'  <circle cx="{sx:.1f}" cy="{sy:.1f}" r="{radius}" fill="{color}" stroke="#ffffff" stroke-width="0.8">'
                f'<title>{escape(name)} k={k_val}: P={pt["precision"]:.3f}, R={pt["recall"]:.3f}</title></circle>'
            )
            if k_val in (1, 10):
                lines.append(
                    f'  <text x="{sx + 5:.1f}" y="{sy - 5:.1f}" font-size="9" fill="{color}">k={k_val}</text>'
                )
        legend_items.append(("line", color, f"{name} (k=1..10)"))

    # Agents: single scatter points
    for entry in agents:
        color = _PALETTE[color_idx % len(_PALETTE)]
        color_idx += 1
        name = str(entry["name"])
        r_val = float(entry["recall"])
        p_val = float(entry["precision"])
        sx, sy = to_xy(r_val, p_val)
        lines.append(
            f'  <polygon points="{sx:.1f},{sy - 6:.1f} {sx + 6:.1f},{sy:.1f} {sx:.1f},{sy + 6:.1f} {sx - 6:.1f},{sy:.1f}" '
            f'fill="{color}" stroke="#111827" stroke-width="1.0">'
            f'<title>{escape(name)}: P={p_val:.3f}, R={r_val:.3f}</title></polygon>'
        )
        lines.append(
            f'  <text x="{sx + 9:.1f}" y="{sy + 4:.1f}" font-size="11" font-weight="600" fill="{color}">{escape(name)}</text>'
        )
        legend_items.append(("diamond", color, f"{name} (Agent)"))

    # Legend
    ly = plot_y + 10
    lines.append(f'  <text x="{legend_x}" y="{ly}" font-size="12" font-weight="600" fill="#111827">Systems</text>')
    ly += 22
    for kind, color, label in legend_items:
        if kind == "line":
            lines.append(f'  <line x1="{legend_x}" y1="{ly - 4}" x2="{legend_x + 20}" y2="{ly - 4}" stroke="{color}" stroke-width="2.4"/>')
            lines.append(f'  <circle cx="{legend_x + 10}" cy="{ly - 4}" r="3" fill="{color}"/>')
        else:
            cx, cy = legend_x + 10, ly - 4
            lines.append(
                f'  <polygon points="{cx},{cy - 5} {cx + 5},{cy} {cx},{cy + 5} {cx - 5},{cy}" fill="{color}" stroke="#111827" stroke-width="0.9"/>'
            )
        lines.append(f'  <text x="{legend_x + 28}" y="{ly}" font-size="11" fill="#374151">{escape(label)}</text>')
        ly += 22
    lines.append(f'  <line x1="{legend_x}" y1="{ly - 4}" x2="{legend_x + 20}" y2="{ly - 4}" stroke="#9ca3af" stroke-width="1.2" stroke-dasharray="5,4"/>')
    lines.append(f'  <text x="{legend_x + 28}" y="{ly}" font-size="11" fill="#6b7280">Iso-F1 contours</text>')

    lines.append("</svg>")
    svg = "\n".join(lines) + "\n"
    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(svg, encoding="utf-8")
    return svg
