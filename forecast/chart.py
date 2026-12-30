"""Inline SVG line chart for history and forecast."""
from __future__ import annotations


def line_chart_svg(history: list[float], forecast: list[float], width: int = 680, height: int = 260, title: str = "") -> str:
    if not history and not forecast:
        return ""
    everything = list(history) + list(forecast)
    low, high = min(everything), max(everything)
    if high == low:
        high = low + 1.0
    pad_l, pad_r, pad_t, pad_b = 44, 14, 18, 22
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    total = max(len(everything) - 1, 1)

    def point(index: int, value: float) -> str:
        x = pad_l + plot_w * index / total
        y = pad_t + plot_h * (1 - (value - low) / (high - low))
        return f"{x:.1f},{y:.1f}"

    history_points = " ".join(point(i, v) for i, v in enumerate(history))
    forecast_points = " ".join(point(len(history) + i, v) for i, v in enumerate(forecast))
    if history and forecast:
        forecast_points = point(len(history) - 1, history[-1]) + " " + forecast_points

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{title}">']
    parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#ffffff"/>')
    for i in range(4):
        y = pad_t + plot_h * i / 3
        value = high - (high - low) * i / 3
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{y + 3:.1f}" font-size="10" text-anchor="end" fill="#64748b">{value:.1f}</text>')
    if history_points:
        parts.append(f'<polyline points="{history_points}" fill="none" stroke="#4f46e5" stroke-width="2.5" stroke-linejoin="round"/>')
    if forecast_points:
        parts.append(f'<polyline points="{forecast_points}" fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-dasharray="6 4" stroke-linejoin="round"/>')
    if history and forecast:
        split_x = pad_l + plot_w * (len(history) - 1) / total
        parts.append(f'<line x1="{split_x:.1f}" y1="{pad_t}" x2="{split_x:.1f}" y2="{pad_t + plot_h}" stroke="#94a3b8" stroke-dasharray="3 3"/>')
    parts.append('</svg>')
    return "".join(parts)
