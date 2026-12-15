"""Pure functions that build the HTML/SVG pieces of the dashboard (no Streamlit calls, easy to test)."""

from __future__ import annotations

import html
import io
import math
import re
import struct
import wave
from typing import Mapping, Optional, Sequence, Tuple

LEVEL_COLORS = {"normal": "#22c55e", "warning": "#f59e0b", "danger": "#f97316", "crash": "#ef4444"}
LEVEL_ICONS = {"normal": "✅", "warning": "⚠️", "danger": "🚨", "crash": "💥"}
SOURCE_CLASS = {"trained_model": "src-real", "linear_fallback": "src-fallback", "scenario_script": "src-sim"}
ARC_RADIUS = 90
ARC_LENGTH = math.pi * ARC_RADIUS


def compact(markup: str) -> str:
    """Streamlit's markdown turns indented or blank-line-separated HTML into code blocks: flatten it."""
    return re.sub(r"\s*\n\s*", " ", markup).strip()


def _e(value: object) -> str:
    return html.escape(str(value))


def _direction(rtl: bool) -> str:
    return 'dir="rtl"' if rtl else 'dir="ltr"'


# --------------------------------------------------------------------------- header / status
def hero_html(title: str, tagline: str, rtl: bool) -> str:
    return compact(f"""
    <div class="rg-hero" {_direction(rtl)}>
      <div class="rg-hero-logo">🛡️</div>
      <div><div class="rg-hero-title">{_e(title)}</div><div class="rg-hero-tagline">{_e(tagline)}</div></div>
    </div>""")


def status_pill_html(name: str, loaded: bool, message: str, loaded_text: str, not_loaded_text: str) -> str:
    css = "pill-ok" if loaded else "pill-off"
    state = loaded_text if loaded else not_loaded_text
    return compact(f"""
    <div class="rg-status {css}" title="{_e(message)}">
      <span class="dot"></span><b>{_e(name)}</b><span class="state">{_e(state)}</span>
    </div>""")


# --------------------------------------------------------------------------- decision card
def risk_gauge_html(score: float, level: str, level_label: str, out_of_text: str,
                    warning_threshold: float, danger_threshold: float) -> str:
    color = LEVEL_COLORS[level]
    filled = ARC_LENGTH * max(0.0, min(score, 100.0)) / 100.0
    arc = f"M{110 - ARC_RADIUS} 115 A{ARC_RADIUS} {ARC_RADIUS} 0 0 1 {110 + ARC_RADIUS} 115"
    notches = ""
    for threshold in (warning_threshold, danger_threshold):
        theta = math.pi * (1 - threshold / 100.0)
        x1, y1 = 110 + (ARC_RADIUS - 14) * math.cos(theta), 115 - (ARC_RADIUS - 14) * math.sin(theta)
        x2, y2 = 110 + (ARC_RADIUS + 10) * math.cos(theta), 115 - (ARC_RADIUS + 10) * math.sin(theta)
        notches += f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="rgba(255,255,255,.55)" stroke-width="1.5"/>'
    pulse = " rg-pulse" if level == "crash" else ""
    return compact(f"""
    <div class="rg-gauge-wrap{pulse}">
      <svg viewBox="0 0 220 140" class="rg-gauge" role="img" aria-label="risk score {score:.0f}">
        <path d="{arc}" fill="none" stroke="rgba(255,255,255,.09)" stroke-width="16" stroke-linecap="round"/>
        <path d="{arc}" fill="none" stroke="{color}" stroke-width="16" stroke-linecap="round"
              stroke-dasharray="{filled:.1f} {ARC_LENGTH + 5:.1f}" style="filter:drop-shadow(0 0 8px {color}88)"/>
        {notches}
        <text x="110" y="100" text-anchor="middle" class="rg-gauge-number" fill="{color}">{score:.1f}</text>
        <text x="110" y="124" text-anchor="middle" class="rg-gauge-sub">{_e(out_of_text)}</text>
      </svg>
      <div class="rg-level-pill" style="background:{color}22;color:{color};border-color:{color}66">
        {LEVEL_ICONS[level]} {_e(level_label)}
      </div>
    </div>""")


def driver_alert_html(level: str, title: str, message: str, rtl: bool) -> str:
    color = LEVEL_COLORS[level]
    return compact(f"""
    <div class="rg-alert" {_direction(rtl)} style="border-color:{color}66;background:linear-gradient(90deg,{color}1f,transparent)">
      <div class="rg-alert-icon" style="color:{color}">{LEVEL_ICONS[level]}</div>
      <div><div class="rg-alert-title" style="color:{color}">{_e(title)}</div><div class="rg-alert-text">{_e(message)}</div></div>
    </div>""")


def signal_card_html(title: str, value: str, caption: str, source_key: str, source_label: str, rtl: bool,
                     dimmed: bool = False) -> str:
    dim = " rg-dim" if dimmed else ""
    badge = f'<div class="rg-source {SOURCE_CLASS.get(source_key, "src-sim")}">{_e(source_label)}</div>' if source_label else ""
    return compact(f"""
    <div class="rg-signal{dim}" {_direction(rtl)}>
      <div class="rg-signal-title">{_e(title)}</div>
      <div class="rg-signal-value">{_e(value)}</div>
      <div class="rg-signal-caption">{_e(caption)}</div>
      {badge}
    </div>""")


def contribution_bars_html(rows: Sequence[Tuple[str, float, bool]], unavailable_text: str, rtl: bool) -> str:
    """rows: (label, score_points, available)."""
    largest = max([points for _, points, ok in rows if ok] + [1.0])
    items = ""
    for label, points, available in rows:
        if not available:
            items += (f'<div class="rg-bar-row rg-dim"><div class="rg-bar-label">{_e(label)}</div>'
                      f'<div class="rg-bar-track"></div><div class="rg-bar-value">{_e(unavailable_text)}</div></div>')
            continue
        width = max(2.0, 100.0 * points / largest) if points > 0.05 else 0.0
        items += (f'<div class="rg-bar-row"><div class="rg-bar-label">{_e(label)}</div>'
                  f'<div class="rg-bar-track"><div class="rg-bar-fill" style="width:{width:.0f}%"></div></div>'
                  f'<div class="rg-bar-value">+{points:.0f}</div></div>')
    return f'<div class="rg-bars" {_direction(rtl)}>{items}</div>'


def explanation_html(lines: Sequence[str], rtl: bool) -> str:
    items = "".join(f"<li>{_e(line)}</li>" for line in lines)
    return f'<ul class="rg-explain" {_direction(rtl)}>{items}</ul>'


# --------------------------------------------------------------------------- timeline
def timeline_svg(scores: Sequence[float], levels: Sequence[str], offsets: Sequence[int], current_index: int,
                 confirm_index: Optional[int], warning_threshold: float, danger_threshold: float,
                 seconds_suffix: str = "s") -> str:
    width, height, left, right, top, bottom = 920, 200, 40, 16, 14, 30
    plot_w, plot_h = width - left - right, height - top - bottom
    span = max(max(offsets), 1)

    def x_of(i: int) -> float:
        return left + plot_w * (offsets[i] / span if len(offsets) > 1 else 0.5)

    def y_of(score: float) -> float:
        return top + plot_h * (1 - max(0.0, min(score, 100.0)) / 100.0)

    grid = ""
    for value, color, name in ((warning_threshold, LEVEL_COLORS["warning"], "warning"), (danger_threshold, LEVEL_COLORS["danger"], "danger")):
        y = y_of(value)
        grid += (f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="{color}" stroke-opacity=".55" stroke-dasharray="4 4"/>'
                 f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" class="rg-axis" fill="{color}">{value:.0f}</text>')
    grid += (f'<text x="{left - 6}" y="{y_of(0) + 4:.1f}" text-anchor="end" class="rg-axis">0</text>'
             f'<text x="{left - 6}" y="{y_of(100) + 4:.1f}" text-anchor="end" class="rg-axis">100</text>')

    points = " ".join(f"{x_of(i):.1f},{y_of(s):.1f}" for i, s in enumerate(scores))
    done = " ".join(f"{x_of(i):.1f},{y_of(s):.1f}" for i, s in enumerate(scores[: current_index + 1]))
    dots = ""
    for i, (score, level) in enumerate(zip(scores, levels)):
        opacity = 1.0 if i <= current_index else 0.28
        radius = 6 if i == current_index else 3.5
        dots += f'<circle cx="{x_of(i):.1f}" cy="{y_of(score):.1f}" r="{radius}" fill="{LEVEL_COLORS[level]}" fill-opacity="{opacity}" stroke="#0b1220" stroke-width="1.5"/>'
    labels = "".join(
        f'<text x="{x_of(i):.1f}" y="{height - 10}" text-anchor="middle" class="rg-axis">{offsets[i]}{_e(seconds_suffix)}</text>'
        for i in range(len(offsets)) if len(offsets) <= 10 or i % 2 == 0)
    confirm = ""
    if confirm_index is not None:
        cx = x_of(confirm_index)
        confirm = (f'<line x1="{cx:.1f}" y1="{top}" x2="{cx:.1f}" y2="{top + plot_h}" stroke="{LEVEL_COLORS["crash"]}" stroke-width="1.5" stroke-opacity="{1 if confirm_index <= current_index else .3}"/>'
                   f'<text x="{cx:.1f}" y="{top - 3}" text-anchor="middle" class="rg-axis" fill="{LEVEL_COLORS["crash"]}">✖</text>')
    return compact(f"""
    <svg viewBox="0 0 {width} {height}" class="rg-timeline" role="img" aria-label="risk score over time">
      {grid}
      <polyline points="{points}" fill="none" stroke="rgba(255,255,255,.18)" stroke-width="2"/>
      <polyline points="{done}" fill="none" stroke="#7dd3fc" stroke-width="2.5"/>
      {confirm}{dots}{labels}
    </svg>""")


# --------------------------------------------------------------------------- report / notification
def report_card_html(text: str, fields: Mapping[str, str], rtl: bool) -> str:
    chips = "".join(f'<span class="rg-chip"><b>{_e(k)}</b> {_e(v)}</span>' for k, v in fields.items()
                    if k in ("road", "time", "severity", "risk_score", "weather", "vehicle_id"))
    return compact(f"""
    <div class="rg-report" {_direction(rtl)}>
      <div class="rg-report-text">{_e(text)}</div>
      <div class="rg-chips">{chips}</div>
    </div>""")


def email_preview_html(recipients: Sequence[str], subject: str, body: str, status: str, note: str, rtl: bool) -> str:
    """The e-mail itself is shown left-to-right; each paragraph picks its own direction (Arabic or English)."""
    paragraphs = "".join(f'<p dir="auto">{_e(part).replace(chr(10), "<br>")}</p>' for part in body.split("\n\n") if part.strip())
    return compact(f"""
    <div class="rg-mail" dir="ltr">
      <div class="rg-mail-head">
        <div><span class="k">To</span> {_e(', '.join(recipients))}</div>
        <div><span class="k">Subject</span> {_e(subject)}</div>
        <span class="rg-mail-status">{_e(status)}</span>
      </div>
      <div class="rg-mail-body">{paragraphs}</div>
      <div class="rg-mail-note" {_direction(rtl)}>{_e(note)}</div>
    </div>""")


# --------------------------------------------------------------------------- small charts for "try the models"
def probability_bars_html(items: Sequence[Tuple[str, float]], highlight_index: Optional[int], rtl: bool) -> str:
    rows = ""
    for i, (label, value) in enumerate(items):
        strong = " strong" if i == highlight_index else ""
        rows += (f'<div class="rg-bar-row{strong}"><div class="rg-bar-label">{_e(label)}</div>'
                 f'<div class="rg-bar-track"><div class="rg-bar-fill" style="width:{value * 100:.0f}%"></div></div>'
                 f'<div class="rg-bar-value">{value * 100:.0f}%</div></div>')
    return f'<div class="rg-bars" {_direction(rtl)}>{rows}</div>'


def sweep_chart_svg(x_labels: Sequence[str], values: Sequence[float], current_index: Optional[int]) -> str:
    width, height, pad_l, pad_r, top, bottom = 300, 120, 30, 10, 12, 24
    plot_w, plot_h = width - pad_l - pad_r, height - top - bottom
    n = len(values)

    def x_of(i: int) -> float:
        return pad_l + plot_w * (i / (n - 1) if n > 1 else 0.5)

    def y_of(v: float) -> float:
        return top + plot_h * (1 - max(0.0, min(v, 1.0)))

    line = " ".join(f"{x_of(i):.1f},{y_of(v):.1f}" for i, v in enumerate(values))
    dots = "".join(
        f'<circle cx="{x_of(i):.1f}" cy="{y_of(v):.1f}" r="{5 if i == current_index else 3}" '
        f'fill="{"#7dd3fc" if i == current_index else "rgba(255,255,255,.55)"}"/>' for i, v in enumerate(values))
    ticks = "".join(f'<text x="{x_of(i):.1f}" y="{height - 8}" text-anchor="middle" class="rg-axis">{_e(label)}</text>'
                    for i, label in enumerate(x_labels))
    axis = (f'<text x="{pad_l - 5}" y="{y_of(0) + 4:.0f}" text-anchor="end" class="rg-axis">0</text>'
            f'<text x="{pad_l - 5}" y="{y_of(1) + 4:.0f}" text-anchor="end" class="rg-axis">1</text>')
    return compact(f'<svg viewBox="0 0 {width} {height}" class="rg-sweep"><polyline points="{line}" fill="none" stroke="#38bdf8" stroke-width="2"/>{dots}{ticks}{axis}</svg>')


def mini_gauge_bar_html(value: float, label: str, caption: str, rtl: bool) -> str:
    color = "#22c55e" if value < 0.27 else "#f59e0b" if value < 0.41 else "#ef4444"
    return compact(f"""
    <div class="rg-mini" {_direction(rtl)}>
      <div class="rg-mini-top"><span>{_e(label)}</span><b style="color:{color}">{value:.2f}</b></div>
      <div class="rg-bar-track"><div class="rg-bar-fill" style="width:{value * 100:.0f}%;background:{color}"></div></div>
      <div class="rg-signal-caption">{_e(caption)}</div>
    </div>""")


def inline_markdown(text: str) -> str:
    """Converts **bold** and `code` inside plain text to HTML (for text placed in custom HTML cards)."""
    safe = html.escape(text)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", safe)


def measurement_chips_html(items: Sequence[Tuple[str, str]], rtl: bool) -> str:
    chips = "".join(f'<span class="chip">{_e(label)}<b>{_e(value)}</b></span>' for label, value in items)
    return f'<div class="rg-measure" {_direction(rtl)}>{chips}</div>'


def make_alert_beep_wav(urgent: bool) -> bytes:
    """A short warning tone (two beeps for danger, three faster ones for a crash) as WAV bytes."""
    rate, frequency = 22050, 988 if urgent else 784
    beeps = 3 if urgent else 2
    samples = []
    for beep in range(beeps):
        for n in range(int(rate * 0.16)):
            envelope = min(1.0, n / 200, (int(rate * 0.16) - n) / 200)
            samples.append(int(14000 * envelope * math.sin(2 * math.pi * frequency * n / rate)))
        samples.extend([0] * int(rate * 0.08))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1); handle.setsampwidth(2); handle.setframerate(rate)
        handle.writeframes(b"".join(struct.pack("<h", v) for v in samples))
    return buffer.getvalue()


def presentation_css() -> str:
    """Larger text for the committee screen (injected only when presentation mode is on)."""
    return (".block-container { max-width: 1500px; } .rg-signal-value { font-size: 36px; } .rg-gauge-number { font-size: 50px; }"
            " .rg-signal-title, .rg-bar-row, .rg-explain, .rg-note, .rg-measure .chip { font-size: 17px; }"
            " .rg-alert-text, .rg-report-text { font-size: 19px; } .stMarkdown p, .stMarkdown li { font-size: 18px; }")


def result_card_html(title: str, status_key: str, status_label: str, rows: Sequence[Tuple[str, str]], rtl: bool) -> str:
    """A card for one model in the results tab. rows: (label, text) pairs; **bold** and `code` are supported."""
    css = "res-ok" if status_key == "recorded" else "res-pending"
    body = "".join(f'<div class="rg-res-row"><span class="k">{_e(label)}</span><span>{inline_markdown(text)}</span></div>' for label, text in rows)
    return compact(f"""
    <div class="rg-result" {_direction(rtl)}>
      <div class="rg-result-head"><span class="rg-result-title">{_e(title)}</span><span class="rg-result-status {css}">{_e(status_label)}</span></div>
      {body}
    </div>""")


def architecture_dot(language: str) -> str:
    ar = language == "ar"
    names = {
        "conditions": "ظروف الطريق\\n(طقس، إضاءة، منحنى...)" if ar else "Road conditions\\n(weather, light, curve...)",
        "frames": "إطارات الداشكام" if ar else "Dashcam frames",
        "text": "وصف الحادث (نص)" if ar else "Incident description",
        "ml": "خطر الطريق\\nML" if ar else "Pre-trip risk\\nML",
        "cv": "تصنيف التصادم\\nCV" if ar else "Collision classifier\\nCV",
        "behavior": "سلوك القيادة\\n(قواعد من قياسات)" if ar else "Driving behavior\\n(rules on measurements)",
        "measure": "قياسات المركبة\\n(رادار / OBD / كاميرا المسار)" if ar else "Vehicle measurements\\n(radar / OBD / lane camera)",
        "log": "سجل الأحداث\\n+ تغذية راجعة" if ar else "Incident log\\n+ operator feedback",
        "nlp": "أثر الحادث على المرور\\nNLP" if ar else "Traffic impact\\nNLP",
        "fusion": "Fusion\\nمؤشر خطر 0-100 + تفسير" if ar else "Fusion\\nrisk score 0-100 + explanation",
        "confirm": "تأكيد التصادم\\nعبر عدة إطارات" if ar else "Crash confirmation\\nacross frames",
        "alert": "تنبيه السائق" if ar else "Driver alert",
        "report": "تقرير تلقائي" if ar else "Automatic report",
        "notify": "إشعار الطوارئ والتأمين\\n(محاكاة)" if ar else "Emergency & insurance\\nnotification (simulated)",
    }
    return f"""
    digraph G {{
      rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.55;
      node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#334155", fontcolor="#e2e8f0", fillcolor="#111c33"];
      edge [color="#64748b", arrowsize=0.7];
      conditions [label="{names['conditions']}"]; frames [label="{names['frames']}"]; text [label="{names['text']}"]; measure [label="{names['measure']}"]; log [label="{names['log']}", fillcolor="#1f2937"];
      ml [label="{names['ml']}", fillcolor="#0f3d3e"]; cv [label="{names['cv']}", fillcolor="#0f3d3e"];
      behavior [label="{names['behavior']}", fillcolor="#4a3a12"]; nlp [label="{names['nlp']}", fillcolor="#0f3d3e"];
      fusion [label="{names['fusion']}", fillcolor="#1e3a8a", fontsize=12];
      confirm [label="{names['confirm']}", fillcolor="#3f1d2b"];
      alert [label="{names['alert']}", fillcolor="#3a2a10"]; report [label="{names['report']}", fillcolor="#3a2a10"]; notify [label="{names['notify']}", fillcolor="#3f1d1d"];
      conditions -> ml; frames -> cv; measure -> behavior; text -> nlp;
      ml -> fusion; cv -> fusion; behavior -> fusion; nlp -> fusion; cv -> confirm -> fusion;
      fusion -> alert; fusion -> report -> notify; fusion -> log;
    }}"""
