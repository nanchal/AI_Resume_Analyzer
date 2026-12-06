"""Presentation helpers: CSS, HTML components and Plotly charts."""
from __future__ import annotations

from html import escape

import plotly.graph_objects as go
import streamlit as st

ACCENT, GREEN, AMBER, RED, MUTED = "#7C83FF", "#34D399", "#FBBF24", "#F87171", "#8B93A7"

CSS = """
<style>
.block-container{padding-top:2.2rem;max-width:1180px}
#MainMenu,footer{visibility:hidden}
.hero{padding:1.6rem 1.8rem;border-radius:18px;margin-bottom:1.2rem;
  background:radial-gradient(1200px 300px at 0% 0%,rgba(124,131,255,.25),transparent 60%),
  linear-gradient(135deg,#171C2B,#10131C);border:1px solid #262C3F}
.hero h1{margin:0;font-size:2.1rem;font-weight:800;letter-spacing:-.02em}
.hero p{margin:.35rem 0 0;color:#A8B0C5;font-size:1.02rem}
.pill{display:inline-block;padding:.18rem .7rem;margin:.15rem .25rem .15rem 0;border-radius:999px;
  font-size:.82rem;font-weight:550;border:1px solid transparent;white-space:nowrap}
.pill.ok{background:rgba(52,211,153,.12);color:#34D399;border-color:rgba(52,211,153,.35)}
.pill.warn{background:rgba(251,191,36,.12);color:#FBBF24;border-color:rgba(251,191,36,.35)}
.pill.bad{background:rgba(248,113,113,.12);color:#F87171;border-color:rgba(248,113,113,.35)}
.pill.info{background:rgba(124,131,255,.14);color:#AEB3FF;border-color:rgba(124,131,255,.35)}
.pill.neutral{background:#1B2132;color:#C5CBDD;border-color:#2B3350}
.card{background:#141926;border:1px solid #232A3D;border-radius:14px;padding:1rem 1.2rem;margin-bottom:.8rem}
.card h4{margin:0 0 .35rem;font-size:1.02rem}
.card .sub{color:#8B93A7;font-size:.86rem}
.sug{border-left:4px solid #7C83FF}
.sug.high{border-left-color:#F87171}.sug.medium{border-left-color:#FBBF24}.sug.low{border-left-color:#34D399}
.sug .cat{font-size:.74rem;text-transform:uppercase;letter-spacing:.07em;color:#8B93A7}
.sug .body{color:#D6DAE6;margin:.25rem 0 0;line-height:1.5}
.rw{margin-top:.6rem;display:grid;grid-template-columns:1fr 1fr;gap:.6rem}
.rw div{padding:.55rem .75rem;border-radius:10px;font-size:.9rem;line-height:1.45}
.rw .b{background:rgba(248,113,113,.08);border:1px solid rgba(248,113,113,.25)}
.rw .a{background:rgba(52,211,153,.08);border:1px solid rgba(52,211,153,.25)}
.rw small{display:block;text-transform:uppercase;letter-spacing:.07em;opacity:.7;font-size:.68rem;margin-bottom:.15rem}
.kpi{background:#141926;border:1px solid #232A3D;border-radius:14px;padding:.9rem 1.1rem;text-align:left}
.kpi .v{font-size:1.7rem;font-weight:800;line-height:1.1}.kpi .l{color:#8B93A7;font-size:.82rem;margin-top:.2rem}
.cov-strong{color:#34D399}.cov-partial{color:#FBBF24}.cov-none{color:#F87171}
.sec{font-size:1.25rem;font-weight:700;margin:1.4rem 0 .6rem}
.stButton>button[kind="primary"]{background:linear-gradient(135deg,#7C83FF,#5B63F0);border:0;font-weight:700;
  padding:.65rem 1rem;border-radius:12px}
.stButton>button[kind="primary"]:hover{filter:brightness(1.1)}
.stTabs [data-baseweb="tab"]{font-weight:600}
.feedback{font-size:1.02rem;line-height:1.6;color:#DDE1EE}
@media(max-width:700px){.rw{grid-template-columns:1fr}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def pills(items, kind: str = "neutral", empty: str = "None") -> str:
    if not items:
        return f'<span class="sub" style="color:{MUTED}">{escape(empty)}</span>'
    return "".join(f'<span class="pill {kind}">{escape(str(i))}</span>' for i in items)


def card(title: str, body_html: str, sub: str = "") -> None:
    s = f'<div class="sub">{escape(sub)}</div>' if sub else ""
    st.markdown(f'<div class="card"><h4>{escape(title)}</h4>{s}{body_html}</div>', unsafe_allow_html=True)


def kpi(value: str, label: str, color: str = "#E6E9F0") -> str:
    return f'<div class="kpi"><div class="v" style="color:{color}">{escape(value)}</div><div class="l">{escape(label)}</div></div>'


def suggestion_card(s: dict) -> None:
    rw = ""
    if s.get("original") and s.get("rewrite"):
        rw = (f'<div class="rw"><div class="b"><small>Before</small>{escape(s["original"])}</div>'
              f'<div class="a"><small>After</small>{escape(s["rewrite"])}</div></div>')
    badge = {"high": "bad", "medium": "warn", "low": "ok"}[s["priority"]]
    st.markdown(
        f'<div class="card sug {s["priority"]}"><div class="cat">{escape(s["category"])} '
        f'<span class="pill {badge}" style="margin-left:.4rem">{s["priority"]} priority</span></div>'
        f'<h4 style="margin-top:.2rem">{escape(s["title"])}</h4><div class="body">{escape(s["detail"])}</div>{rw}</div>',
        unsafe_allow_html=True)


def gauge(score: float, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"suffix": "%", "font": {"size": 54, "color": "#E6E9F0"}, "valueformat": ".0f"},
        gauge={"axis": {"range": [0, 100], "tickcolor": "#3A4260", "tickwidth": 1}, "bar": {"color": color, "thickness": .28},
               "bgcolor": "#1B2132", "borderwidth": 0,
               "steps": [{"range": [0, 45], "color": "rgba(248,113,113,.12)"}, {"range": [45, 65], "color": "rgba(251,191,36,.12)"},
                         {"range": [65, 80], "color": "rgba(124,131,255,.12)"}, {"range": [80, 100], "color": "rgba(52,211,153,.12)"}]}))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=20, b=0), paper_bgcolor="rgba(0,0,0,0)", font={"color": "#C5CBDD"})
    return fig


def breakdown_chart(breakdown: list[dict]) -> go.Figure:
    rows = [b for b in breakdown if b["applicable"]][::-1]
    labels = [b["label"] for b in rows]
    fig = go.Figure()
    fig.add_bar(y=labels, x=[b["weight"] for b in rows], orientation="h", marker_color="#222A40", name="Possible",
                hovertemplate="%{y}: max %{x:.0f} pts<extra></extra>")
    fig.add_bar(y=labels, x=[b["points"] for b in rows], orientation="h", name="Earned",
                marker_color=[GREEN if b["ratio"] >= .75 else AMBER if b["ratio"] >= .45 else RED for b in rows],
                text=[f'{b["points"]:.1f}/{b["weight"]:.0f}' for b in rows], textposition="inside", insidetextanchor="start",
                hovertemplate="%{y}: %{x:.1f} pts<extra></extra>")
    fig.update_layout(barmode="overlay", height=60 + 46 * len(rows), margin=dict(l=0, r=10, t=10, b=10), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color": "#C5CBDD"},
                      xaxis={"showgrid": False, "zeroline": False, "visible": False}, yaxis={"showgrid": False})
    return fig


def skills_donut(matched: int, related: int, missing: int) -> go.Figure:
    fig = go.Figure(go.Pie(labels=["Matched", "Related", "Missing"], values=[matched, related, missing], hole=.66,
                           marker={"colors": [GREEN, AMBER, RED], "line": {"color": "#0E1117", "width": 2}},
                           textinfo="value", sort=False))
    fig.update_layout(height=250, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", font={"color": "#C5CBDD"},
                      legend={"orientation": "h", "y": -0.05})
    return fig


def blend_bars(blend: dict) -> str:
    """HTML mini-bars showing how the final score is made of the rule-based and contextual halves."""
    def bar(label, val, w, color):
        return (f'<div style="margin:.35rem 0"><div style="display:flex;justify-content:space-between;font-size:.85rem">'
                f'<span>{escape(label)}</span><span style="color:#8B93A7">{val:.0f}/100 &times; {w:.0%}</span></div>'
                f'<div style="height:8px;background:#1B2132;border-radius:6px"><div style="width:{val:.0f}%;height:8px;'
                f'background:{color};border-radius:6px"></div></div></div>')
    out = bar("Rule-based match (skills, keywords, experience, education)", blend["rules"], blend["w_rules"], ACCENT)
    if blend["contextual"] is not None:
        out += bar("AI contextual evaluation (evidence-checked)", blend["contextual"], blend["w_contextual"], GREEN)
    else:
        out += '<div class="sub" style="color:#8B93A7;font-size:.82rem">AI contextual analysis not used - score is rule-based only.</div>'
    return out
