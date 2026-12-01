from html import escape
import streamlit as st


def pipeline(labels: list[str], *, title: str) -> None:
    """Render a responsive source-described sequence; labels come from model metadata."""
    gap, box_w, box_h = 18, 168, 70
    width = len(labels) * box_w + max(0, len(labels)-1) * gap
    elements=[]
    for i,label in enumerate(labels):
        x=i*(box_w+gap)
        elements.append(f'<rect x="{x}" y="20" width="{box_w}" height="{box_h}" rx="12" fill="#142238" stroke="#3b5476" stroke-width="2"/>')
        elements.append(f'<text x="{x+box_w/2}" y="58" text-anchor="middle" fill="#e5eef9" font-family="Arial,sans-serif" font-size="14">{escape(label)}</text>')
        if i<len(labels)-1:
            ax=x+box_w+3;ay=55
            elements.append(f'<path d="M {ax} {ay} L {ax+gap-7} {ay} M {ax+gap-13} {ay-5} L {ax+gap-7} {ay} L {ax+gap-13} {ay+5}" stroke="#5eead4" stroke-width="2" fill="none"/>')
    svg=f'<svg viewBox="0 0 {width} 110" role="img" aria-label="{escape(title)}" style="width:100%;height:auto"><title>{escape(title)}</title>{"".join(elements)}</svg>'
    st.markdown(f'<div class="lab-card" style="overflow-x:auto"><div class="lab-muted">{escape(title)}</div>{svg}</div>',unsafe_allow_html=True)
