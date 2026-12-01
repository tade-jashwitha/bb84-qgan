from __future__ import annotations

from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]


def header(section: str, title: str, subtitle: str) -> None:
    st.markdown(f'<div class="lab-kicker">{section}</div>', unsafe_allow_html=True)
    st.title(title)
    st.write(subtitle)


def artifact_badge(path: Path) -> None:
    if path.is_file():
        st.caption(f"Read-only project artifact · `{path.relative_to(ROOT).as_posix()}`")
    else:
        st.warning(f"Optional artifact unavailable: `{path.relative_to(ROOT).as_posix()}`")


def disclaimer(text: str) -> None:
    st.info(text, icon="ℹ️")


def dataframe_chart(df, *, x=None, y=None, kind="line", height=280):
    if kind == "bar":
        st.bar_chart(df, x=x, y=y, height=height)
    else:
        st.line_chart(df, x=x, y=y, height=height)
