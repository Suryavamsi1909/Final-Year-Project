import json
from pathlib import Path

import streamlit as st

from features import QUESTIONS
from view import build_view

UI = Path(__file__).parent / "ui"

st.set_page_config(page_title="CardioCare", page_icon="🫀", layout="wide")

# Hide Streamlit's own frame, so the page in ui/ fills the window
st.html("""<style>
    @font-face {
        font-family: "Lexend";
        src: url("app/static/lexend-latin-wght-normal.woff2") format("woff2");
        font-weight: 100 900;
        font-display: swap;
    }
    [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stStatusWidget"] { display: none; }
    [data-testid="stMainBlockContainer"] { padding: 0; max-width: none; }
    [data-testid="stVerticalBlock"] { gap: 0; }
    .stApp [data-stale="true"] { opacity: 1 !important; }
</style>""")


@st.cache_resource  # register once, not on every answer
def load_page():
    return st.components.v2.component(
        "cardiocare",
        html=(UI / "index.html").read_text(),
        css=(UI / "style.css").read_text(),
        js=(UI / "app.js").read_text()
        .replace("__HEART__", (UI / "people.json").read_text())
        .replace("__QUESTIONS__", json.dumps(QUESTIONS)),
    )


# The page keeps the answers. Each change reruns this file with the new ones.
state = st.session_state.get("page", {}).get("answers") or {"values": {}, "version": 0}
load_page()(
    key="page",
    data={**build_view(state["values"]), "version": state["version"]},
    default={"answers": None},
    on_answers_change=lambda: None,
)
