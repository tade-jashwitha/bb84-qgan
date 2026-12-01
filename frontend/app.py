from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="BB84-QGAN Research Laboratory", page_icon="◈",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
:root { color-scheme: dark; }
.stApp { background: radial-gradient(ellipse at 82% 0%, #172644 0%, #0b1220 43%, #080d16 100%); }
[data-testid="stSidebar"] { background: #101a2b; border-right: 1px solid #24334b; }
h1,h2,h3 { color: #e8f0fb; letter-spacing: -0.025em; }
p,li,label,small { color: #d0dbea; }
div[data-testid="stMetric"] { background: #111c2d; border: 1px solid #25354d; padding: 14px 16px; border-radius: 12px; }
div[data-testid="stAlert"] { border-radius: 10px; }
.lab-kicker { color:#5eead4; text-transform:uppercase; letter-spacing:.16em; font-size:.75rem; font-weight:700; }
.lab-card { border:1px solid #263953; background:#101a2b; border-radius:14px; padding:18px; }
.lab-muted { color:#9caec4; }
</style>""", unsafe_allow_html=True)

pages = {
    "Start here": [
        st.Page("pages/01_overview.py", title="Research overview", icon="🧭", default=True),
        st.Page("pages/11_study_guide.py", title="Study guide & viva", icon="📚"),
    ],
    "Quantum laboratory": [
        st.Page("pages/02_quantum_gates_states.py", title="Gates, states & entanglement", icon="⚛️"),
        st.Page("pages/03_noise_bb84.py", title="Noise & BB84 communication", icon="📡"),
        st.Page("pages/04_statistics.py", title="Statistical mathematics", icon="📊"),
    ],
    "Model laboratory": [
        st.Page("pages/05_gan_architectures.py", title="GAN, QGAN & discriminator", icon="🧠"),
        st.Page("pages/06_training_math.py", title="Manual training mathematics", icon="🧮"),
    ],
    "Research evidence": [
        st.Page("pages/07_defensive_dataset.py", title="Defensive dataset & baselines", icon="🧪"),
        st.Page("pages/08_assessment.py", title="Communication assessment", icon="📐"),
        st.Page("pages/09_finite_key.py", title="Finite-key theorem demo", icon="🔎"),
        st.Page("pages/10_validation.py", title="Validation & reproducibility", icon="✅"),
    ],
}
navigation = st.navigation(pages, position="sidebar", expanded=True)
with st.sidebar:
    st.markdown("### ◈ BB84-QGAN")
    st.caption("Quantum Communication Research Laboratory")
    st.divider()
    st.caption("Local educational application · no network data transfer")
navigation.run()
