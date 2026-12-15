"""Lab 9 — run with streamlit run new/app.py from the repository root."""
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components
import torch
from engine import load, metrics
from exchange import design, csv_map

ROOT = Path(__file__).resolve().parent
DEFAULT_CASE = 534


@st.cache_resource
def resources():
    torch.set_num_threads(2)
    return load()


def payload(k):
    d, net, offset = resources()
    i, base, shim, magnets = design(d, net, offset, k)
    return dict(case=k, split=str(d["split"][k]), candidate=int(i),
                slots=(d["positions"] * 1000).round(8).tolist(),
                states=d["states"][i].tolist(),
                before=metrics(base).tolist(), after=metrics(base + shim).tolist(),
                magnets=magnets.to_csv(index=False),
                points=(ROOT / "points_m.txt").read_text(encoding="utf-8"),
                **{name: csv_map(d["xyz"], v) for name, v in
                   [("base", base), ("shim", shim), ("combined", base + shim)]})


def main():
    st.set_page_config(page_title="ShimLab · Lab 09", layout="wide", initial_sidebar_state="collapsed")
    st.markdown("""<style>
    .stApp,body,[data-testid=stMain]{background:#090f18}
    [data-testid=stHeader],footer,[data-testid=stToolbar]{display:none}
    .block-container{padding:0!important;max-width:none!important}
    [data-testid=stVerticalBlock]{gap:0}
    iframe{border:none;display:block;width:100%}
    </style>""", unsafe_allow_html=True)
    viewer = components.declare_component("shimlab", path=str(ROOT / "viewer"))
    current = st.session_state.get("simulation_case", DEFAULT_CASE)
    choice = viewer(data=payload(current), key="workbench", default=current)
    if isinstance(choice, int) and 512 <= choice < 640 and choice != current:
        st.session_state.simulation_case = choice
        st.rerun()


if __name__ == "__main__":
    main()
