
import streamlit as st
from ares.core import SolverEngine
import matplotlib.pyplot as plt
import numpy as np

st.set_page_config(page_title="ARES — Adaptive Resonant Solver", layout="wide")

st.title("ARES — Adaptive Resonant Solver")
st.caption("Generalized, self-adapting, chat-driven algorithmic program with pluggable domains.")

if "engine" not in st.session_state:
    st.session_state.engine = SolverEngine()
engine = st.session_state.engine

with st.sidebar:
    st.header("Controls")
    opts = engine.available()
    plugin_key = st.selectbox("Domain / Plugin", list(opts.keys()), index=0,
                              format_func=lambda k: f"{k} — {opts[k][0]}")
    st.write("**Purposes**:", ", ".join(opts[plugin_key][1]))
    st.divider()
    params = engine.registry[plugin_key].ui_params(st)
    st.divider()
    teach = st.checkbox("Teach new skill (Custom Skill plugin)", value=False)
    if teach:
        st.info("Go to 'Custom Skill' plugin and define a new skill JSON; it will be saved locally.")

st.subheader("Chat")
for msg in st.session_state.get("chat", []):
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_text = st.chat_input("Describe your objective, constraints, or ask a question.")
if user_text:
    st.session_state.chat = st.session_state.get("chat", [])
    st.session_state.chat.append({"role":"user","content":user_text})
    with st.chat_message("user"):
        st.write(user_text)

    res = engine.route(plugin_key, user_text, params)

    with st.chat_message("assistant"):
        st.write(res.text)
        # Optional: show figures if any plugin returns prepared matplotlib figs
        # Here we plot simple series if present
        if "probs" in res.data:
            fig = plt.figure()
            y = np.array(res.data["probs"], dtype=float)
            x = np.arange(1, len(y)+1)
            plt.plot(x, y)
            plt.xlabel("step"); plt.ylabel("return probability"); plt.title("Series")
            plt.tight_layout()
            st.pyplot(fig)
        if "spectral" in res.data:
            fig2 = plt.figure()
            s = np.array(res.data["spectral"], dtype=float)
            x = np.arange(len(s))
            plt.plot(x, s)
            plt.xlabel("frequency index"); plt.ylabel("normalized magnitude"); plt.title("Spectral density")
            plt.tight_layout()
            st.pyplot(fig2)

    st.session_state.chat.append({"role":"assistant","content":res.text})

st.divider()
st.write("**Installed plugins**")
for k, (dom, purp) in engine.available().items():
    st.write(f"- `{k}` — domain: {dom}; purposes: {', '.join(purp)}")
