ARES — Adaptive Resonant Solver

Generalized, self-adapting, chat-based problem-solving program with a plugin architecture and a composable skill system.
Out of the box, ARES ships with:

Arithmetic Resonance (prime-propagation / spectral confinement engine)

Physics Bridge (spectral matching to physical models)

Symbolic Math (SymPy simplification/solve/diff/integrate/series)

Custom Skill (compose multi-step pipelines as JSON; teach ARES new abilities)

No external services. Runs locally.

Table of Contents

Features

Quick Start

Screenshots

Project Layout

Built-in Plugins

Custom Skills (Self-Modification)

Command-Line Interface

Extending ARES (Write a Plugin)

Persistence & Config

Performance Notes

Troubleshooting

Roadmap

Contributing

Security & Privacy

License

Features

Chat UI (Streamlit). Select a domain, set parameters with form controls, talk to the solver, get textual results and plots.

Plugin Architecture. Each domain is a plugin with a simple run() API and optional ui_params() to render its UI.

Self-Modifying “Skills”. Define multi-step pipelines in JSON (call plugins in sequence, wire outputs to inputs), save them, and execute later.

Local-Only. No network dependencies; uses NumPy/Matplotlib/SymPy.

Reproducible. Parameters and artifacts recorded in JSON; easy to diff and compare runs.

Quick Start
1) Install
git clone <your-repo-url> ARES
cd ARES
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt

2) Run the chat UI
streamlit run app.py


Then open the local URL Streamlit prints (usually http://localhost:8501
).

3) (Optional) Run from CLI
# list available plugins
python cli.py --list

# run Arithmetic Resonance from CLI
python cli.py \
  --plugin arithmetic_resonance \
  --params '{"N":1009,"Pmax":97,"steps":48,"sigma":0.5,"t":12.0}' \
  --text "run AR"

Screenshots

Place images in docs/ and link them here if you’d like.

UI home with plugin selector

Arithmetic Resonance series & spectral plot

Physics Bridge comparison plot

Custom Skill creation and execution

Project Layout
ARES/
├─ app.py                          # Streamlit chat UI
├─ cli.py                          # Minimal CLI runner
├─ requirements.txt
├─ README.md
├─ data/                           # Local state (created at runtime)
│  ├─ memory.json                  # Chat/runs history
│  └─ skills.json                  # Saved custom skills (pipelines)
└─ ares/
   ├─ __init__.py
   ├─ core.py                      # Solver engine, plugin registry, memory/skills I/O
   ├─ ga_opt.py                    # Minimal evolution strategy (utility)
   └─ plugins/
      ├─ arith_resonance.py        # Arithmetic Resonance (prime-propagation walk)
      ├─ physics_bridge.py         # Spectral bridge to physical models
      ├─ symbolic_math.py          # SymPy-powered math helper
      └─ custom_skill.py           # Define & execute JSON skills (pipelines)

Built-in Plugins
1) Arithmetic Resonance (arithmetic_resonance)

Prime-propagation, unitary quantum-walk-style engine on a finite ring 
𝑍
𝑁
Z
N
	​

:

Controls: N (prime ring size), Pmax (max prime), steps, σ (Re(s)), t (Im(s))

Output: return-probability series and its spectral density (|rFFT|, normalized)

UI: Sidebar → pick Arithmetic Resonance → adjust parameters → chat “run AR”.

Programmatic call (CLI):

python cli.py --plugin arithmetic_resonance \
  --params '{"N":1009,"Pmax":97,"steps":48,"sigma":0.5,"t":12.0}' \
  --text "run"

2) Physics Bridge (physics_bridge)

Matches a target series (e.g., from AR or a custom array) to physical models by minimizing 1-D Wasserstein distance between spectral densities:

Models: ring (periodic Laplacian), path (open chain Laplacian)

Controls: N, steps, tau_min, tau_max, tau_points, paste target as JSON list or whole AR_RESULTS.json

Example target (from AR)

{
  "ar_probs": [0.0, 0.0021, 0.0143, ...]  // list of floats
}


Programmatic call (CLI):

python cli.py --plugin physics_bridge \
  --params '{"model":"ring","N":1009,"steps":48,"tau_min":0.01,"tau_max":3.0,"tau_points":200,"pasted":"[0.1,0.2,0.05,...]"}' \
  --text "bridge"

3) Symbolic Math (symbolic_math)

SymPy wrapper for quick algebra/transforms:

Modes: simplify, solve, differentiate, integrate, series

Inputs: SymPy expression text + variable

Example:

Expression: sin(x)**2 + cos(x)**2

Mode: simplify → returns 1

4) Custom Skill (custom_skill)

Create multi-step pipelines that call any plugin in sequence and wire outputs to inputs. Saved skills persist in data/skills.json.

Example skill spec

{
  "name": "bridge_AR_to_ring",
  "steps": [
    { "call": "arith_resonance.run",
      "params": {"N":1009,"Pmax":97,"steps":48,"sigma":0.5,"t":12.0} },
    { "call": "physics_bridge.run",
      "params": {"model":"ring","N":1009,"steps":48,"tau_min":0.01,"tau_max":3.0,"tau_points":200},
      "feed": "prev.data.probs -> pasted"
    }
  ]
}


call names are <plugin-key>.<method> (each plugin exposes run)

feed supports simple wiring: "prev.data.<key> -> <param-name>"

In the UI: pick Custom Skill, select “define new skill,” paste JSON, save; then switch to “execute existing skill.”

Command-Line Interface

List plugins:

python cli.py --list


Run any plugin:

python cli.py \
  --plugin <plugin_key> \
  --params '<JSON dict of parameters>' \
  --text "freeform user text"


Examples

# Arithmetic Resonance
python cli.py --plugin arithmetic_resonance \
  --params '{"N":1009,"Pmax":97,"steps":48,"sigma":0.5,"t":12.0}' \
  --text "run"

# Physics Bridge with custom numeric series
python cli.py --plugin physics_bridge \
  --params '{"model":"path","N":601,"steps":64,"tau_min":0.01,"tau_max":2.5,"tau_points":150,"pasted":"[0.05,0.12,0.09]"}' \
  --text "match"

Extending ARES (Write a Plugin)

Create ares/plugins/my_plugin.py:

from typing import Any, Dict
from ..core import Plugin, Result

class MyPlugin(Plugin):
    name = "My Plugin"
    domain = "MyDomain"
    purposes = ["Foo", "Bar"]

    def ui_params(self, st):
        st.subheader("My Plugin Params")
        alpha = st.slider("alpha", 0.0, 1.0, 0.5, 0.01)
        return {"alpha": float(alpha)}

    def run(self, user_text: str, params: Dict[str, Any], memory: Dict[str, Any]) -> Result:
        alpha = params.get("alpha", 0.5)
        # ... do work ...
        return Result(text=f"Ran with alpha={alpha}", data={"alpha": alpha})


Register it in ares/core.py (in _load_plugins()):

from .plugins.my_plugin import MyPlugin
reg["my_plugin"] = MyPlugin()


That’s it — it appears in the UI and CLI automatically.

Persistence & Config

Memory: data/memory.json — chat/runs history for simple continuity and inspection.

Skills: data/skills.json — saved custom pipelines.

Artifacts: Results are returned directly in the chat; you can extend plugins to also save images/JSON.

No environment variables are required. If you want reproducible randomness, add seed parameters to your plugins and use np.random.default_rng(seed).

Performance Notes

Arithmetic Resonance is 
𝑂
(
steps
×
𝜋
(
𝑃
max
⁡
)
)
O(steps×π(P
max
	​

)). Increase Pmax and steps carefully.

Use smaller N for exploratory runs; use prime N to keep multiplicative inverses defined.

Physics Bridge grid size (tau_points) drives runtime linearly.

Troubleshooting

Nothing shows up in the UI? Ensure you’re running inside the venv and pip install -r requirements.txt completed without errors.

Streamlit can’t open a browser? Copy the URL printed in the terminal into your browser.

JSON parse errors in Physics Bridge. Paste either a plain list (e.g., [0.1, 0.2, ...]) or a dict containing "ar_probs": [...].

Adding plugins: If your new module isn’t detected, check the import line in core.py and the plugin key you used.

Roadmap

Additional physics models (Harper/Almost-Mathieu, geometric couplings)

Dirichlet character twists for Arithmetic Resonance

Dataset adapters (e.g., CSV/Parquet ingestion)

Batch mode & experiment sweeps

Unit tests and benchmark harness

Contributing

Fork the repo & create a branch.

Make your changes with clear commit messages.

Add or update docstrings and README where applicable.

Open a PR with a concise description and reproduction steps.

Security & Privacy

Local-only by default; no telemetry or external calls.

Saved history/skills are plain JSON under data/. Treat them like project assets.

If your plugins handle sensitive data, consider encrypting data/ at rest.

License

MIT © You. See LICENSE for details.

Citation

If you reference ARES in a paper or project, you can cite it as:

ARES: Adaptive Resonant Solver (v1.0).
A generalized, chat-driven, plugin-based problem-solving framework.


Happy building. Add your domains as plugins, compose them into skills, and let ARES adapt to your workflow.
