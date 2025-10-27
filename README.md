
# ARES — Adaptive Resonant Solver

Generalized, self-adapting, **chat-based** program with pluggable domains (plugins) and a **custom skill** system.
No external APIs required. Local-only algorithms.

## Features
- **Chat UI (Streamlit):** pick a domain/plugin, set purpose-specific parameters, and converse.
- **Arithmetic Resonance plugin:** prime-propagation walk + spectral confinement.
- **Physics Bridge plugin:** match any target series (e.g., AR) to ring/path Laplacians by Wasserstein.
- **Symbolic Math plugin:** SymPy simplify/solve/diff/integrate/series.
- **Custom Skill plugin:** compose pipelines as JSON; save and execute them later.
- **Self-modification:** “teach” new skills (JSON spec) that become new pipelines.

## Install
```bash
cd ARES
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Run (UI)
```bash
streamlit run app.py
```

## Run (CLI)
List plugins:
```bash
python cli.py --list
```
Run Arithmetic Resonance:
```bash
python cli.py --plugin arithmetic_resonance --params '{"N":1009,"Pmax":97,"steps":48,"sigma":0.5,"t":12.0}' --text "run AR"
```

## Teach a new skill
Open the **Custom Skill** plugin in the UI, choose *define new skill*, and paste a JSON like:
```json
{
  "name": "bridge_AR_to_ring",
  "steps": [
    { "call": "arith_resonance.run",
       "params": {"N": 1009, "Pmax": 97, "steps": 48, "sigma": 0.5, "t": 12.0} },
    { "call": "physics_bridge.run",
       "params": {"model":"ring","N":1009,"steps":48,"tau_min":0.01,"tau_max":3.0,"tau_points":200},
       "feed": "prev.data.probs -> pasted"
    }
  ]
}
```
Execute it later via **Custom Skill → execute existing skill**.

## Data storage
Local JSON files under `./data/`:
- `memory.json` — chat/runs history
- `skills.json` — saved skills

