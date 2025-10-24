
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
- **Performance monitoring:** adaptive resource limits, compressed caches, and live dashboards (see [performance report](docs/performance_report.md)).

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
The Click-based CLI exposes discovery, single-run, batch, and documentation tooling.

List plugins and metadata:
```bash
python cli.py list
# or show a table with python cli.py list --format table
```

Execute a single plugin with inline JSON parameters:
```bash
python cli.py run --plugin arithmetic_resonance --text "run AR" \
  --params '{"N": 101, "Pmax": 43, "steps": 16, "sigma": 0.5, "t": 4.0}'
```

Run multiple parameter sets with aggregation and CSV output:
```bash
python cli.py batch --plugin arithmetic_resonance \
  --params '{"N": 101, "Pmax": 43, "steps": 16, "sigma": 0.5, "t": 4.0}' \
  --params '{"N": 103, "Pmax": 47, "steps": 20, "sigma": 0.55, "t": 5.0}' \
  --output-format csv --output results.csv --no-progress
```

Generate configuration templates for reuse (supports `json` and `yaml`):
```bash
python cli.py template --plugin arithmetic_resonance --mode batch --format yaml --output ar_batch.yaml
```

The resulting template can be used with the `--config` flag:
```bash
python cli.py batch --config ar_batch.yaml --output-format hdf5 --output ar_batch.h5
```

Enable shell completions and view the built-in man page:
```bash
python cli.py completion bash > ares-completion.sh
python cli.py manpage > ares.1
```

Inspect registered CLI extensions (such as the built-in health inspector):
```bash
python cli.py extensions
python cli.py health --json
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

