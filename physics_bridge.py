
import numpy as np
from typing import Any, Dict
from ..core import Plugin, Result

def ring_eigs(N:int)->np.ndarray:
    k = np.arange(N, dtype=float)
    return 2.0 - 2.0*np.cos(2.0*np.pi*k/float(N))

def ring_series(N:int, steps:int, tau:float)->np.ndarray:
    lam = ring_eigs(N)
    m = np.arange(1, steps+1, dtype=float)[:,None]
    amps = np.exp(-1j*m*tau*lam[None,:]).mean(axis=1)
    return (amps.conjugate()*amps).real

def path_eigs_weights(N:int):
    k = np.arange(1, N+1, dtype=float)
    lam = 2.0 - 2.0*np.cos(np.pi*k/float(N+1))
    w = 2.0/(N+1.0) * (np.sin(np.pi*k/float(N+1))**2)
    return lam, w

def path_series(N:int, steps:int, tau:float)->np.ndarray:
    lam, w = path_eigs_weights(N)
    m = np.arange(1, steps+1, dtype=float)[:,None]
    phases = np.exp(-1j*m*tau*lam[None,:])
    amps = np.dot(phases, w.reshape(-1,1)).ravel()
    return (amps.conjugate()*amps).real

def spec(series: np.ndarray)->np.ndarray:
    y = np.fft.rfft(series.astype(float))
    mag = np.abs(y); mag = mag / max(1e-16, mag.sum())
    return mag

def w1(a: np.ndarray, b: np.ndarray)->float:
    pa = a/max(1e-16,a.sum()); pb=b/max(1e-16,b.sum())
    return float(np.sum(np.abs(np.cumsum(pa)-np.cumsum(pb)))/len(pa))

class PhysicsBridgePlugin(Plugin):
    name = "Physics Bridge"
    domain = "Physics"
    purposes = ["Bridge finder", "Spectral matching"]

    def ui_params(self, st):
        st.subheader("Physics Bridge Parameters")
        target = st.selectbox("Target series source", ["from Arithmetic Resonance (paste JSON)", "custom numeric series"])
        model = st.selectbox("Model", ["ring", "path"])
        N = st.number_input("N (lattice size)", min_value=8, max_value=16384, value=1009, step=1)
        steps = st.slider("Steps", 8, 256, 48, 1)
        tau_min = st.number_input("tau min", value=0.01, step=0.01, format="%.2f")
        tau_max = st.number_input("tau max", value=3.00, step=0.01, format="%.2f")
        tau_points = st.number_input("tau points", min_value=10, max_value=1000, value=200, step=10)
        pasted = st.text_area("Paste series (JSON list) or full AR_RESULTS.json", height=120)
        return {"target": target, "model": model, "N": int(N), "steps": int(steps),
                "tau_min": float(tau_min), "tau_max": float(tau_max), "tau_points": int(tau_points), "pasted": pasted}

    def _get_target_series(self, params):
        import json
        ptxt = params.get("pasted","").strip()
        if not ptxt:
            return None, "No target series pasted."
        # Try: AR_RESULTS.json subset or raw list
        try:
            maybe = json.loads(ptxt)
            if isinstance(maybe, dict) and "ar_probs" in maybe:
                arr = np.array(maybe["ar_probs"], dtype=float)
                return arr, None
            if isinstance(maybe, list):
                arr = np.array(maybe, dtype=float)
                return arr, None
            return None, "JSON did not contain 'ar_probs' or a list."
        except Exception as e:
            return None, f"JSON parse error: {e}"

    def run(self, user_text: str, params: Dict[str, Any], memory: Dict[str, Any]) -> Result:
        target_series, err = self._get_target_series(params)
        if err: return Result(text=f"Target error: {err}")
        model = params.get("model","ring")
        N = params.get("N",1009); steps=params.get("steps",48)
        tau_min=params.get("tau_min",0.01); tau_max=params.get("tau_max",3.0); tau_points=params.get("tau_points",200)
        tau_grid = np.linspace(tau_min, tau_max, int(tau_points))

        targ_spec = spec(target_series)
        best = (1e18, None, None, None)
        for tau in tau_grid:
            if model=="ring":
                series = ring_series(N, steps, tau)
            else:
                series = path_series(N, steps, tau)
            s = spec(series); d=w1(targ_spec, s)
            if d<best[0]: best=(d, tau, series, s)

        text = f"Best {model} τ={best[1]:.4f} with Wasserstein={best[0]:.6f}."
        return Result(text=text, data={"best_tau": float(best[1]), "distance": float(best[0]),
                                       "series": best[2].tolist(), "spectral": best[3].tolist()})
