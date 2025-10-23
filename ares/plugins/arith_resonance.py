
import numpy as np, math
from typing import Any, Dict, List, Tuple
from ..core import Plugin, Result

# Matplotlib use is deferred to Streamlit plot stage; figures created on demand

def sieve_primes(n:int):
    if n<2: return []
    sieve = np.ones(n+1, dtype=bool); sieve[:2]=False
    for p in range(2,int(n**0.5)+1):
        if sieve[p]: sieve[p*p:n+1:p]=False
    return [i for i,is_p in enumerate(sieve) if is_p]

def modular_inverse(a:int, mod:int)->int:
    return pow(a % mod, -1, mod)

def spectral_density(series: np.ndarray)->np.ndarray:
    yf = np.fft.rfft(series.astype(np.float64))
    mag = np.abs(yf); mag = mag / max(1e-16, mag.sum())
    return mag

class ArithmeticResonancePlugin(Plugin):
    name = "Arithmetic Resonance"
    domain = "Mathematics"
    purposes = ["Spectral confinement", "Prime-propagation walk"]

    def ui_params(self, st):
        st.subheader("Arithmetic Resonance Parameters")
        N = st.number_input("Ring size N (prime)", min_value=11, max_value=20011, value=1009, step=2)
        Pmax = st.number_input("Include primes ≤ Pmax", min_value=5, max_value=10007, value=97, step=2)
        steps = st.slider("Macro-steps", 8, 256, 48, 1)
        sigma = st.slider("Re(s) = σ", 0.10, 0.90, 0.50, 0.01)
        t_imag = st.slider("Im(s) = t", 0.0, 40.0, 12.0, 0.1)
        return {"N": int(N), "Pmax": int(Pmax), "steps": int(steps), "sigma": float(sigma), "t": float(t_imag)}

    def _coin(self, p:int, sigma:float, t:float):
        beta = 1.0/(1.0 + float(p)**(2.0*sigma))
        root = math.sqrt(max(0.0, 1.0-beta))
        ph = t*math.log(p)
        eip = math.cos(ph) + 1j*math.sin(ph)
        eim = eip.conjugate()
        return np.array([[root, eip*math.sqrt(beta)], [-eim*math.sqrt(beta), root]], dtype=np.complex128)

    def _run_walk(self, N:int, Pmax:int, steps:int, sigma:float, t:float):
        primes = [p for p in sieve_primes(Pmax) if p % N != 0]
        mul_idx = [(p, (np.arange(N, dtype=np.int64)*p) % N) for p in primes]
        inv_idx = [(pow(p, -1, N), (np.arange(N, dtype=np.int64)*pow(p,-1,N)) % N) for p in primes]
        psi0 = np.zeros((N,2), dtype=np.complex128); psi0[1%N,0]=1.0
        pos0, pos1 = psi0[:,0].copy(), psi0[:,1].copy()
        rets, probs = [], []
        for _ in range(steps):
            for (p, m_idx), (invp, i_idx) in zip(mul_idx, inv_idx):
                C = self._coin(p, sigma, t)
                new0 = C[0,0]*pos0 + C[0,1]*pos1
                new1 = C[1,0]*pos0 + C[1,1]*pos1
                pos0, pos1 = new0, new1
                s0 = np.zeros_like(pos0); s1 = np.zeros_like(pos1)
                s0[m_idx] = pos0; s1[i_idx] = pos1
                pos0, pos1 = s0, s1
            # return overlap with psi0
            amp = np.vdot(psi0, np.stack([pos0,pos1], axis=1))
            rets.append(amp); probs.append((amp.conjugate()*amp).real)
        return np.array(rets), np.array(probs)

    def run(self, user_text: str, params: Dict[str, Any], memory: Dict[str, Any]) -> Result:
        N = params.get("N", 1009); Pmax = params.get("Pmax", 97); steps = params.get("steps", 48)
        sigma = params.get("sigma", 0.5); t = params.get("t", 12.0)
        rets, probs = self._run_walk(N, Pmax, steps, sigma, t)
        spec = spectral_density(probs)
        text = (
            f"Arithmetic Resonance walk complete.\n"
            f"N={N}, Pmax={Pmax}, steps={steps}, s={sigma}+i{t}\n"
            f"Mean return prob={float(np.mean(probs)):.6f}; peak={float(np.max(probs)):.6f}."
        )
        return Result(text=text, data={"probs": probs.tolist(), "spectral": spec.tolist()})
