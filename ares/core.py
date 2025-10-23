
import json, os, time, pathlib, importlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Callable

import numpy as np

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True, parents=True)
MEM_PATH = DATA_DIR / "memory.json"
SKILLS_PATH = DATA_DIR / "skills.json"

# ---------------- Memory + Skills ----------------

def _load_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default

def _save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)

def load_memory():
    return _load_json(MEM_PATH, {"history": [], "runs": []})

def save_memory(mem):
    _save_json(MEM_PATH, mem)

def load_skills():
    return _load_json(SKILLS_PATH, {"skills": {}})

def save_skills(sk):
    _save_json(SKILLS_PATH, sk)

# ---------------- Message / Result ----------------

@dataclass
class Message:
    role: str
    content: str
    meta: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Result:
    text: str
    data: Dict[str, Any] = field(default_factory=dict)
    figures: List[Tuple[str, Any]] = field(default_factory=list)  # (title, matplotlib_figure)
    skill_update: Optional[Dict[str, Any]] = None

# ---------------- Plugin Interface ----------------

class Plugin:
    name: str = "base"
    domain: str = "generic"
    purposes: List[str] = ["general"]
    def ui_params(self, st):
        """Build Streamlit parameter UI; return params dict."""
        return {}
    def run(self, user_text: str, params: Dict[str, Any], memory: Dict[str, Any]) -> Result:
        raise NotImplementedError

# ---------------- Engine ----------------

class SolverEngine:
    def __init__(self):
        self.memory = load_memory()
        self.skills = load_skills()
        self.registry = self._load_plugins()

    def _load_plugins(self):
        # Discover built-in plugins
        from .plugins.arith_resonance import ArithmeticResonancePlugin
        from .plugins.physics_bridge import PhysicsBridgePlugin
        from .plugins.symbolic_math import SymbolicMathPlugin
        from .plugins.custom_skill import CustomSkillPlugin
        reg = {
            "arithmetic_resonance": ArithmeticResonancePlugin(),
            "physics_bridge": PhysicsBridgePlugin(),
            "symbolic_math": SymbolicMathPlugin(),
            "custom_skill": CustomSkillPlugin(),
        }
        return reg

    def available(self):
        return {k: (v.domain, v.purposes) for k, v in self.registry.items()}

    def teach_skill(self, name: str, spec: Dict[str, Any]):
        sk = self.skills
        sk["skills"][name] = spec
        save_skills(sk)
        self.skills = sk
        return {"saved": True, "name": name, "spec": spec}

    def route(self, plugin_key: str, user_text: str, params: Dict[str, Any]) -> Result:
        if plugin_key not in self.registry:
            return Result(text=f"Unknown plugin: {plugin_key}")
        plugin = self.registry[plugin_key]
        res = plugin.run(user_text, params, self.memory)
        # Update memory
        self.memory["history"].append({"t": time.time(), "plugin": plugin_key, "input": user_text, "params": params})
        self.memory["runs"].append({"t": time.time(), "plugin": plugin_key, "result": {"text": res.text}})
        save_memory(self.memory)
        # Update skills if plugin proposes one
        if res.skill_update:
            nm = res.skill_update.get("name", f"skill_{int(time.time())}")
            self.teach_skill(nm, res.skill_update)
        return res
