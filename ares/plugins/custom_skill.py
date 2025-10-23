
import json
from typing import Any, Dict
from ..core import Plugin, Result, load_skills, save_skills
from .arith_resonance import ArithmeticResonancePlugin
from .physics_bridge import PhysicsBridgePlugin
from .symbolic_math import SymbolicMathPlugin

DISPATCH = {
    "arith_resonance.run": ArithmeticResonancePlugin().run,
    "physics_bridge.run": PhysicsBridgePlugin().run,
    "symbolic_math.run": SymbolicMathPlugin().run,
}

class CustomSkillPlugin(Plugin):
    name = "Custom Skill"
    domain = "Meta"
    purposes = ["Compose pipelines", "Teach new skills"]

    def ui_params(self, st):
        st.subheader("Custom Skill")
        mode = st.selectbox("Action", ["execute existing skill", "define new skill"])
        skills = load_skills()["skills"]
        chosen = st.selectbox("Existing skill", ["<none>"] + list(skills.keys()))
        spec_txt = st.text_area("New skill spec (JSON)",
            json.dumps({
                "name": "my_bridge_skill",
                "steps": [
                    {"call": "arith_resonance.run", "params": {"N": 1009, "Pmax": 97, "steps": 48, "sigma": 0.5, "t": 12.0}},
                    {"call": "physics_bridge.run", "params": {"model":"ring","N":1009,"steps":48,"tau_min":0.01,"tau_max":3.0,"tau_points":200},
                     "feed": "prev.data.probs -> pasted"}
                ]
            }, indent=2)
        )
        return {"mode": mode, "chosen": chosen, "spec": spec_txt}

    def _exec_skill(self, spec: Dict[str, Any], user_text: str):
        history = []
        prev = None
        for step in spec.get("steps", []):
            call = step.get("call")
            params = dict(step.get("params", {}))
            # 'feed' allows wiring outputs to next inputs, like "prev.data.probs -> pasted"
            feed = step.get("feed")
            if feed and prev:
                # extremely simple feed parser: "prev.data.X -> key"
                try:
                    lhs, rhs = [s.strip() for s in feed.split("->")]
                    if lhs.startswith("prev.data."):
                        key = lhs[len("prev.data."):]
                        val = prev.data.get(key)
                        params[rhs] = json.dumps(val)
                except Exception:
                    pass
            if call not in DISPATCH:
                return Result(text=f"Unknown call in skill: {call}")
            res = DISPATCH[call](user_text, params, {"history":[],"runs":[]})
            history.append({"call": call, "params": params, "result_text": res.text})
            prev = res
        if prev is None:
            return Result(text="Skill executed but produced no result.")
        # merge a concise narrative
        text = "Skill executed:\n" + "\n".join(f"- {h['call']}: {h['result_text']}" for h in history)
        return Result(text=text, data=prev.data)

    def run(self, user_text: str, params: Dict[str, Any], memory: Dict[str, Any]) -> Result:
        mode = params.get("mode","execute existing skill")
        skills = load_skills()
        if mode == "define new skill":
            try:
                spec = json.loads(params.get("spec","{}"))
            except Exception as e:
                return Result(text=f"Spec JSON error: {e}")
            nm = spec.get("name", "skill_unnamed")
            skills["skills"][nm] = spec
            save_skills(skills)
            return Result(text=f"Saved new skill '{nm}'.", data={"skill": nm})
        else:
            chosen = params.get("chosen","<none>")
            if chosen == "<none>":
                return Result(text="No skill selected.")
            spec = skills["skills"].get(chosen)
            if not spec:
                return Result(text=f"Skill not found: {chosen}")
            return self._exec_skill(spec, user_text)
