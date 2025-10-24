
"""Custom skill plugin that chains existing skills into repeatable pipelines."""

import json
import time
from typing import Any, Dict, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..core import Result, load_skills, save_skills
from ..exceptions import PluginError, ValidationError as ParamValidationError
from ..plugin_system import Plugin, plugin_registry, register_plugin
from .arith_resonance import ArithmeticResonancePlugin
from .physics_bridge import PhysicsBridgePlugin
from .symbolic_math import SymbolicMathPlugin

# Map dotted call names onto the corresponding plugin ``run`` implementations.
DISPATCH = {
    "arith_resonance.run": ArithmeticResonancePlugin().run,
    "physics_bridge.run": PhysicsBridgePlugin().run,
    "symbolic_math.run": SymbolicMathPlugin().run,
}

_REGISTRY_CALLS = {
    "arith_resonance.run": "arithmetic_resonance",
    "physics_bridge.run": "physics_bridge",
    "symbolic_math.run": "symbolic_math",
}


def refresh_dispatch_from_registry() -> None:
    """Populate ``DISPATCH`` entries from the live plugin registry when possible."""

    for call, key in _REGISTRY_CALLS.items():
        plugin = plugin_registry.get(key)
        if plugin is not None:
            DISPATCH.setdefault(call, plugin.run)


class CustomSkillParams(BaseModel):
    """Validated parameters for :class:`CustomSkillPlugin`."""

    model_config = ConfigDict(extra="ignore")

    mode: Literal["execute existing skill", "define new skill"] = Field(
        default="execute existing skill",
        description="Operation to perform with the skill registry",
    )
    chosen: str = Field(default="<none>", description="Name of an existing skill")
    spec: Union[str, Dict[str, Any]] = Field(
        default="{}",
        description="JSON spec for defining a new skill",
    )

    @field_validator("spec")
    @classmethod
    def _ensure_spec_payload(cls, value: Union[str, Dict[str, Any]]) -> Union[str, Dict[str, Any]]:
        if isinstance(value, str) and not value.strip():
            raise ValueError("Spec must not be an empty string.")
        return value

@register_plugin()
class CustomSkillPlugin(Plugin):
    """Allow users to define and execute multi-step custom skill pipelines."""

    name = "Custom Skill"
    domain = "Meta"
    purposes = ["Compose pipelines", "Teach new skills"]
    plugin_key = "custom_skill"
    dependencies = ["arithmetic_resonance", "physics_bridge", "symbolic_math"]

    def ui_params(self, st: Any) -> Dict[str, Any]:
        """Render configuration widgets for defining or executing skills."""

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

    def _parse_params(
        self, params: Union[CustomSkillParams, Dict[str, Any], None]
    ) -> CustomSkillParams:
        """Validate and normalize the plugin ``params`` payload."""

        if isinstance(params, CustomSkillParams):
            return params
        params_dict = params or {}
        try:
            return CustomSkillParams.model_validate(params_dict)
        except ValidationError as exc:
            raise ParamValidationError(
                str(exc),
                suggestion="Review the selected skill name or provide a valid spec JSON.",
                context={"params": params_dict},
            ) from exc

    def _exec_skill(self, spec: Dict[str, Any], user_text: str) -> Result:
        """Execute a skill ``spec`` sequentially, wiring intermediate outputs."""

        refresh_dispatch_from_registry()
        history = []
        prev = None
        # Destination keys that expect structured data instead of serialized strings.
        structured_dest_keys = {"pasted"}
        bound_logger = self.logger.bind(operation="skill_execute", skill=spec.get("name"))
        bound_logger.info("skill_execution_started", steps=len(spec.get("steps", [])))
        for step in spec.get("steps", []):
            call = step.get("call")
            params = dict(step.get("params", {}))
            # 'feed' allows wiring outputs to next inputs, like "prev.data.probs -> pasted".
            # If the destination expects structured content (e.g. Physics Bridge's 'pasted'),
            # the raw list/dict is forwarded. Otherwise values are serialized unless they are
            # already strings/bytes.
            feed = step.get("feed")
            if feed and prev:
                # extremely simple feed parser: "prev.data.X -> key"
                try:
                    lhs, rhs = [s.strip() for s in feed.split("->")]
                    if lhs.startswith("prev.data."):
                        key = lhs[len("prev.data."):]
                        val = prev.data.get(key)
                        if val is None:
                            continue
                        if rhs in structured_dest_keys:
                            # Pass structured data directly so downstream plugins can consume
                            # native lists/dicts without additional JSON parsing.
                            if hasattr(val, "tolist"):
                                val = val.tolist()
                            params[rhs] = val
                        elif isinstance(val, (str, bytes)):
                            # Strings are already serialized; avoid double-encoding them.
                            params[rhs] = val
                        else:
                            try:
                                params[rhs] = json.dumps(val)
                            except TypeError:
                                if hasattr(val, "tolist"):
                                    params[rhs] = json.dumps(val.tolist())
                                else:
                                    params[rhs] = val
                except Exception:
                    pass
            if call not in DISPATCH:
                bound_logger.error("skill_step_unknown_call", call=call)
                raise PluginError(
                    f"Unknown call in skill: {call}",
                    suggestion="Verify that referenced plugins are installed and enabled.",
                    context={"call": call},
                )
            # Execute the downstream skill with a minimal memory structure to
            # avoid mutating the primary solver's state.
            try:
                start = time.perf_counter()
                res = DISPATCH[call](user_text, params, {"history": [], "runs": []})
                bound_logger.info(
                    "skill_step_completed",
                    call=call,
                    elapsed=time.perf_counter() - start,
                    params=params,
                )
            except PluginError:
                bound_logger.error("skill_step_plugin_error", call=call)
                raise
            except Exception as exc:  # pragma: no cover - defensive guard
                bound_logger.error("skill_step_failed", call=call, error=str(exc))
                raise PluginError(
                    f"Step '{call}' failed: {exc}",
                    suggestion="Inspect the skill definition and intermediate outputs.",
                    context={"call": call, "params": params},
                ) from exc
            history.append({"call": call, "params": params, "result_text": res.text})
            prev = res
        if prev is None:
            bound_logger.warning("skill_execution_empty")
            return Result(text="Skill executed but produced no result.")
        # merge a concise narrative
        text = "Skill executed:\n" + "\n".join(f"- {h['call']}: {h['result_text']}" for h in history)
        bound_logger.info("skill_execution_finished", final_text=text)
        return Result(text=text, data=prev.data)

    def run(
        self,
        user_text: str,
        params: Union[CustomSkillParams, Dict[str, Any], None],
        memory: Dict[str, Any],
    ) -> Result:
        """Dispatch either skill execution or persistence based on ``mode``."""

        start = time.perf_counter()
        memory_bytes = len(json.dumps(memory, default=str).encode("utf-8"))
        model = self._parse_params(params)
        bound_logger = self.logger.bind(operation="run")
        bound_logger.info(
            "plugin_run_invoked",
            params=model.model_dump(),
            memory_bytes=memory_bytes,
            user_text_provided=bool(user_text.strip()),
        )
        skills = load_skills()
        if model.mode == "define new skill":
            if isinstance(model.spec, str):
                try:
                    spec = json.loads(model.spec)
                except json.JSONDecodeError as exc:
                    raise ParamValidationError(
                        f"Spec JSON error: {exc}",
                        suggestion="Validate that the skill spec is valid JSON.",
                        context={"spec": model.spec[:120]},
                    ) from exc
            elif isinstance(model.spec, dict):
                spec = model.spec
            else:
                raise ParamValidationError(
                    "Spec must be a JSON string or mapping.",
                    suggestion="Provide the skill definition as JSON text or a dictionary.",
                )
            nm = spec.get("name", "skill_unnamed")
            skills["skills"][nm] = spec
            save_skills(skills)
            elapsed = time.perf_counter() - start
            bound_logger.info("plugin_run_completed", elapsed=elapsed, action="define", skill=nm)
            return Result(text=f"Saved new skill '{nm}'.", data={"skill": nm})
        else:
            if model.chosen == "<none>":
                raise ParamValidationError(
                    "No skill selected.",
                    suggestion="Choose a skill from the dropdown before executing.",
                )
            spec = skills["skills"].get(model.chosen)
            if not spec:
                raise ParamValidationError(
                    f"Skill not found: {model.chosen}",
                    suggestion="Save the skill first or select an existing entry.",
                    context={"available": list(skills["skills"].keys())},
                )
            result = self._exec_skill(spec, user_text)
            elapsed = time.perf_counter() - start
            bound_logger.info(
                "plugin_run_completed",
                elapsed=elapsed,
                action="execute",
                skill=model.chosen,
                result_keys=list(result.data.keys()),
            )
            return result

    def health_check(self) -> Dict[str, object]:
        """Return the number of registered skills for diagnostics."""

        skills = load_skills().get("skills", {})
        return {"status": "ok", "skill_count": len(skills)}
