"""Tests covering the custom skill plugin chaining behavior."""

import json
import math

import pytest

from ares.core import Result
from ares.exceptions import PluginError, ValidationError
from ares.plugins.custom_skill import CustomSkillParams, DISPATCH, CustomSkillPlugin


def test_custom_skill_preserves_string_payload(monkeypatch) -> None:
    """Ensure string payloads are passed without unwanted serialization."""

    received = {}

    def first(_user_text, _params, _memory):
        return Result(text="string ready", data={"payload": "[1, 2, 3]"})

    def second(_user_text, params, _memory):
        received["pasted"] = params.get("pasted")
        return Result(text="ok", data={})

    monkeypatch.setitem(DISPATCH, "dummy.first", first)
    monkeypatch.setitem(DISPATCH, "dummy.second", second)

    plugin = CustomSkillPlugin()
    spec = {
        "steps": [
            {"call": "dummy.first", "params": {}},
            {"call": "dummy.second", "params": {}, "feed": "prev.data.payload -> pasted"},
        ]
    }

    plugin._exec_skill(spec, "")

    assert received["pasted"] == "[1, 2, 3]"


def test_custom_skill_serializes_non_structured_payloads(monkeypatch) -> None:
    """Ensure non-structured payloads are JSON encoded or forwarded appropriately."""

    captured = {}

    class WithToList:
        def __init__(self) -> None:
            self._value = [1, 2, 3]

        def tolist(self):  # pragma: no cover - behaviour exercised in JSON dumps
            return list(self._value)

    def source(_user_text, _params, _memory):
        return Result(
            text="source",
            data={"list_val": [1, 2, 3]},
        )

    def consume_list(_user_text, params, _memory):
        captured["list"] = params.get("list_target")
        return Result(text="list", data={"set_val": {1, 2}})

    def consume_set(_user_text, params, _memory):
        captured["set"] = params.get("set_target")
        return Result(text="set", data={"obj_val": WithToList()})

    def consume_obj(_user_text, params, _memory):
        captured["obj"] = params.get("obj_target")
        return Result(text="done", data={})

    monkeypatch.setitem(DISPATCH, "dummy.source", source)
    monkeypatch.setitem(DISPATCH, "dummy.consume_list", consume_list)
    monkeypatch.setitem(DISPATCH, "dummy.consume_set", consume_set)
    monkeypatch.setitem(DISPATCH, "dummy.consume_obj", consume_obj)

    plugin = CustomSkillPlugin()
    spec = {
        "steps": [
            {"call": "dummy.source", "params": {}},
            {
                "call": "dummy.consume_list",
                "params": {},
                "feed": "prev.data.list_val -> list_target",
            },
            {
                "call": "dummy.consume_set",
                "params": {},
                "feed": "prev.data.set_val -> set_target",
            },
            {
                "call": "dummy.consume_obj",
                "params": {},
                "feed": "prev.data.obj_val -> obj_target",
            },
        ]
    }

    plugin._exec_skill(spec, "")

    assert captured["list"] == json.dumps([1, 2, 3])
    assert isinstance(captured["set"], set)
    assert captured["obj"] == json.dumps([1, 2, 3])


def test_custom_skill_executes_pipeline_with_structured_feed() -> None:
    """Verify structured feeds travel through the pipeline as native data."""

    plugin = CustomSkillPlugin()
    spec = {
        "steps": [
            {
                "call": "arith_resonance.run",
                "params": {"N": 23, "Pmax": 19, "steps": 8, "sigma": 0.5, "t": 2.0},
            },
            {
                "call": "physics_bridge.run",
                "params": {
                    "model": "ring",
                    "N": 23,
                    "steps": 8,
                    "tau_min": 0.05,
                    "tau_max": 0.25,
                    "tau_points": 5,
                },
                "feed": "prev.data.probs -> pasted",
            },
        ]
    }

    result = plugin._exec_skill(spec, "unused")

    assert "Skill executed" in result.text
    assert "best_tau" in result.data
    series = result.data["series"]
    spectral = result.data["spectral"]
    assert isinstance(series, list) and isinstance(spectral, list)
    assert len(series) == 8
    assert math.isfinite(result.data["best_tau"])


def test_custom_skill_define_new_skill() -> None:
    """Defining a new skill should persist it to disk."""

    plugin = CustomSkillPlugin()
    params = {"mode": "define new skill", "spec": '{"name": "demo", "steps": []}'}
    result = plugin.run("define", params, {"history": [], "runs": []})
    assert result.data["skill"] == "demo"


def test_custom_skill_define_from_dict() -> None:
    """Skill definitions may be supplied as dictionaries without JSON parsing."""

    plugin = CustomSkillPlugin()
    params = {"mode": "define new skill", "spec": {"name": "dict-demo", "steps": []}}
    result = plugin.run("define", params, {"history": [], "runs": []})
    assert result.data["skill"] == "dict-demo"


def test_custom_skill_invalid_spec_raises() -> None:
    """Invalid JSON should raise a validation error when defining skills."""

    plugin = CustomSkillPlugin()
    with pytest.raises(ValidationError):
        plugin.run("invalid", {"mode": "define new skill", "spec": "{"}, {"history": [], "runs": []})


def test_custom_skill_empty_spec_rejected() -> None:
    """An empty spec string should surface a validation error."""

    plugin = CustomSkillPlugin()
    with pytest.raises(ValidationError):
        plugin.run("invalid", {"mode": "define new skill", "spec": ""}, {"history": [], "runs": []})


def test_custom_skill_unknown_call_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unknown skill steps should surface plugin errors."""

    plugin = CustomSkillPlugin()
    spec = {"name": "bad", "steps": [{"call": "nope.run", "params": {}}]}
    with pytest.raises(PluginError):
        plugin._exec_skill(spec, "user")


def test_custom_skill_ui_params(mock_streamlit) -> None:
    """UI parameter builder should emit default values and list skills."""

    plugin = CustomSkillPlugin()
    params = plugin.ui_params(mock_streamlit)
    assert params["mode"] in {"execute existing skill", "define new skill"}
    assert "spec" in params


def test_custom_skill_requires_selection() -> None:
    """Executing without selecting a skill should raise a validation error."""

    plugin = CustomSkillPlugin()
    with pytest.raises(ValidationError):
        plugin.run("exec", {"mode": "execute existing skill", "chosen": "<none>"}, {})


def test_custom_skill_parse_params_returns_model() -> None:
    """Providing a validated model should avoid re-validation."""

    plugin = CustomSkillPlugin()
    model = CustomSkillParams()
    assert plugin._parse_params(model) is model


def test_custom_skill_feed_missing_key_skips(monkeypatch: pytest.MonkeyPatch) -> None:
    """Feeds with missing data should skip wiring without crashing."""

    monkeypatch.setitem(
        DISPATCH,
        "dummy.source",
        lambda *_args: Result(text="source", data={}),
    )

    captured = {}

    def sink(_user_text, params, _memory):
        captured.update(params)
        return Result(text="sink", data={})

    monkeypatch.setitem(DISPATCH, "dummy.sink", sink)
    plugin = CustomSkillPlugin()
    spec = {
        "steps": [
            {"call": "dummy.source", "params": {}},
            {"call": "dummy.sink", "params": {}, "feed": "prev.data.missing -> pasted"},
        ]
    }
    plugin._exec_skill(spec, "")
    assert "pasted" not in captured


def test_custom_skill_feed_parser_handles_bad_format(monkeypatch: pytest.MonkeyPatch) -> None:
    """Malformed feed strings should be ignored gracefully."""

    monkeypatch.setitem(
        DISPATCH,
        "dummy.source",
        lambda *_args: Result(text="source", data={"value": 1}),
    )
    monkeypatch.setitem(
        DISPATCH,
        "dummy.sink",
        lambda _u, params, _m: Result(text=str(params), data={}),
    )
    plugin = CustomSkillPlugin()
    spec = {
        "steps": [
            {"call": "dummy.source", "params": {}},
            {"call": "dummy.sink", "params": {}, "feed": "not a feed"},
        ]
    }
    plugin._exec_skill(spec, "")


def test_custom_skill_handles_plugin_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plugin errors raised during execution should be surfaced."""

    monkeypatch.setitem(
        DISPATCH,
        "dummy.boom",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(PluginError("boom")),
    )
    plugin = CustomSkillPlugin()
    spec = {"steps": [{"call": "dummy.boom", "params": {}}]}
    with pytest.raises(PluginError):
        plugin._exec_skill(spec, "")


def test_custom_skill_empty_steps_returns_message() -> None:
    """Skills without steps should emit an informative result."""

    plugin = CustomSkillPlugin()
    spec = {"name": "empty", "steps": []}
    result = plugin._exec_skill(spec, "")
    assert "produced no result" in result.text


def test_custom_skill_spec_type_validation() -> None:
    """Non-string/dict spec values should raise validation errors."""

    plugin = CustomSkillPlugin()
    with pytest.raises(ValidationError):
        plugin.run("define", {"mode": "define new skill", "spec": [1, 2, 3]}, {"history": [], "runs": []})


def test_custom_skill_missing_saved_skill(monkeypatch: pytest.MonkeyPatch) -> None:
    """Attempting to execute a non-existent skill should raise a validation error."""

    plugin = CustomSkillPlugin()
    monkeypatch.setattr(
        "ares.plugins.custom_skill.load_skills",
        lambda: {"skills": {}},
    )
    with pytest.raises(ValidationError):
        plugin.run(
            "exec",
            {"mode": "execute existing skill", "chosen": "ghost"},
            {"history": [], "runs": []},
        )


def test_custom_skill_run_executes_saved_skill(monkeypatch: pytest.MonkeyPatch) -> None:
    """Executing a saved skill should delegate to ``_exec_skill`` and return the result."""

    plugin = CustomSkillPlugin()
    fake_skill = {"steps": []}
    monkeypatch.setattr(
        "ares.plugins.custom_skill.load_skills",
        lambda: {"skills": {"demo": fake_skill}},
    )
    monkeypatch.setattr("ares.plugins.custom_skill.save_skills", lambda skills: None)

    expected = Result(text="ran", data={"ok": True})
    called = {}

    def fake_exec(spec, user_text):
        called["spec"] = spec
        called["user_text"] = user_text
        return expected

    monkeypatch.setattr(plugin, "_exec_skill", fake_exec)

    result = plugin.run(
        "question",
        {"mode": "execute existing skill", "chosen": "demo"},
        {"history": [], "runs": []},
    )

    assert result is expected
    assert called["spec"] is fake_skill
    assert called["user_text"] == "question"
