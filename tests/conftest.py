"""Shared pytest configuration, fixtures, and helpers for the ARES suite."""

from __future__ import annotations

import os
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import pytest

from hypothesis import HealthCheck, settings

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ares import core as core_module  # noqa: E402
from ares import task_manager as task_module  # noqa: E402
from ares.core import SolverEngine  # noqa: E402
from ares.plugins.arith_resonance import ArithmeticResonancePlugin  # noqa: E402
from ares.plugins.physics_bridge import PhysicsBridgePlugin  # noqa: E402
from ares.plugins.symbolic_math import SymbolicMathPlugin  # noqa: E402


settings.register_profile(
    "ci",
    deadline=None,
    max_examples=int(os.getenv("HYPOTHESIS_MAX_EXAMPLES", "25")),
    suppress_health_check=(HealthCheck.too_slow,),
)
settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "ci"))


def pytest_collection_modifyitems(config: pytest.Config, items: List[pytest.Item]) -> None:
    """Ensure serially-marked tests do not execute in parallel under xdist."""

    try:
        mark_serial = pytest.mark.xdist_group  # type: ignore[attr-defined]
    except AttributeError:  # pragma: no cover - xdist not installed
        return
    for item in items:
        if "serial" in item.keywords:
            item.add_marker(mark_serial("serial"))


@pytest.fixture(autouse=True)
def _isolate_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Force data persistence paths into a temporary directory per test."""

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(core_module, "DATA_DIR", data_dir, raising=False)
    monkeypatch.setattr(core_module, "MEM_PATH", data_dir / "memory.json", raising=False)
    monkeypatch.setattr(core_module, "SKILLS_PATH", data_dir / "skills.json", raising=False)
    monkeypatch.setattr(task_module, "DATA_DIR", data_dir, raising=False)


@pytest.fixture(scope="session")
def arithmetic_plugin() -> ArithmeticResonancePlugin:
    """Provide a shared arithmetic resonance plugin instance for tests."""

    return ArithmeticResonancePlugin()


@pytest.fixture(scope="session")
def physics_plugin() -> PhysicsBridgePlugin:
    """Provide a shared physics bridge plugin instance for tests."""

    return PhysicsBridgePlugin()


@pytest.fixture(scope="session")
def symbolic_plugin() -> SymbolicMathPlugin:
    """Provide a shared symbolic math plugin instance for tests."""

    return SymbolicMathPlugin()


@pytest.fixture()
def solver_engine() -> SolverEngine:
    """Yield a solver engine wired to the temporary test configuration."""

    engine = SolverEngine()
    yield engine


@pytest.fixture(scope="session")
def arithmetic_params() -> Dict[str, Any]:
    """Return a representative arithmetic resonance parameter combination."""

    return {"steps": 16, "N": 101, "Pmax": 43, "sigma": 0.5, "t": 4.0}


@pytest.fixture(scope="session")
def physics_params() -> Dict[str, Any]:
    """Return physics bridge defaults compatible with arithmetic output."""

    return {
        "target": "custom numeric series",
        "model": "ring",
        "N": 101,
        "steps": 16,
        "tau_min": 0.05,
        "tau_max": 0.75,
        "tau_points": 25,
    }


@pytest.fixture(scope="session")
def symbolic_expression() -> str:
    """Provide a stable symbolic expression for symbolic math tests."""

    return "sin(x)**2 + cos(x)**2"


class MockStreamlit:
    """Minimal mock of the Streamlit API used by plugin UI builders."""

    def __init__(self) -> None:
        self.calls: deque[tuple[str, tuple[Any, ...], Mapping[str, Any]]] = deque()

    def _record(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.calls.append((name, args, dict(kwargs)))

    def subheader(self, label: str) -> None:
        self._record("subheader", label)

    def number_input(self, label: str, *, value: Any, **kwargs: Any) -> Any:
        self._record("number_input", label, value, **kwargs)
        return value

    def slider(
        self,
        label: str,
        min_value: Any,
        max_value: Any,
        value: Any,
        step: Any,
    ) -> Any:
        self._record("slider", label, min_value, max_value, value, step)
        return value

    def selectbox(
        self,
        label: str,
        options: Sequence[Any],
        index: int = 0,
        format_func: Any = None,
        **kwargs: Any,
    ) -> Any:
        self._record("selectbox", label, tuple(options), index, **kwargs)
        choice = options[index]
        return format_func(choice) if callable(format_func) else choice

    def text_area(self, label: str, value: str = "", **kwargs: Any) -> str:
        self._record("text_area", label, value, **kwargs)
        return value

    def text_input(self, label: str, value: str = "", **kwargs: Any) -> str:
        self._record("text_input", label, value, **kwargs)
        return value


@pytest.fixture()
def mock_streamlit() -> MockStreamlit:
    """Fixture exposing a Streamlit-like mock to drive UI renderers."""

    return MockStreamlit()
