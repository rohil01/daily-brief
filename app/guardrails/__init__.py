"""Auto-imports every module in this folder so each @guardrail registers itself.

To add a guard: drop a new .py file here with one @guardrail-decorated function. Nothing else to edit.
"""

import importlib
import pkgutil

from app.guardrails.base import REGISTRY, GuardrailBlocked, GuardResult, guardrail, run

for _mod in pkgutil.iter_modules(__path__):
    if _mod.name != "base":
        importlib.import_module(f"{__name__}.{_mod.name}")

__all__ = ["REGISTRY", "GuardResult", "GuardrailBlocked", "guardrail", "run"]
