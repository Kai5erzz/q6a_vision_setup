"""Runtime configuration manager with validation and hot-reload.

Allows changing detector and runtime parameters at runtime via:
  - Dashboard sliders (web UI)
  - API endpoint (POST /api/config)
  - Config file watch (auto-reload on change)

Thread-safe: parameters can be read from any thread.
"""

import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


class ParamDef:
    """Definition of a tunable parameter."""

    def __init__(self, key: str, label: str, kind: str = "float",
                 min_val: float = 0, max_val: float = 100,
                 step: float = 1, default: Any = None,
                 choices: Optional[List[str]] = None,
                 description: str = ""):
        self.key = key
        self.label = label
        self.kind = kind  # "float", "int", "bool", "choice"
        self.min_val = min_val
        self.max_val = max_val
        self.step = step
        self.default = default
        self.choices = choices or []
        self.description = description

    def validate(self, value: Any) -> Any:
        """Validate and coerce a value."""
        if self.kind == "float":
            v = float(value)
            return max(self.min_val, min(self.max_val, v))
        elif self.kind == "int":
            v = int(float(value))
            return max(int(self.min_val), min(int(self.max_val), v))
        elif self.kind == "bool":
            return bool(value)
        elif self.kind == "choice":
            if str(value) in self.choices:
                return str(value)
            return self.default
        return value

    def to_dict(self) -> dict:
        d = {
            "key": self.key,
            "label": self.label,
            "kind": self.kind,
            "description": self.description,
        }
        if self.kind in ("float", "int"):
            d["min"] = self.min_val
            d["max"] = self.max_val
            d["step"] = self.step
        if self.kind == "choice":
            d["choices"] = self.choices
        return d


class ConfigManager:
    """Runtime configuration manager.

    Usage:
        cm = ConfigManager()
        cm.register(ParamDef("h_min", "H min", "int", 0, 180, 1, 22))
        cm.register(ParamDef("conf", "Confidence", "float", 0.01, 1.0, 0.01, 0.35))

        # Set value
        cm.set("h_min", 30)

        # Get value
        h = cm.get("h_min")

        # Get all for API
        schema = cm.schema()
        values = cm.values()
    """

    def __init__(self, on_change: Optional[Callable[[str, Any, Any], None]] = None):
        self._params: Dict[str, ParamDef] = {}
        self._values: Dict[str, Any] = {}
        self._lock = threading.RLock()
        self._on_change = on_change
        self._history: List[dict] = []

    def register(self, param: ParamDef):
        """Register a parameter definition."""
        with self._lock:
            self._params[param.key] = param
            if param.key not in self._values:
                self._values[param.key] = param.default

    def register_many(self, params: List[ParamDef]):
        for p in params:
            self.register(p)

    def get(self, key: str, default: Any = None) -> Any:
        """Get current parameter value (thread-safe)."""
        with self._lock:
            return self._values.get(key, default)

    def set(self, key: str, value: Any) -> Tuple[bool, str]:
        """Set a parameter value with validation. Returns (ok, message)."""
        with self._lock:
            if key not in self._params:
                return False, f"unknown parameter: {key}"
            param = self._params[key]
            old = self._values.get(key)
            try:
                validated = param.validate(value)
            except (ValueError, TypeError) as e:
                return False, f"invalid value for {key}: {e}"
            self._values[key] = validated
            self._history.append({
                "ts": time.time(), "key": key,
                "old": old, "new": validated,
            })
            if len(self._history) > 200:
                self._history = self._history[-100:]
            if self._on_change and old != validated:
                try:
                    self._on_change(key, old, validated)
                except Exception:
                    pass
            return True, f"{key} = {validated}"

    def set_many(self, updates: Dict[str, Any]) -> List[Tuple[bool, str]]:
        """Set multiple parameters at once."""
        results = []
        for key, value in updates.items():
            results.append(self.set(key, value))
        return results

    def values(self) -> Dict[str, Any]:
        """Get all current values."""
        with self._lock:
            return dict(self._values)

    def schema(self) -> List[dict]:
        """Get parameter schema for UI generation."""
        with self._lock:
            result = []
            for key, param in self._params.items():
                d = param.to_dict()
                d["value"] = self._values.get(key, param.default)
                result.append(d)
            return result

    def history(self, n: int = 20) -> List[dict]:
        with self._lock:
            return list(self._history[-n:])

    def load_from_file(self, path: str) -> int:
        """Load config values from a JSON file. Returns count of updates."""
        if not os.path.isfile(path):
            return 0
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        count = 0
        for key, value in data.items():
            ok, _ = self.set(key, value)
            if ok:
                count += 1
        return count

    def save_to_file(self, path: str):
        """Save current config values to a JSON file."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.values(), f, indent=2)
