"""Per-mode local persistence for user-tuned cup transfer panel parameters."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
import threading

_FILE_LOCK = threading.Lock()


def _validate_pitch(val) -> float | None:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    if v == 0.0 or 20.0 <= v <= 75.0:
        return v
    return None


def _float_in(lo: float, hi: float):
    def _check(val) -> float | None:
        try:
            v = float(val)
        except (TypeError, ValueError):
            return None
        if math.isfinite(v) and lo <= v <= hi:
            return v
        return None
    return _check


def _validate_bool(val) -> bool | None:
    if isinstance(val, bool):
        return val
    return None


PERSISTED_VALIDATORS = {
    "grasp_pitch_deg": _validate_pitch,
    "grasp_radial_offset_m": _float_in(-0.035, 0.050),
    "grasp_z_offset_m": _float_in(-0.05, 0.12),
    "place_z_offset_m": _float_in(-0.05, 0.12),
    "grasp_close_margin_m": _float_in(0.0, 0.025),
    "motion_speed_scale": _float_in(0.5, 2.5),
    "serve_z_offset_m": _float_in(-0.08, 0.08),
    "move_step_m": _float_in(0.03, 0.20),
    "mouth_safety_distance_m": _float_in(0.06, 0.18),
    "auto_locate_head_before_serve": _validate_bool,
}


def sanitize_settings(raw: dict) -> dict:
    if not isinstance(raw, dict):
        return {}
    clean = {}
    for key, validator in PERSISTED_VALIDATORS.items():
        if key not in raw:
            continue
        val = validator(raw[key])
        if val is not None:
            clean[key] = val
    return clean


def _read_store(path: Path) -> dict:
    if not path.is_file():
        return {"profiles": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"profiles": {}}
    if not isinstance(data, dict):
        return {"profiles": {}}
    profiles = data.get("profiles")
    if not isinstance(profiles, dict):
        return {"profiles": {}}
    return {"profiles": dict(profiles)}


def load_profile_settings(path: str | Path, profile: str) -> dict:
    if not path or not profile:
        return {}
    p = Path(path)
    with _FILE_LOCK:
        store = _read_store(p)
    return sanitize_settings(store["profiles"].get(profile, {}))


def save_profile_settings(path: str | Path, profile: str, updates: dict) -> bool:
    if not path or not profile or not updates:
        return False
    clean_updates = sanitize_settings(updates)
    if not clean_updates:
        return False
    p = Path(path)
    with _FILE_LOCK:
        store = _read_store(p)
        existing = sanitize_settings(store["profiles"].get(profile, {}))
        merged = dict(existing)
        changed = False
        for key, val in clean_updates.items():
            prev = merged.get(key)
            if isinstance(val, float) and isinstance(prev, (int, float)):
                if abs(val - float(prev)) <= 1e-9:
                    continue
            elif prev == val:
                continue
            merged[key] = val
            changed = True
        if not changed:
            return False
        store["profiles"][profile] = merged
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(store, fh, indent=2, ensure_ascii=False, sort_keys=True)
                fh.write("\n")
            os.replace(tmp_name, p)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    return True
