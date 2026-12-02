"""METARGON NEST — application-owned persistence.

Storage lives in a dedicated per-user directory (or ``METARGON_NEST_HOME``).
On first use, root-level files from the legacy ``<repo>/.nest/`` directory
are copied there; the originals remain in place. Only NEST writes to the new
directory. Learned Academy memory is stored via the agent's own
``save_state()/load_state()`` (checkpoint serialization), never reconstructed
or invented.

Two files are kept:
- ``agent_state.json``  — the agent checkpoint (memory, RNG, counters).
- ``session_meta.json`` — NEST session metadata (challenge, episode stats),
  which is *conversational/administrative*, not learned memory.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional
import uuid

from academy.agents.metargon_agent import MetargonAcademyAgent
from .persistence import durable_replace, sync_directory, sync_file

AGENT_STATE = "agent_state.json"
SESSION_META = "session_meta.json"
MIN_AGENT_KEYS = {"seed", "rng", "memory", "steps", "episodes"}


def _jsonable(obj):
    """Recursively convert non-JSON types to JSON-safe forms.

    Tuple dict keys become ``repr`` strings (restored by ``_unjsonable``);
    tuple/set VALUES become lists. The student's checkpoint semantics are
    unchanged — only the file encoding differs.
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(k, tuple):
                out[repr(k)] = _jsonable(v)
            else:
                out[k] = _jsonable(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, frozenset):
        return sorted((_jsonable(v) for v in obj), key=repr)
    if isinstance(obj, set):
        return sorted((_jsonable(v) for v in obj), key=repr)
    return obj


def _unjsonable(obj, preserve_str_keys=False):
    """Restore the in-memory shapes the Academy loader expects (tuple dict
    keys that were stored as repr strings). ``preserve_str_keys`` keeps
    string keys untouched (used for plan_cache which the loader re-evals)."""
    import ast
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if preserve_str_keys:
                out[k] = _unjsonable(v, preserve_str_keys=True)
                continue
            if k in ("plan_cache", "goal_infeasible"):
                out[k] = _unjsonable(v, preserve_str_keys=True)
                continue
            if isinstance(k, str):
                try:
                    parsed = ast.literal_eval(k)
                except Exception:
                    parsed = None
                if isinstance(parsed, tuple):
                    out[parsed] = _unjsonable(v)
                    continue
            out[k] = _unjsonable(v)
        return out
    if isinstance(obj, list):
        return [_unjsonable(v, preserve_str_keys) for v in obj]
    return obj


class NestStorage:
    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root else self._default_root()
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _default_root() -> Path:
        env = os.environ.get("METARGON_NEST_HOME")
        if env:
            return Path(env)
        if os.name == "nt":
            data_home = Path(os.environ.get(
                "LOCALAPPDATA", Path.home() / "AppData" / "Local"))
            root = data_home / "Metargon" / "nest"
        else:
            data_home = Path(os.environ.get(
                "XDG_DATA_HOME", Path.home() / ".local" / "share"))
            root = data_home / "metargon" / "nest"

        legacy_root = Path(__file__).resolve().parent.parent / ".nest"
        migration_marker = root.parent / ".nest-legacy-copied-v1"
        if root.exists():
            if legacy_root.is_dir() and not migration_marker.exists():
                NestStorage._write_migration_marker(migration_marker)
            return root
        if migration_marker.exists():
            return root
        if legacy_root.is_dir():
            NestStorage._copy_legacy_root_files(legacy_root, root)
            NestStorage._write_migration_marker(migration_marker)
        return root

    @staticmethod
    def _write_migration_marker(marker: Path) -> None:
        temporary = marker.with_name(
            f".{marker.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text("Legacy NEST files were copied once.\n",
                                 encoding="utf-8")
            durable_replace(temporary, marker)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    @staticmethod
    def _copy_legacy_root_files(legacy_root: Path, root: Path) -> None:
        """Copy legacy application files without moving or copying research dirs."""
        root.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(
            prefix=f".{root.name}.migration-", dir=root.parent))
        try:
            for source in legacy_root.iterdir():
                if source.is_file() and not source.is_symlink():
                    staged_file = staging / source.name
                    shutil.copy2(source, staged_file)
                    sync_file(staged_file)
            sync_directory(staging)
            try:
                os.replace(staging, root)
                sync_directory(root.parent)
            except OSError:
                # Another process may have completed the one-time copy first.
                if not root.is_dir():
                    raise
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    # -- compatibility checks --------------------------------------------
    @staticmethod
    def agent_state_compatible(state: dict) -> tuple[bool, str]:
        missing = [k for k in MIN_AGENT_KEYS if k not in state]
        if missing:
            return False, f"checkpoint missing required keys: {missing}"
        mem = state.get("memory")
        if not isinstance(mem, dict):
            return False, "checkpoint memory section missing"
        return True, "ok"

    # -- save / restore / clear ------------------------------------------
    def save(self, agent: MetargonAcademyAgent, meta: dict) -> dict:
        state = agent.save_state()
        ok, why = self.agent_state_compatible(state)
        if not ok:
            raise ValueError(f"refusing to save incompatible checkpoint: {why}")
        agent_path = self.root / AGENT_STATE
        tmp = agent_path.with_name(f".{agent_path.name}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(_jsonable(state)), encoding="utf-8")
        durable_replace(tmp, agent_path)
        meta_path = self.root / SESSION_META
        meta_tmp = meta_path.with_name(f".{meta_path.name}.{uuid.uuid4().hex}.tmp")
        meta_tmp.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        durable_replace(meta_tmp, meta_path)
        return {"saved": True, "agent_state": str(agent_path),
                "meta": str(meta_path)}

    def restore(self, agent: MetargonAcademyAgent) -> Optional[dict]:
        agent_path = self.root / AGENT_STATE
        if not agent_path.exists():
            return None
        try:
            state = json.loads(agent_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        ok, why = self.agent_state_compatible(state)
        if not ok:
            raise ValueError(f"checkpoint incompatible: {why}")
        agent.load_state(_unjsonable(state))
        meta_path = self.root / SESSION_META
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                meta = {}
        return meta

    def clear(self):
        for name in (AGENT_STATE, SESSION_META):
            p = self.root / name
            if p.exists():
                p.unlink()

    def checkpoint_info(self) -> dict:
        agent_path = self.root / AGENT_STATE
        if not agent_path.exists():
            return {"exists": False}
        size = agent_path.stat().st_size
        try:
            state = json.loads(agent_path.read_text(encoding="utf-8"))
        except Exception:
            return {"exists": True, "size": size, "compatible": False}
        ok, why = self.agent_state_compatible(state)
        return {
            "exists": True,
            "size": size,
            "compatible": ok,
            "reason": why,
            "episodes": state.get("episodes"),
            "steps": state.get("steps"),
            "generated": state.get("memory", {}).get("generated"),
        }
