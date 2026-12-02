"""Small, standard-library-only resource profiles for local Lora models."""
from __future__ import annotations

import os
from pathlib import Path


GIB = 1024 ** 3


def _cgroup_available_memory_bytes() -> int | None:
    """Read this process's Linux cgroup v1/v2 memory limits and ancestors."""
    root = Path("/sys/fs/cgroup")
    memberships = []
    try:
        for line in Path("/proc/self/cgroup").read_text(
                encoding="ascii").splitlines():
            _, controllers, relative = line.split(":", 2)
            if not relative.startswith("/"):
                continue
            parts = Path(relative.lstrip("/")).parts
            if any(part in (".", "..") for part in parts):
                continue
            if not controllers:
                memberships.append((root.joinpath(*parts), False))
            elif "memory" in controllers.split(","):
                memberships.append((root / "memory").joinpath(*parts), True)
    except (OSError, UnicodeError, ValueError):
        pass

    # Some cgroup namespaces expose the process directory as the mount root,
    # so retain direct mount-root candidates as a fallback.
    memberships.extend(((root, False), (root / "memory", True)))
    remaining = []
    seen = set()
    for process_group, is_v1 in memberships:
        mount_root = root / "memory" if is_v1 else root
        current = process_group
        while current == mount_root or mount_root in current.parents:
            marker = (is_v1, current)
            if marker in seen:
                current = current.parent
                continue
            seen.add(marker)
            if is_v1:
                limit_path = current / "memory.limit_in_bytes"
                usage_path = current / "memory.usage_in_bytes"
            else:
                limit_path = current / "memory.max"
                usage_path = current / "memory.current"
            try:
                limit_text = limit_path.read_text(encoding="ascii").strip()
                if limit_text == "max":
                    current = current.parent
                    continue
                limit = int(limit_text)
                usage = int(usage_path.read_text(encoding="ascii").strip())
            except (OSError, UnicodeError, ValueError):
                current = current.parent
                continue
            # cgroup v1 represents "unlimited" with a very large sentinel.
            if 0 < limit < (1 << 60):
                remaining.append(max(0, limit - usage))
            current = current.parent
    return min(remaining) if remaining else None


def available_memory_bytes() -> int | None:
    """Return currently available physical RAM when the OS reports it."""
    try:
        if os.name == "nt":
            import ctypes

            class _MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatus()
            status.dwLength = ctypes.sizeof(_MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys)
            return None
        try:
            pages = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            host_available = int(pages) * int(page_size)
        except (OSError, ValueError):
            host_available = None
        cgroup_available = _cgroup_available_memory_bytes()
        if host_available is None:
            return cgroup_available
        if cgroup_available is None:
            return host_available
        return min(host_available, cgroup_available)
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def managed_model_profile(available_memory: int | None) -> tuple[int, int, int, int]:
    """Choose llama.cpp settings; unknown RAM uses the smallest profile."""
    cpu_threads = max(1, min(4, (os.cpu_count() or 2) // 2))
    if available_memory is None:
        return 512, 1, 64, 16
    if available_memory < 2 * GIB:
        return 512, 1, 64, 16
    if available_memory < 4 * GIB:
        return 1024, min(cpu_threads, 2), 128, 32
    if available_memory < 8 * GIB:
        return 1536, min(cpu_threads, 3), 256, 64
    return 2048, cpu_threads, 512, 128


def training_profile(available_memory: int | None) -> str:
    """Use the micro scratch brain below 4 GiB available RAM or when unknown."""
    if available_memory is not None and available_memory >= 4 * GIB:
        return "standard"
    return "micro"


def preferred_checkpoint_names(
        available_memory: int | None = None) -> tuple[str, str]:
    """Return checkpoint names in the order that best fits current free RAM."""
    profile = training_profile(
        available_memory_bytes() if available_memory is None else available_memory)
    if profile == "micro":
        return "lora-brain-micro.pt", "lora-brain.pt"
    return "lora-brain.pt", "lora-brain-micro.pt"


def find_local_checkpoint(root: str | Path,
                          available_memory: int | None = None) -> Path | None:
    """Find the best-fitting known checkpoint, falling back if it is absent."""
    root = Path(root)
    for name in preferred_checkpoint_names(available_memory):
        path = root / name
        if path.is_file():
            return path
    return None
