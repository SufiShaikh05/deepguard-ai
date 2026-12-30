"""Compare the installed packages with the tested lock file."""

from __future__ import annotations

import re
from importlib import metadata
from pathlib import Path

from packaging.markers import Marker
from packaging.version import Version

LOCK_FILE = Path(__file__).resolve().parents[1] / "requirements-eval.lock.txt"
_PIN = re.compile(r"^([A-Za-z0-9._-]+)==([^\s;\\]+)\s*(?:;\s*([^\\]+?))?\s*\\?$")


def locked_versions(lock_file: Path) -> dict[str, str]:
    """Pins that apply to this interpreter and operating system."""
    pins = {}
    for line in Path(lock_file).read_text(encoding="utf-8").splitlines():
        match = _PIN.match(line)
        if match and (not match[3] or Marker(match[3]).evaluate()):
            pins[match[1]] = match[2]
    return pins


def check_lock(lock_file: Path) -> dict:
    if not Path(lock_file).is_file():
        return {"matches": False, "packages_checked": 0, "mismatches": {"lock file": "missing"}}
    pins, mismatches = locked_versions(lock_file), {}
    for name, wanted in pins.items():
        try:
            found = metadata.version(name)
        except metadata.PackageNotFoundError:
            mismatches[name] = f"locked {wanted}, not installed"
            continue
        # A local build tag such as +cpu is not a different release.
        if Version(found).public != Version(wanted).public:
            mismatches[name] = f"locked {wanted}, installed {found}"
    return {"matches": bool(pins) and not mismatches, "packages_checked": len(pins),
            "mismatches": mismatches}
