# SPDX-License-Identifier: GPL-3.0-only
"""Human-maintainer CLI to seal tests/unit/fitting_golden.json SHA-256 digests.

Automated AI agents (including Claude Code) must NEVER run this script without explicit human approval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "tests" / "unit" / "fitting_golden.json"

SEALED_FILES = [
    "src/mrelay/fitting/__init__.py",
    "src/mrelay/fitting/robust_lm.py",
    "src/mrelay/fitting/surface_opt.py",
    "src/mrelay/fitting/topology.py",
    "src/mrelay/fitting/turnaround.py",
    "tests/unit/test_fitting_guard.py",
]

HOOK_FILES = [
    "src/mrelay/lookdev/picture_camera.py",
    "src/mrelay/character/plate.py",
    "src/mrelay/character/head.py",
    "src/mrelay/character/trace.py",
]

HOOK_RE = re.compile(
    r"^[ \t]*# PROTECTED-FITTING-HOOK: BEGIN ([A-Za-z0-9_]+)\n(.*?)^[ \t]*# PROTECTED-FITTING-HOOK: END \1$",
    re.MULTILINE | re.DOTALL,
)


def normalized_sha256(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def extract_hooks(rel_path: str) -> dict[str, str]:
    text = (ROOT / rel_path).read_text(encoding="utf-8").replace("\r\n", "\n")
    found: dict[str, str] = {}
    for match in HOOK_RE.finditer(text):
        name = match.group(1)
        found[f"{rel_path}::{name}"] = normalized_sha256(match.group(0))
    return found


def compute_seal() -> dict[str, object]:
    file_hashes = {rel: normalized_sha256((ROOT / rel).read_text(encoding="utf-8")) for rel in SEALED_FILES}
    hook_hashes: dict[str, str] = {}
    for rel in HOOK_FILES:
        hooks = extract_hooks(rel)
        if not hooks:
            raise RuntimeError(f"No PROTECTED-FITTING-HOOK markers found in {rel}")
        hook_hashes.update(hooks)
    return {
        "schema_version": 1,
        "maintainer_policy": "Human-reviewed seal only. Automated agents must not modify or reseal.",
        "sealed_files": file_hashes,
        "sealed_hooks": hook_hashes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reseal fitting_golden.json after human review.")
    parser.add_argument(
        "--i-am-human-maintainer",
        action="store_true",
        help="Confirm explicit human maintainer authorization to update the golden seal.",
    )
    args = parser.parse_args(argv)
    if not args.i_am_human_maintainer:
        print(
            "Refusing to reseal without --i-am-human-maintainer. "
            "Automated agents must not overwrite fitting_golden.json.",
            file=sys.stderr,
        )
        return 2
    payload = compute_seal()
    GOLDEN_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Sealed {len(payload['sealed_files'])} files, {len(payload['sealed_hooks'])} hooks -> {GOLDEN_PATH}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
