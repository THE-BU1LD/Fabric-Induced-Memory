from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

ALLOWED = {
    "Apache Software License",
    "Apache-2.0",
    "BSD License",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "MIT",
    "MIT License",
    "Python Software Foundation License",
}

SCANNER_TIMEOUT_SECONDS = 60


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object field")
        result[key] = value
    return result


def _invalid_constant(value: str) -> object:
    raise ValueError("Nonstandard JSON number: " + value)


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("JSON number exceeds finite floating-point range")
    return parsed


def license_is_allowed(value: object) -> bool:
    """Accept exact existing labels or AND/OR groups of already allowed IDs.

    This deliberately does not choose an approved OR branch while ignoring an
    unapproved alternative. Every leaf must already be in ALLOWED. Exceptions,
    custom references and unrecognized aliases still require explicit review.
    The parser checks a bounded subset of SPDX syntax, not legal compatibility.
    """
    if not isinstance(value, str):
        return False
    if value in ALLOWED:
        return True
    if len(value) > 4096 or "\n" in value or "\r" in value:
        return False
    tokens = re.findall(r"\(|\)|[^\s()]+", value)
    if not tokens:
        return False
    expect_operand = True
    depth = 0
    for token in tokens:
        if expect_operand:
            if token == "(":
                depth += 1
            elif token in ALLOWED:
                expect_operand = False
            else:
                return False
        elif token in {"AND", "OR"}:
            expect_operand = True
        elif token == ")" and depth:
            depth -= 1
        else:
            return False
    return not expect_operand and depth == 0


def classify_scanner_output(raw: str) -> dict[str, object]:
    """Fail closed when the scanner has not supplied a usable package inventory."""
    try:
        packages = json.loads(
            raw,
            object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
            parse_float=_finite_float,
        )
    except (ValueError, RecursionError):
        return {
            "status": "BLOCKED_SCANNER_OUTPUT_INVALID",
            "reason": "Scanner output is not valid JSON",
        }
    if not isinstance(packages, list) or not packages:
        return {
            "status": "BLOCKED_SCANNER_OUTPUT_INVALID",
            "reason": "Scanner output must be a nonempty package list",
        }
    if any(
        not isinstance(item, dict)
        or not isinstance(item.get("Name"), str)
        or not item["Name"].strip()
        or not isinstance(item.get("Version"), str)
        or not item["Version"].strip()
        for item in packages
    ):
        return {
            "status": "BLOCKED_SCANNER_OUTPUT_INVALID",
            "reason": "Every package must have a nonempty Name and Version",
        }
    blocked = [item for item in packages if not license_is_allowed(item.get("License"))]
    return {
        "status": "PASS" if not blocked else "BLOCKED_LICENSE_REVIEW",
        "packages": packages,
        "blocked": blocked,
        "allowed_licenses": sorted(ALLOWED),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path("results/license-scan.json")
    )
    arguments = parser.parse_args()
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "piplicenses", "--format=json"],
            capture_output=True,
            text=True,
            check=False,
            timeout=SCANNER_TIMEOUT_SECONDS,
        )
    except (OSError, UnicodeError, subprocess.TimeoutExpired) as error:
        payload = {
            "status": "BLOCKED_SCANNER_UNAVAILABLE",
            "reason": "Scanner process failed: " + type(error).__name__,
        }
    else:
        if completed.returncode != 0:
            payload = {
                "status": "BLOCKED_SCANNER_UNAVAILABLE",
                "stderr": completed.stderr[-2000:],
            }
        else:
            payload = classify_scanner_output(completed.stdout)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(json.dumps({"status": payload["status"], "output": str(arguments.output)}))
    raise SystemExit(0 if payload["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
