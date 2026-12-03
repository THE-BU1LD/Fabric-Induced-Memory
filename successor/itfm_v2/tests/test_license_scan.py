"""Regressions for the external package-inventory boundary; no model execution."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCANNER_PATH = Path(
    os.environ.get(
        "FIM_SCANNER",
        str(Path(__file__).resolve().parents[1] / "scripts" / "scan_licenses.py"),
    )
)
SPEC = importlib.util.spec_from_file_location(
    "fim_license_scan_under_test", SCANNER_PATH
)
assert SPEC is not None and SPEC.loader is not None
SCANNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCANNER)


def record(license_text: object) -> dict[str, object]:
    return {"Name": "fixture", "Version": "1.0", "License": license_text}


class LicenseScanTests(unittest.TestCase):
    def scan(self, raw: str, returncode: int = 0) -> tuple[int, dict[str, object]]:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "scan.json"
            result = SimpleNamespace(
                returncode=returncode, stdout=raw, stderr="fixture scanner error"
            )
            with (
                patch.object(
                    SCANNER.sys, "argv", ["scan_licenses", "--output", str(output)]
                ),
                patch.object(SCANNER.subprocess, "run", return_value=result),
                patch("builtins.print"),
                self.assertRaises(SystemExit) as caught,
            ):
                SCANNER.main()
            self.assertTrue(output.is_file())
            return caught.exception.code, json.loads(output.read_text())

    def check_license(self, license_text: object, expected: str) -> None:
        item = record(license_text)
        code, payload = self.scan(json.dumps([item]))
        self.assertEqual(payload["status"], expected)
        self.assertEqual(code, 0 if expected == "PASS" else 1)
        self.assertEqual(payload["packages"], [item])
        self.assertEqual(payload["blocked"], [] if code == 0 else [item])

    def test_existing_allowed_labels_remain_allowed(self) -> None:
        for license_text in sorted(SCANNER.ALLOWED):
            with self.subTest(license=license_text):
                self.check_license(license_text, "PASS")

    def test_existing_packaging_expression_is_allowed(self) -> None:
        self.check_license("Apache-2.0 OR BSD-2-Clause", "PASS")

    def test_approved_combinations_are_allowed(self) -> None:
        for text in [
            "MIT AND BSD-3-Clause",
            "(Apache-2.0 OR BSD-2-Clause) AND MIT",
            "MIT OR (BSD-2-Clause AND Apache-2.0)",
            "(MIT)",
            "((MIT))",
            "(MIT)OR(BSD-2-Clause)",
            " MIT ",
        ]:
            with self.subTest(license=text):
                self.check_license(text, "PASS")

    def test_unknown_or_unapproved_alternative_stays_blocked(self) -> None:
        for text in [
            "UNKNOWN",
            "MIT OR UNKNOWN",
            "MIT OR GPL-3.0-only",
            "MIT AND GPL-3.0-only",
            "(MIT OR GPL-3.0-only) AND BSD-3-Clause",
            "MIT OR (BSD-3-Clause AND UNKNOWN)",
            "MIT WITH Classpath-exception-2.0",
            "LicenseRef-MIT",
            "MIT+",
            "PSF-2.0",
            "Mozilla Public License 2.0 (MPL 2.0)",
            "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0",
        ]:
            with self.subTest(license=text):
                self.check_license(text, "BLOCKED_LICENSE_REVIEW")

    def test_invalid_expression_stays_blocked(self) -> None:
        for text in [
            "",
            " ",
            "()",
            "MIT AND",
            "OR MIT",
            "MIT BSD-3-Clause",
            "MIT (BSD-3-Clause)",
            "(MIT",
            "MIT)",
            "MIT AND OR BSD-3-Clause",
            "MIT / BSD-3-Clause",
            "MIT;BSD-3-Clause",
            "MIT\nOR BSD-3-Clause",
            "MIT\rOR BSD-3-Clause",
            "MIT or BSD-3-Clause",
            "MIT AND ()",
            "MIT XOR BSD-3-Clause",
            "(" * 4097 + "MIT" + ")" * 4097,
        ]:
            with self.subTest(license=text):
                self.check_license(text, "BLOCKED_LICENSE_REVIEW")

    def test_non_string_license_stays_blocked(self) -> None:
        for value in [None, 1, True, ["MIT"], {"license": "MIT"}]:
            with self.subTest(license=value):
                self.check_license(value, "BLOCKED_LICENSE_REVIEW")

    def test_missing_license_stays_blocked(self) -> None:
        item = {"Name": "fixture", "Version": "1.0"}
        code, payload = self.scan(json.dumps([item]))
        self.assertEqual(code, 1)
        self.assertEqual(payload["status"], "BLOCKED_LICENSE_REVIEW")
        self.assertEqual(payload["blocked"], [item])

    def test_recorded_blockers_remain_and_duplicates_are_retained(self) -> None:
        items = [
            {"Name": "fim-sota", "Version": "0.1.0", "License": "UNKNOWN"},
            {"Name": "fim-sota", "Version": "0.1.0", "License": "UNKNOWN"},
            {
                "Name": "numpy",
                "Version": "2.4.4",
                "License": "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0",
            },
            {
                "Name": "packaging",
                "Version": "26.3",
                "License": "Apache-2.0 OR BSD-2-Clause",
            },
            {
                "Name": "pathspec",
                "Version": "1.1.1",
                "License": "Mozilla Public License 2.0 (MPL 2.0)",
            },
            {"Name": "typing_extensions", "Version": "4.16.0", "License": "PSF-2.0"},
        ]
        code, payload = self.scan(json.dumps(items))
        self.assertEqual(code, 1)
        self.assertEqual(payload["status"], "BLOCKED_LICENSE_REVIEW")
        self.assertEqual(payload["packages"], items)
        self.assertEqual(payload["blocked"], items[:3] + items[4:])

    def test_empty_inventory_is_not_a_pass(self) -> None:
        code, payload = self.scan("[]")
        self.assertEqual(code, 1)
        self.assertEqual(payload["status"], "BLOCKED_SCANNER_OUTPUT_INVALID")

    def test_invalid_inventory_is_reported_without_a_traceback(self) -> None:
        for raw in ["", "not json", "null", "{}", "true", "42", '"MIT"']:
            with self.subTest(raw=raw):
                code, payload = self.scan(raw)
                self.assertEqual(code, 1)
                self.assertEqual(payload["status"], "BLOCKED_SCANNER_OUTPUT_INVALID")

    def test_malformed_records_are_not_accepted(self) -> None:
        for item in [
            None,
            "MIT",
            1,
            {},
            {"License": "MIT"},
            {"Name": "", "Version": "1", "License": "MIT"},
            {"Name": "fixture", "Version": None, "License": "MIT"},
        ]:
            with self.subTest(item=item):
                code, payload = self.scan(json.dumps([item]))
                self.assertEqual(code, 1)
                self.assertEqual(payload["status"], "BLOCKED_SCANNER_OUTPUT_INVALID")

    def test_scanner_failure_still_blocks(self) -> None:
        code, payload = self.scan(json.dumps([record("MIT")]), returncode=1)
        self.assertEqual(code, 1)
        self.assertEqual(payload["status"], "BLOCKED_SCANNER_UNAVAILABLE")
        self.assertEqual(payload["stderr"], "fixture scanner error")


if __name__ == "__main__":
    unittest.main()
