"""Ensure malformed inventory and process failures replace stale PASS receipts."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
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
SPEC = importlib.util.spec_from_file_location("fim_scan_failure_test", SCANNER_PATH)
assert SPEC is not None and SPEC.loader is not None
SCANNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCANNER)


class ScannerFailureTests(unittest.TestCase):
    def scan(
        self, raw: str = "", error: Exception | None = None
    ) -> tuple[int, dict[str, object], dict[str, object]]:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "scan.json"
            output.write_text('{"status": "PASS", "old_receipt": true}\n')
            result = SimpleNamespace(returncode=0, stdout=raw, stderr="")
            with (
                patch.object(
                    SCANNER.sys, "argv", ["scan_licenses", "--output", str(output)]
                ),
                patch.object(
                    SCANNER.subprocess, "run", return_value=result, side_effect=error
                ) as run,
                patch("builtins.print"),
                self.assertRaises(SystemExit) as caught,
            ):
                SCANNER.main()
            payload = json.loads(output.read_text())
            self.assertNotIn("old_receipt", payload)
            return caught.exception.code, payload, run.call_args.kwargs

    def test_duplicate_json_fields_cannot_hide_unapproved_license(self) -> None:
        for raw in [
            '[{"Name":"fixture","Version":"1","License":"UNKNOWN","License":"MIT"}]',
            '[{"Name":"first","Name":"second","Version":"1","License":"MIT"}]',
            '[{"Name":"fixture","Version":"1","License":"MIT","x":{"a":1,"a":2}}]',
        ]:
            with self.subTest(raw=raw):
                code, payload, _ = self.scan(raw)
                self.assertEqual(code, 1)
                self.assertEqual(payload["status"], "BLOCKED_SCANNER_OUTPUT_INVALID")

    def test_deeply_nested_json_produces_blocked_receipt(self) -> None:
        code, payload, _ = self.scan("[" * 2000 + "0" + "]" * 2000)
        self.assertEqual(code, 1)
        self.assertEqual(payload["status"], "BLOCKED_SCANNER_OUTPUT_INVALID")

    def test_nonfinite_json_numbers_produce_blocked_receipt(self) -> None:
        for value in ["NaN", "Infinity", "-Infinity", "1e400", "-1e400"]:
            raw = '[{"Name":"fixture","Version":"1","License":"MIT","x":' + value + "}]"
            with self.subTest(value=value):
                code, payload, _ = self.scan(raw)
                self.assertEqual(code, 1)
                self.assertEqual(payload["status"], "BLOCKED_SCANNER_OUTPUT_INVALID")

    def test_finite_metadata_numbers_remain_supported(self) -> None:
        code, payload, _ = self.scan(
            '[{"Name":"fixture","Version":"1","License":"MIT","x":1.5}]'
        )
        self.assertEqual(code, 0)
        self.assertEqual(payload["packages"][0]["x"], 1.5)

    def test_process_failures_replace_previous_pass(self) -> None:
        for error in [
            FileNotFoundError("scanner process missing"),
            PermissionError("scanner launch denied"),
            UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid byte"),
            subprocess.TimeoutExpired("scanner", 60),
        ]:
            with self.subTest(error=type(error).__name__):
                code, payload, _ = self.scan(error=error)
                self.assertEqual(code, 1)
                self.assertEqual(payload["status"], "BLOCKED_SCANNER_UNAVAILABLE")
                self.assertTrue(payload["reason"])

    def test_scanner_process_is_bounded(self) -> None:
        code, payload, kwargs = self.scan(
            '[{"Name":"fixture","Version":"1","License":"MIT"}]'
        )
        self.assertEqual(code, 0)
        self.assertEqual(payload["status"], "PASS")
        self.assertEqual(kwargs["timeout"], 60)


if __name__ == "__main__":
    unittest.main()
