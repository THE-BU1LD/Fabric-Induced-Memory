# FIM license scanner integration

The scanner compared every license expression against literal labels, so the
already allowed `Apache-2.0 OR BSD-2-Clause` expression was incorrectly blocked.
Empty inventories could report PASS, malformed records could escape without a
receipt, and duplicate JSON fields could hide an unapproved license. Scanner
launch, decoding and timeout failures could also leave a previous PASS file in
place even though the command itself failed.

This branch integrates the 3 December reviewed expression/inventory repair and
adds strict JSON decoding, a 60-second subprocess timeout, and explicit failure
receipts for the demonstrated process error paths. AND/OR expressions pass only
when every leaf is already allowed. The original allowlist is unchanged.
Unknown labels, aliases, exceptions and custom references still block.

## Verification

- All 18 focused unittest methods pass with Python 3.12.16. The six additional
  methods fail against the prepared 12-test candidate: eight failing assertions
  and five errors across subcases.
- Ruff 0.17.0 passes the inherited lint and format checks for the three changed
  Python files. No format, lint or type configuration was weakened.
- The exact hosted artifact from PR 51, run `43735279331`, artifact
  `14170551025`, was downloaded and matched SHA-256
  `c01896ac1dde6d642260ca6c53b21c2ca6907d808956b3b093b17944857903f2`.
- Replaying its 24 package records removes only the `packaging 26.3` false
  positive. The five remaining blocked records are preserved: two `fim-sota`
  records, NumPy, pathspec and typing_extensions. The result remains
  `BLOCKED_LICENSE_REVIEW`.

Run the bounded local checks from the repository root:

```sh
python -m unittest discover -s successor/itfm_v2/tests -p 'test_license_*.py' -v
ruff check successor/itfm_v2/scripts/scan_licenses.py successor/itfm_v2/tests/test_license_scan.py successor/itfm_v2/tests/test_license_scanner_failures.py
ruff format --check successor/itfm_v2/scripts/scan_licenses.py successor/itfm_v2/tests/test_license_scan.py successor/itfm_v2/tests/test_license_scanner_failures.py
```

The retained artifact replay is not a fresh installed-environment scan. The full
Torch-backed suite and CUDA checks were not run locally for this standard-library
scanner repair. The branch is stacked on draft PR 51 and does not merge its
broader work. License-owner decisions, the protected scientific matrix, research
claims and release approval remain separate. The timeout bounds the direct
scanner process; it is not a guarantee against every descendant process or an
abrupt controller/disk failure.
