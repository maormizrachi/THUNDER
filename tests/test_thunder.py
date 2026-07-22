#!/usr/bin/env python3

import json
import tempfile
import unittest
from pathlib import Path

import thunder


class DiscoveryTests(unittest.TestCase):
    def test_regression_info_is_automatically_discovered(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            test_directory = root / "examples" / "nested" / "smoke"
            test_directory.mkdir(parents=True)
            (test_directory / "REGRESSION_INFO").write_text(
                'TAGS="serial"\nCHECK_FUNCTION="check_smoke"\n',
                encoding="utf-8",
            )
            tests = thunder.discover_tests(
                {
                    "discovery": {
                        "metadata": "REGRESSION_INFO",
                        "test_roots": ["examples"],
                    }
                },
                root,
            )
            self.assertEqual(len(tests), 1)
            self.assertEqual(tests[0]["id"], "nested/smoke")
            self.assertEqual(tests[0]["info"]["TAGS"], "serial")

    def test_duplicate_ids_are_namespaced(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for directory in (root / "rich" / "same", root / "storm" / "same"):
                directory.mkdir(parents=True)
                (directory / "REGRESSION_INFO").write_text(
                    "TAGS=serial\n",
                    encoding="utf-8",
                )
            tests = thunder.discover_tests(
                {
                    "discovery": {
                        "metadata": "REGRESSION_INFO",
                        "test_roots": [
                            {"path": "rich", "namespace": "rich"},
                            {"path": "storm", "namespace": "storm"},
                        ],
                    }
                },
                root,
            )
            self.assertEqual(sorted(test["id"] for test in tests), ["rich/same", "storm/same"])


class ParsingTests(unittest.TestCase):
    def test_json_arrays_are_supported_in_metadata(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "REGRESSION_INFO"
            path.write_text('RUN_ARGS=["--small", "10"]\n', encoding="utf-8")
            values = thunder.parse_regression_info(path)
            self.assertEqual(values["RUN_ARGS"], ["--small", "10"])


if __name__ == "__main__":
    unittest.main()
