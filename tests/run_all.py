#!/usr/bin/env python3
"""
Runs every test_*.py file's test_* functions without requiring pytest to
be installed. Prefer `pytest tests/` if you have it (better output,
fixtures, etc.) — this exists as a zero-dependency fallback and for quick
CI-less verification.
"""

import importlib.util
import os
import sys
import traceback

TEST_DIR = os.path.dirname(__file__)


def discover_and_run():
    test_files = sorted(f for f in os.listdir(TEST_DIR)
                         if f.startswith("test_") and f.endswith(".py"))

    total_passed, total_failed = 0, 0
    failures = []

    for filename in test_files:
        module_name = filename[:-3]
        filepath = os.path.join(TEST_DIR, filename)

        spec = importlib.util.spec_from_file_location(module_name, filepath)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        test_functions = [
            getattr(module, name) for name in dir(module)
            if name.startswith("test_") and callable(getattr(module, name))
        ]

        print(f"\n=== {filename} ({len(test_functions)} tests) ===")
        for test_fn in test_functions:
            try:
                test_fn()
                total_passed += 1
            except AssertionError as e:
                total_failed += 1
                failures.append((filename, test_fn.__name__, str(e)))
                print(f"[FAIL] {test_fn.__name__}: {e}")
            except Exception as e:
                total_failed += 1
                failures.append((filename, test_fn.__name__, traceback.format_exc()))
                print(f"[ERROR] {test_fn.__name__}: {e}")

    print(f"\n{'=' * 60}")
    print(f"TOTAL: {total_passed} passed, {total_failed} failed")
    if failures:
        print("\nFailures:")
        for filename, test_name, error in failures:
            print(f"  {filename}::{test_name}")
    print(f"{'=' * 60}")

    return total_failed == 0


if __name__ == "__main__":
    success = discover_and_run()
    sys.exit(0 if success else 1)
