"""
Run every test suite and report a single pass/fail summary.

    python run_all_tests.py            # everything
    QUICK=1 python run_all_tests.py    # skip the slow convergence tests

Exits non-zero if anything fails, so it works as a CI gate.
"""

import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

SUITES = [
    ("test_engine.py", "parallel scan: correctness, gradients, O(L) memory"),
    ("test_layer.py", "SelectiveSSM: shapes, gradient reach, internals"),
    ("test_step.py", "forward() vs step() equivalence (correctness oracle)"),
    ("test_regressions.py", "regressions for previously-fixed bugs"),
    ("test_e2e.py", "end-to-end: does the assembled system actually learn"),
]


def main():
    try:
        import torch
        print(f"torch {torch.__version__} | cuda available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"device: {torch.cuda.get_device_name(0)}")
    except ImportError:
        sys.exit("❌ torch is not installed - nothing can run.")

    if os.environ.get("QUICK") == "1":
        print("QUICK=1: slow convergence tests will be skipped")
    print()

    results = []
    for script, description in SUITES:
        path = os.path.join(REPO_ROOT, script)
        if not os.path.exists(path):
            print(f"⏭️  {script} not found, skipping")
            continue

        print("=" * 70)
        print(f"▶  {script} - {description}")
        print("=" * 70)

        start = time.time()
        proc = subprocess.run([sys.executable, path], cwd=REPO_ROOT)
        elapsed = time.time() - start

        results.append((script, proc.returncode == 0, elapsed))
        print()

    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for script, ok, elapsed in results:
        print(f"  {'✅ PASS' if ok else '❌ FAIL'}  {script:<24} {elapsed:6.1f}s")

    failed = [s for s, ok, _ in results if not ok]
    total = sum(t for _, _, t in results)
    print(f"\n{len(results) - len(failed)}/{len(results)} suites passed in {total:.1f}s")

    if failed:
        print("failed: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
