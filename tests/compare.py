"""
Dual-environment test harness for pythtb v1 → v2 migration.

Runs each example script in both the v1 and v2 virtualenvs (as subprocesses),
captures key numerical variables, and compares them with np.allclose.

Usage:
    python tests/compare.py                   # run all examples
    python tests/compare.py Rice_Mele_1D      # run a specific example
    python tests/compare.py --v1-only         # only generate v1 reference data
    python tests/compare.py --list            # list all configured examples

Must be run from the repo root directory.
"""

import subprocess
import sys
import os
import tempfile
import numpy as np
import argparse

# ── repo layout ──────────────────────────────────────────────────────────────
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_V1 = os.path.join(REPO_ROOT, ".venv-v1", "bin", "python")
VENV_V2 = os.path.join(REPO_ROOT, ".venv-v2", "bin", "python")
HARNESS = os.path.join(REPO_ROOT, "tests", "run_and_capture.py")
SRC_V1 = os.path.join(REPO_ROOT, "src")
SRC_V2 = os.path.join(REPO_ROOT, "src_v2")
EXAMPLES_V1 = os.path.join(REPO_ROOT, "examples")
EXAMPLES_V2 = os.path.join(REPO_ROOT, "examples_v2")

# ── example configurations ───────────────────────────────────────────────────
# Each entry: (script_basename, [variables_to_capture])
EXAMPLES = {
    "Rice_Mele_1D": (
        "Rice_Mele_1D.py",
        ["gamma_1_data", "evals", "finite_evals"],
    ),
    "BBH_quadrupole_2D": (
        "BBH_quadrupole_2D.py",
        ["nested_inner", "nested_outer"],
    ),
    "BBH_quadrupole_slab": (
        "BBH_quadrupole_slab.py",
        ["nested_inner", "nested_outer"],
    ),
    "C2T_axion_3D": (
        "C2T_axion_3D.py",
        ["in_data", "out_data"],
    ),
    "inversion_axion_3D": (
        "inversion_axion_3D.py",
        ["in_data", "out_data"],
    ),
    "inversion_axion_3D_base_point": (
        "inversion_axion_3D_nested_Wilson_loop_base_point_dependence.py",
        ["inner_winding_num_data", "outer_winding_num_data"],
    ),
    "helical_HOTI_3D": (
        "helical_HOTI_3D.py",
        ["in_data", "out_data"],
    ),
    "fragile_2D": (
        "fragile_2D.py",
        ["nested_inner", "nested_outer"],
    ),
    "TI_2D_spin_resolved": (
        "TI_2D_with_spin_resolved_analysis.py",
        ["minus_wbe", "plus_wbe"],
    ),
    "fragile_2D_spin_resolved": (
        "fragile_2D_spin_resolved_analysis.py",
        ["minus_wbe", "plus_wbe"],
    ),
    "helical_HOTI_3D_spin_resolved": (
        "helical_HOTI_3D_spin_resolved_analysis.py",
        ["minus_in_data", "plus_in_data", "minus_out_data", "plus_out_data"],
    ),
}


def run_example(python_bin, script_path, src_path, output_npz, variables, cwd=None):
    """Run a single example script in a subprocess and capture variables."""
    env = os.environ.copy()
    env["PYTHONPATH"] = src_path
    env["MPLBACKEND"] = "Agg"

    cmd = [python_bin, HARNESS, script_path, output_npz] + variables

    if cwd is None:
        # Run from a temp directory so output files don't pollute the repo
        cwd = tempfile.mkdtemp(prefix="pythtb_test_")

    print(f"  CMD: {' '.join(cmd[:4])} ...")
    print(f"  CWD: {cwd}")
    print(f"  PYTHONPATH: {src_path}")

    result = subprocess.run(
        cmd,
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=600,  # 10 minute timeout for slow 3D examples
    )

    if result.returncode != 0:
        print(f"  STDERR:\n{result.stderr[-2000:]}")
        return False

    # Print last few lines of stdout for progress visibility
    stdout_lines = result.stdout.strip().split("\n")
    for line in stdout_lines[-3:]:
        print(f"  {line}")

    return True


def compare_npz(v1_path, v2_path, atol=1e-10, rtol=1e-10):
    """Compare two .npz files and return (passed, details)."""
    v1 = np.load(v1_path)
    v2 = np.load(v2_path)

    results = []
    all_pass = True

    # Check all variables present in v1 are also in v2
    for key in v1.files:
        if key not in v2.files:
            results.append(f"  MISSING in v2: {key}")
            all_pass = False
            continue

        a, b = v1[key], v2[key]

        if a.shape != b.shape:
            # Handle known solve_ham transposition: v1 returns (nbands, nk), v2 returns (nk, nbands)
            if a.shape == b.shape[::-1] and len(a.shape) == 2:
                b = b.T
                results.append(f"  NOTE {key}: auto-transposed v2 {b.T.shape} -> {b.shape} to match v1")
            else:
                results.append(f"  SHAPE MISMATCH {key}: v1={a.shape} v2={b.shape}")
                all_pass = False
                continue

        if np.allclose(a, b, atol=atol, rtol=rtol):
            max_diff = np.max(np.abs(a - b)) if a.size > 0 else 0.0
            results.append(f"  PASS {key}: shape={a.shape}, max_diff={max_diff:.2e}")
        else:
            max_diff = np.max(np.abs(a - b))
            results.append(f"  FAIL {key}: shape={a.shape}, max_diff={max_diff:.2e}")
            all_pass = False

    # Check for extra variables in v2
    for key in v2.files:
        if key not in v1.files:
            results.append(f"  EXTRA in v2 (ignored): {key}")

    return all_pass, results


def main():
    parser = argparse.ArgumentParser(description="Compare pythtb v1 vs v2 example outputs")
    parser.add_argument("examples", nargs="*", help="Specific examples to run (default: all)")
    parser.add_argument("--v1-only", action="store_true", help="Only run v1 (generate reference)")
    parser.add_argument("--v2-only", action="store_true", help="Only run v2")
    parser.add_argument("--list", action="store_true", help="List configured examples")
    parser.add_argument("--atol", type=float, default=1e-10, help="Absolute tolerance")
    parser.add_argument("--rtol", type=float, default=1e-10, help="Relative tolerance")
    args = parser.parse_args()

    if args.list:
        for name, (script, variables) in EXAMPLES.items():
            print(f"  {name}: {script} -> {variables}")
        return

    # Determine which examples to run
    if args.examples:
        to_run = {}
        for name in args.examples:
            # Allow partial matching
            matches = [k for k in EXAMPLES if name.lower() in k.lower()]
            if not matches:
                print(f"ERROR: No example matching '{name}'. Use --list to see options.")
                sys.exit(1)
            for m in matches:
                to_run[m] = EXAMPLES[m]
    else:
        to_run = EXAMPLES

    # Check virtualenvs exist
    if not args.v2_only and not os.path.exists(VENV_V1):
        print(f"ERROR: v1 venv not found at {VENV_V1}")
        sys.exit(1)
    if not args.v1_only and not os.path.exists(VENV_V2):
        print(f"ERROR: v2 venv not found at {VENV_V2}")
        sys.exit(1)

    tmpdir = tempfile.mkdtemp(prefix="pythtb_compare_")
    print(f"Working directory: {tmpdir}\n")

    results_summary = []

    for name, (script, variables) in to_run.items():
        print(f"{'='*60}")
        print(f"Example: {name} ({script})")
        print(f"Variables: {variables}")
        print(f"{'='*60}")

        v1_npz = os.path.join(tmpdir, f"{name}_v1.npz")
        v2_npz = os.path.join(tmpdir, f"{name}_v2.npz")
        v1_script = os.path.join(EXAMPLES_V1, script)
        v2_script = os.path.join(EXAMPLES_V2, script)

        # Run v1
        if not args.v2_only:
            print(f"\n[v1] Running {script}...")
            v1_ok = run_example(VENV_V1, v1_script, SRC_V1, v1_npz, variables)
            if not v1_ok:
                print(f"[v1] FAILED to run {script}")
                results_summary.append((name, "V1_ERROR"))
                continue

        # Run v2
        if not args.v1_only:
            if not os.path.exists(v2_script):
                print(f"\n[v2] Script not yet migrated: {v2_script}")
                results_summary.append((name, "V2_NOT_MIGRATED"))
                continue

            print(f"\n[v2] Running {script}...")
            v2_ok = run_example(VENV_V2, v2_script, SRC_V2, v2_npz, variables)
            if not v2_ok:
                print(f"[v2] FAILED to run {script}")
                results_summary.append((name, "V2_ERROR"))
                continue

        # Compare
        if not args.v1_only and not args.v2_only:
            print(f"\n[compare]")
            passed, details = compare_npz(v1_npz, v2_npz, atol=args.atol, rtol=args.rtol)
            for d in details:
                print(d)
            status = "PASS" if passed else "FAIL"
            results_summary.append((name, status))
        elif args.v1_only:
            results_summary.append((name, "V1_OK"))
        else:
            results_summary.append((name, "V2_OK"))

        print()

    # Final summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for name, status in results_summary:
        marker = {
            "PASS": "OK",
            "FAIL": "FAIL",
            "V1_ERROR": "ERR(v1)",
            "V2_ERROR": "ERR(v2)",
            "V2_NOT_MIGRATED": "SKIP",
            "V1_OK": "OK(v1)",
            "V2_OK": "OK(v2)",
        }.get(status, status)
        print(f"  [{marker:>10}] {name}")

    # Exit with error if any test failed
    if any(s == "FAIL" for _, s in results_summary):
        sys.exit(1)


if __name__ == "__main__":
    main()
