"""
Wrapper script that runs an example script and captures specified variables to a .npz file.

Usage:
    python run_and_capture.py <script_path> <output_npz_path> <var1> <var2> ...

The script is executed via runpy.run_path(), and the named variables are extracted
from the resulting global namespace and saved to the .npz file.

Environment variables:
    MPLBACKEND=Agg  (set by compare.py to prevent plt.show() blocking)
"""

import sys
import os
import runpy
import numpy as np


def main():
    if len(sys.argv) < 4:
        print("Usage: python run_and_capture.py <script_path> <output_npz> <var1> [var2] ...")
        sys.exit(1)

    script_path = sys.argv[1]
    output_path = sys.argv[2]
    var_names = sys.argv[3:]

    # Ensure matplotlib doesn't try to open windows
    import matplotlib
    matplotlib.use("Agg")

    # Add the script's directory to sys.path so relative imports work
    script_dir = os.path.dirname(os.path.abspath(script_path))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    # Run the script and capture its global namespace
    print(f"[run_and_capture] Running: {script_path}")
    globs = runpy.run_path(script_path, run_name="__main__")

    # Extract requested variables
    output = {}
    missing = []
    for name in var_names:
        if name in globs:
            val = globs[name]
            try:
                output[name] = np.array(val)
            except (ValueError, TypeError):
                print(f"[run_and_capture] WARNING: Could not convert '{name}' to numpy array, skipping")
        else:
            missing.append(name)

    if missing:
        print(f"[run_and_capture] WARNING: Variables not found in script namespace: {missing}")
        available = [k for k in globs if not k.startswith("_") and isinstance(globs[k], (np.ndarray, float, int, list))]
        print(f"[run_and_capture] Available numeric variables: {sorted(available)}")

    # Save to npz
    np.savez(output_path, **output)
    print(f"[run_and_capture] Saved {list(output.keys())} to {output_path}")


if __name__ == "__main__":
    main()
