import os
from pathlib import Path
import subprocess

import numpy as np


THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
}


def _run_command(cmd, *, cwd=None):
    subprocess.run(cmd, cwd=cwd, check=True)


def run_probe(*, python_exe: Path, probe_script: Path, repo_root: Path, case_name: str, mode: str, output_path: Path):
    env = os.environ.copy()
    env.update(THREAD_ENV)
    cmd = [
        str(python_exe),
        str(probe_script),
        "--repo-root",
        str(repo_root),
        "--case",
        case_name,
        "--mode",
        mode,
        "--output",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, env=env)


def load_probe_output(output_path: Path):
    with np.load(output_path) as data:
        return {key: data[key] for key in data.files}


def run_probe_pair(
    *,
    case_name: str,
    mode: str,
    probe_script: Path,
    candidate_repo: Path,
    candidate_python: Path,
    reference_repo: Path,
    reference_python: Path,
    output_dir: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_output = output_dir / f"{case_name}_candidate.npz"
    reference_output = output_dir / f"{case_name}_reference.npz"

    run_probe(
        python_exe=reference_python,
        probe_script=probe_script,
        repo_root=reference_repo,
        case_name=case_name,
        mode=mode,
        output_path=reference_output,
    )
    run_probe(
        python_exe=candidate_python,
        probe_script=probe_script,
        repo_root=candidate_repo,
        case_name=case_name,
        mode=mode,
        output_path=candidate_output,
    )

    return load_probe_output(reference_output), load_probe_output(candidate_output)


def ensure_reference_repo(reference_repo_path: Path, reference_repo_url: str, reference_commit: str):
    if not (reference_repo_path / ".git").exists():
        reference_repo_path.parent.mkdir(parents=True, exist_ok=True)
        _run_command(["git", "clone", reference_repo_url, str(reference_repo_path)])
    _run_command(["git", "-C", str(reference_repo_path), "fetch", "--all", "--tags"])
    _run_command(["git", "-C", str(reference_repo_path), "checkout", "--force", reference_commit])


def ensure_reference_python(*, reference_python: Path, reference_repo: Path):
    stamp_file = reference_python.parent / ".parity-installed"
    if stamp_file.exists():
        return

    _run_command([str(reference_python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    _run_command(
        [
            str(reference_python),
            "-m",
            "pip",
            "install",
            "pythtb==1.7.2",
            "numpy",
            "scipy",
            "matplotlib",
        ]
    )
    _run_command([str(reference_python), "-m", "pip", "install", "--no-deps", "-e", str(reference_repo)])
    stamp_file.write_text("installed\n")
