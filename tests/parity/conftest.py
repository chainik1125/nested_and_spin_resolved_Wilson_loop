import os
from pathlib import Path
import subprocess
import sys

import pytest

from .runners import ensure_reference_python, ensure_reference_repo


DEFAULT_REFERENCE_REPO_URL = "https://github.com/kuansenlin/nested_and_spin_resolved_Wilson_loop.git"


@pytest.fixture(scope="session")
def parity_mode():
    mode = os.getenv("PARITY_MODE", "fast").strip().lower()
    if mode not in {"fast", "full"}:
        raise ValueError("PARITY_MODE must be either 'fast' or 'full'")
    return mode


@pytest.fixture(scope="session")
def candidate_repo_root():
    return Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def probe_script(candidate_repo_root):
    return candidate_repo_root / "tests" / "probes" / "parity_probe.py"


@pytest.fixture(scope="session")
def candidate_python():
    return Path(sys.executable)


@pytest.fixture(scope="session")
def reference_repo(tmp_path_factory):
    env_path = os.getenv("PARITY_REFERENCE_PATH")
    env_commit = os.getenv("PARITY_REFERENCE_COMMIT")
    if env_path:
        path = Path(env_path).resolve()
        if not path.exists():
            pytest.skip(f"PARITY_REFERENCE_PATH does not exist: {path}")
        if env_commit:
            subprocess.run(["git", "-C", str(path), "rev-parse", "--verify", f"{env_commit}^{{commit}}"], check=True)
        return path

    if not env_commit:
        pytest.skip("Set PARITY_REFERENCE_PATH or PARITY_REFERENCE_COMMIT to run live parity tests.")

    repo_url = os.getenv("PARITY_REFERENCE_REPO_URL", DEFAULT_REFERENCE_REPO_URL)
    cache_root = tmp_path_factory.getbasetemp() / "parity-reference-repos"
    repo_path = cache_root / env_commit[:12]
    ensure_reference_repo(repo_path, repo_url, env_commit)
    return repo_path


@pytest.fixture(scope="session")
def reference_python(reference_repo, tmp_path_factory):
    env_python = os.getenv("PARITY_REFERENCE_PYTHON")
    if env_python:
        python_path = Path(env_python).resolve()
        if not python_path.exists():
            pytest.skip(f"PARITY_REFERENCE_PYTHON does not exist: {python_path}")
        return python_path

    venv_root = tmp_path_factory.getbasetemp() / "parity-reference-venv"
    if os.name == "nt":
        python_path = venv_root / "Scripts" / "python.exe"
    else:
        python_path = venv_root / "bin" / "python"

    if not python_path.exists():
        subprocess.run([sys.executable, "-m", "venv", str(venv_root)], check=True)

    ensure_reference_python(reference_python=python_path, reference_repo=reference_repo)
    return python_path
