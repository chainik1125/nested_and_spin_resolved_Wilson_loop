from pathlib import Path

import numpy as np
import pytest

from .compare import assert_allclose, assert_phase_close, assert_phase_set_close
from .runners import run_probe_pair


pytestmark = pytest.mark.live


def _summed_phase(wannier_eigenphases):
    return np.mod(np.sum(wannier_eigenphases, axis=1) + np.pi, 2.0 * np.pi) - np.pi


def test_live_fragile_spin_parity(
    parity_mode,
    probe_script,
    candidate_repo_root,
    candidate_python,
    reference_repo,
    reference_python,
    tmp_path: Path,
):
    reference, candidate = run_probe_pair(
        case_name="fragile_spin",
        mode=parity_mode,
        probe_script=probe_script,
        candidate_repo=candidate_repo_root,
        candidate_python=candidate_python,
        reference_repo=reference_repo,
        reference_python=reference_python,
        output_dir=tmp_path,
    )

    assert_allclose(
        "fragile P2 spin spectrum",
        candidate["p2_spin_evals"],
        reference["p2_spin_evals"],
        rtol=1e-6,
        atol=1e-8,
    )
    assert_allclose(
        "fragile P6 spin spectrum",
        candidate["p6_spin_evals"],
        reference["p6_spin_evals"],
        rtol=1e-6,
        atol=1e-8,
    )

    for key in ("p2_minus_wbe", "p2_plus_wbe", "p6_minus_wbe", "p6_plus_wbe"):
        assert_phase_set_close(
            f"{key} eigenphases",
            candidate[key],
            reference[key],
            atol=1e-6,
        )
        assert_phase_close(
            f"{key} summed phase",
            _summed_phase(candidate[key]),
            _summed_phase(reference[key]),
            atol=1e-6,
        )
