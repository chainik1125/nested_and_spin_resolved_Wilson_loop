from pathlib import Path

import numpy as np
import pytest

from .compare import assert_allclose, assert_phase_close, sort_last_axis
from .runners import run_probe_pair


pytestmark = pytest.mark.live


def _summed_phase(wannier_eigenphases):
    return np.mod(np.sum(wannier_eigenphases, axis=1) + np.pi, 2.0 * np.pi) - np.pi


def test_live_ti2d_spin_resolved_parity(
    parity_mode,
    probe_script,
    candidate_repo_root,
    candidate_python,
    reference_repo,
    reference_python,
    tmp_path: Path,
):
    reference, candidate = run_probe_pair(
        case_name="ti2d_spin",
        mode=parity_mode,
        probe_script=probe_script,
        candidate_repo=candidate_repo_root,
        candidate_python=candidate_python,
        reference_repo=reference_repo,
        reference_python=reference_python,
        output_dir=tmp_path,
    )

    assert_allclose("TI2D k_dist", candidate["k_dist"], reference["k_dist"], rtol=0.0, atol=1e-12)
    assert_allclose("TI2D k_node", candidate["k_node"], reference["k_node"], rtol=0.0, atol=1e-12)
    assert_allclose(
        "TI2D bulk energies",
        sort_last_axis(candidate["bulk_evals"]),
        sort_last_axis(reference["bulk_evals"]),
        rtol=1e-7,
        atol=1e-9,
    )
    assert_allclose(
        "TI2D spin-sz spectrum",
        sort_last_axis(candidate["spin_sz_evals"]),
        sort_last_axis(reference["spin_sz_evals"]),
        rtol=1e-7,
        atol=1e-9,
    )
    assert_allclose(
        "TI2D x-ribbon energies",
        sort_last_axis(candidate["xribbon_evals"]),
        sort_last_axis(reference["xribbon_evals"]),
        rtol=1e-7,
        atol=1e-9,
    )
    assert_phase_close(
        "TI2D Wilson loop",
        sort_last_axis(candidate["wilson_wbe"]),
        sort_last_axis(reference["wilson_wbe"]),
        atol=1e-7,
    )
    assert_phase_close(
        "TI2D Wilson summed phase",
        _summed_phase(candidate["wilson_wbe"]),
        _summed_phase(reference["wilson_wbe"]),
        atol=1e-7,
    )
    assert_phase_close(
        "TI2D spin-minus Wilson",
        sort_last_axis(candidate["minus_wbe"]),
        sort_last_axis(reference["minus_wbe"]),
        atol=1e-7,
    )
    assert_phase_close(
        "TI2D spin-plus Wilson",
        sort_last_axis(candidate["plus_wbe"]),
        sort_last_axis(reference["plus_wbe"]),
        atol=1e-7,
    )
