from pathlib import Path

import pytest

from .compare import assert_allclose, assert_phase_close, assert_projector_close, sort_last_axis
from .runners import run_probe_pair


pytestmark = pytest.mark.live


def test_live_rice_mele_parity(
    parity_mode,
    probe_script,
    candidate_repo_root,
    candidate_python,
    reference_repo,
    reference_python,
    tmp_path: Path,
):
    reference, candidate = run_probe_pair(
        case_name="rice_mele",
        mode=parity_mode,
        probe_script=probe_script,
        candidate_repo=candidate_repo_root,
        candidate_python=candidate_python,
        reference_repo=reference_repo,
        reference_python=reference_python,
        output_dir=tmp_path,
    )

    assert_allclose(
        "Rice-Mele bulk bands",
        sort_last_axis(candidate["bands"]),
        sort_last_axis(reference["bands"]),
        rtol=1e-7,
        atol=1e-9,
    )
    assert_allclose(
        "Rice-Mele OBC eigenvalues",
        candidate["finite_evals"],
        reference["finite_evals"],
        rtol=1e-7,
        atol=1e-9,
    )
    assert_phase_close(
        "Rice-Mele Berry phase",
        candidate["berry_phase"],
        reference["berry_phase"],
        atol=1e-8,
    )
    assert_phase_close(
        "Rice-Mele spectral flow",
        candidate["gamma_flow"],
        reference["gamma_flow"],
        atol=1e-7,
    )
    assert_projector_close(
        "Rice-Mele Wannier state projector",
        candidate["wannier_wf"],
        reference["wannier_wf"],
        atol=1e-7,
    )
