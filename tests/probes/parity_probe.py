#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys

import numpy as np


def _prepend_repo_src(repo_root: Path) -> None:
    src_path = repo_root / "src"
    if not src_path.exists():
        raise FileNotFoundError(f"Missing src directory under {repo_root}")
    sys.path.insert(0, str(src_path))


def _get_attr(obj, *names):
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    options = ", ".join(names)
    raise AttributeError(f"None of these attributes exist: {options}")


def _get_tb_model_constructor():
    from pythtb import tb_model as ctor

    return ctor


def _pythtb_major_version():
    import pythtb

    version = str(getattr(pythtb, "__version__", ""))
    if len(version) == 0:
        return None
    try:
        return int(version.split(".")[0])
    except Exception:
        return None


def _normalize_k_path_to_legacy_units(k_dist, k_node):
    k_dist = np.asarray(k_dist, dtype=float)
    k_node = np.asarray(k_node, dtype=float)
    major = _pythtb_major_version()
    if (major is not None) and (major >= 2):
        return k_dist / (2.0 * np.pi), k_node / (2.0 * np.pi)
    return k_dist, k_node


def _nspin(model) -> int:
    return int(_get_attr(model, "_nspin", "nspin"))


def _nsta(model) -> int:
    try:
        return int(_get_attr(model, "_nsta", "nsta", "nstate"))
    except AttributeError:
        return int(_get_attr(model, "_norb", "norb")) * int(_get_attr(model, "_nspin", "nspin"))


def _periodic_dirs(model):
    return list(_get_attr(model, "_per", "periodic", "periodic_dirs"))


def _norb(model) -> int:
    return int(_get_attr(model, "_norb", "norb"))


def _solve_all_compat(model, k_list, eig_vectors=False):
    try:
        return model.solve_all(k_list, eig_vectors=eig_vectors)
    except Exception:
        if not hasattr(model, "solve_ham"):
            raise
        return model.solve_ham(k_pts=k_list, return_eigvecs=eig_vectors, flatten_spin_axis=True)


def _solve_one_compat(model, k, eig_vectors=True):
    try:
        return model.solve_one(k, eig_vectors=eig_vectors)
    except Exception:
        if not hasattr(model, "solve_ham"):
            raise
        if eig_vectors:
            evals, evecs = model.solve_ham(k_pts=[k], return_eigvecs=True, flatten_spin_axis=True)
            evals = np.asarray(evals)
            evecs = np.asarray(evecs)
            if evals.ndim >= 2:
                evals = evals[0]
            if evecs.ndim >= 3:
                evecs = evecs[0]
            return evals, evecs
        evals = model.solve_ham(k_pts=[k], return_eigvecs=False, flatten_spin_axis=True)
        evals = np.asarray(evals)
        if evals.ndim >= 2:
            evals = evals[0]
        return evals


def _cut_piece_compat(model, num_cells, periodic_dir, glue=False):
    try:
        return model.cut_piece(num_cells, periodic_dir, glue_edgs=glue)
    except TypeError:
        return model.cut_piece(num_cells, periodic_dir, glue_edges=glue)


def _normalize_band_energies(evals, nk: int):
    evals = np.asarray(evals, dtype=float)
    if evals.ndim != 2:
        raise ValueError(f"Expected 2D energies, got shape {evals.shape}")
    if evals.shape[0] == nk:
        out = evals
    elif evals.shape[1] == nk:
        out = evals.T
    else:
        raise ValueError(f"Could not infer k-axis for energies of shape {evals.shape} with nk={nk}")
    return np.sort(out, axis=1)


def _extract_evals_from_solve_all(result):
    if not isinstance(result, tuple) or len(result) != 2:
        raise ValueError("Expected solve_all(eig_vectors=True) to return a tuple of length 2")
    first = np.asarray(result[0])
    second = np.asarray(result[1])
    if first.ndim == 1:
        return np.real(first)
    if second.ndim == 1:
        return np.real(second)
    raise ValueError("Could not identify eigenvalue vector in solve_all output")


def _build_wf_array(model, mesh, base_point):
    from nestedWilsonLib import wf_array

    dim = len(mesh)
    if len(base_point) != dim:
        raise ValueError("base_point dimensionality does not match mesh dimensionality")

    arr = wf_array(model, mesh)
    k_grids = [
        np.linspace(base_point[axis], base_point[axis] + 1.0, num=mesh[axis], endpoint=True)
        for axis in range(dim)
    ]

    for index in np.ndindex(*mesh):
        kpt = [float(k_grids[axis][index[axis]]) for axis in range(dim)]
        _, evecs = _solve_one_compat(model, kpt, eig_vectors=True)
        if dim == 1:
            arr[index[0]] = np.asarray(evecs)
        else:
            arr[index] = np.asarray(evecs)

    for mesh_dir, k_dir in enumerate(_periodic_dirs(model)):
        arr.impose_pbc(mesh_dir, int(k_dir))

    return arr


def _rice_mele_model(phi):
    tb_model = _get_tb_model_constructor()

    t = 1.0
    delta_t = -0.1
    delta = 0.5
    lat = [[1.0]]
    orbs = [[-0.25], [0.25]]

    model = tb_model(1, 1, lat, orbs, nspin=1)
    model.set_hop(t - delta_t * np.cos(phi), 1, 0, [0], mode="add")
    model.set_hop(t + delta_t * np.cos(phi), 0, 1, [-1], mode="add")
    model.set_onsite([+delta * np.sin(phi), -delta * np.sin(phi)], mode="add")
    return model


def _run_rice_mele(mode: str):
    from nestedWilsonLib import wannier_band_basis_array

    if mode == "fast":
        numkpts = 81
        finite_cells = 20
        wf_mesh = 31
        phi_points = 31
    else:
        numkpts = 201
        finite_cells = 50
        wf_mesh = 51
        phi_points = 101

    model = _rice_mele_model(phi=np.pi)

    k_path = [[-0.5], [0.0], [0.5]]
    k_vec, _, _ = model.k_path(k_path, numkpts, report=False)
    bands = _normalize_band_energies(_solve_all_compat(model, k_vec), nk=len(k_vec))

    finite_model = _cut_piece_compat(model, finite_cells, 0, glue=False)
    finite_evals = np.sort(_extract_evals_from_solve_all(_solve_all_compat(finite_model, None, eig_vectors=True)))

    wf_arr = _build_wf_array(model, [wf_mesh], [-0.5])
    wbb = wannier_band_basis_array(wf_arr, [0], 0)
    wbb.solve_wannier_band_basis()
    berry_phase = np.asarray(wbb._wannier_band_energy, dtype=float)
    wannier_wf = np.asarray(wbb._wfs[0])

    phi_values = np.linspace(0.0, 2.0 * np.pi, num=phi_points, endpoint=True)
    gamma_flow = []
    for phi in phi_values:
        flow_model = _rice_mele_model(phi)
        flow_wf = _build_wf_array(flow_model, [wf_mesh], [-0.5])
        flow_wbb = wannier_band_basis_array(flow_wf, [0], 0)
        flow_wbb.solve_wannier_band_basis()
        gamma_flow.append(np.asarray(flow_wbb._wannier_band_energy, dtype=float))
    gamma_flow = np.asarray(gamma_flow, dtype=float)

    return {
        "bands": bands,
        "finite_evals": finite_evals,
        "berry_phase": berry_phase,
        "wannier_wf": wannier_wf,
        "phi_values": phi_values,
        "gamma_flow": gamma_flow,
    }


def _fragile_model():
    tb_model = _get_tb_model_constructor()

    sx = np.array([0, 1, 0, 0], dtype=complex)
    sy = np.array([0, 0, 1, 0], dtype=complex)
    sz = np.array([0, 0, 0, 1], dtype=complex)
    iunit = 1j

    t1 = 5.0
    t2 = 1.5
    vm = -1.5
    tph = 0.1
    vs = 1.3
    vmz = 0.4
    vmu = 8.25 * vm
    vc = 4.0
    vcs = 0.45 * vc

    lat = [[1, 0], [0, 1]]
    orbs = [[0, 0], [0, 0], [0.5, 0], [0, 0.5]]

    model = tb_model(2, 2, lat, orbs, nspin=2)

    model.set_hop(t1 / 2, 0, 0, [1, 0], mode="add")
    model.set_hop(-t1 / 2, 1, 1, [1, 0], mode="add")
    model.set_hop(t1 / 2, 0, 0, [0, 1], mode="add")
    model.set_hop(-t1 / 2, 1, 1, [0, 1], mode="add")

    model.set_hop(t2 / 2, 0, 1, [1, 0], mode="add")
    model.set_hop(t2 / 2, 1, 0, [1, 0], mode="add")
    model.set_hop(-t2 / 2, 0, 1, [0, 1], mode="add")
    model.set_hop(-t2 / 2, 1, 0, [0, 1], mode="add")

    model.set_onsite([vm, -vm, vmu, vmu], mode="add")

    model.set_hop(tph / 2, 0, 0, [1, 0], mode="add")
    model.set_hop(tph / 2, 1, 1, [1, 0], mode="add")
    model.set_hop(tph / 2, 0, 0, [0, 1], mode="add")
    model.set_hop(tph / 2, 1, 1, [0, 1], mode="add")

    model.set_hop(-iunit * vs / ((2 * iunit) ** 2) * sz, 0, 1, [1, 1], mode="add")
    model.set_hop(iunit * vs / ((2 * iunit) ** 2) * sz, 1, 0, [1, 1], mode="add")
    model.set_hop(iunit * vs / ((2 * iunit) ** 2) * sz, 0, 1, [1, -1], mode="add")
    model.set_hop(-iunit * vs / ((2 * iunit) ** 2) * sz, 1, 0, [1, -1], mode="add")

    model.set_hop(sy * vmz / (2 * iunit), 0, 0, [1, 0], mode="add")
    model.set_hop(-sy * vmz / (2 * iunit), 1, 1, [1, 0], mode="add")
    model.set_hop(-sx * vmz / (2 * iunit), 0, 0, [0, 1], mode="add")
    model.set_hop(sx * vmz / (2 * iunit), 1, 1, [0, 1], mode="add")

    model.set_hop(vc / 2, 1, 2, [0, 0], mode="add")
    model.set_hop(vc / 2, 1, 2, [-1, 0], mode="add")
    model.set_hop(vc / 2, 1, 3, [0, 0], mode="add")
    model.set_hop(vc / 2, 1, 3, [0, -1], mode="add")

    model.set_hop(0.5 * sy * iunit * vcs, 1, 2, [0, 0], mode="add")
    model.set_hop(-0.5 * sy * iunit * vcs, 1, 2, [-1, 0], mode="add")
    model.set_hop(-0.5 * sx * iunit * vcs, 1, 3, [0, 0], mode="add")
    model.set_hop(+0.5 * sx * iunit * vcs, 1, 3, [0, -1], mode="add")

    return model


def _spin_resolved_wilson_data(model, occ, n1: int, n2: int):
    from nestedWilsonLib import wf_array
    from nestedWilsonLib import wannier_band_basis_array
    from spin_resolved_analysis import get_PsP_evecs

    nt = _nsta(model)
    occ_ind = len(occ)
    spin_dir = [0.0, 0.0, 1.0]

    k1_values = np.linspace(-0.5, 0.5, num=n1, endpoint=True)
    k2_values = np.linspace(-0.5, 0.5, num=n2, endpoint=True)

    ps_wfs = wf_array(model, [n1, n2])
    for i, k1 in enumerate(k1_values):
        for j, k2 in enumerate(k2_values):
            ps_wfs[i, j] = get_PsP_evecs(model, spin_dir, occ, [k1, k2])

    ps_wfs.impose_pbc(0, 0)
    ps_wfs.impose_pbc(1, 1)

    minus = wannier_band_basis_array(ps_wfs, list(np.arange(occ_ind // 2)), 1)
    plus = wannier_band_basis_array(ps_wfs, list(np.arange(nt - occ_ind // 2, nt)), 1)
    minus.solve_wannier_band_basis()
    plus.solve_wannier_band_basis()

    return np.asarray(minus._wannier_band_energy), np.asarray(plus._wannier_band_energy)


def _run_fragile_spin(mode: str):
    from spin_resolved_analysis import get_PsP_evals

    if mode == "fast":
        numkpts = 201
        n1, n2 = 101, 31
    else:
        numkpts = 1001
        n1, n2 = 501, 51

    model = _fragile_model()

    path = [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.0]]
    k_vec, k_dist, k_node = model.k_path(path, numkpts, report=False)
    k_dist, k_node = _normalize_k_path_to_legacy_units(k_dist, k_node)

    p2_evals = np.asarray([get_PsP_evals(model, [0, 0, 1], [4, 5], k) for k in k_vec], dtype=float)
    p6_evals = np.asarray([get_PsP_evals(model, [0, 0, 1], [0, 1, 2, 3, 4, 5], k) for k in k_vec], dtype=float)

    p2_minus, p2_plus = _spin_resolved_wilson_data(model, [4, 5], n1, n2)
    p6_minus, p6_plus = _spin_resolved_wilson_data(model, [0, 1, 2, 3, 4, 5], n1, n2)

    return {
        "k_dist": np.asarray(k_dist, dtype=float),
        "k_node": np.asarray(k_node, dtype=float),
        "p2_spin_evals": p2_evals,
        "p6_spin_evals": p6_evals,
        "p2_minus_wbe": p2_minus,
        "p2_plus_wbe": p2_plus,
        "p6_minus_wbe": p6_minus,
        "p6_plus_wbe": p6_plus,
    }


def _ti2d_model():
    from pythtb import tb_model

    sx = np.array([0, 1, 0, 0], dtype=complex)
    sy = np.array([0, 0, 1, 0], dtype=complex)
    sz = np.array([0, 0, 0, 1], dtype=complex)
    iunit = 1j

    epsilon = 1.0
    t1x = 0.8
    t1y = 1.2
    t2x = 1.3
    t2y = 0.9
    t_r = 0.8
    tphx = 0.3
    tphy = 0.4
    tmx = 0.3
    tmy = 0.2
    f011 = 0.0
    f012 = 0.0
    f021 = 0.0
    f022 = 0.0
    f031 = 0.0
    f032 = 0.0
    fcx10 = 1.0

    lat = [[1, 0], [0, 1]]
    orbs = [[0, 0], [0, 0]]

    model = tb_model(2, 2, lat, orbs, nspin=2)
    model.set_onsite([epsilon, -epsilon], mode="add")

    model.set_hop(-t1x / 2, 0, 0, [1, 0], mode="add")
    model.set_hop(t1x / 2, 1, 1, [1, 0], mode="add")
    model.set_hop(-t1y / 2, 0, 0, [0, 1], mode="add")
    model.set_hop(t1y / 2, 1, 1, [0, 1], mode="add")

    model.set_hop((t2x / (2 * iunit)) * (-iunit), 0, 1, [1, 0], mode="add")
    model.set_hop((t2x / (2 * iunit)) * (+iunit), 1, 0, [1, 0], mode="add")
    model.set_hop((t2y / (2 * iunit)) * sz, 0, 1, [0, 1], mode="add")
    model.set_hop((t2y / (2 * iunit)) * sz, 1, 0, [0, 1], mode="add")

    model.set_hop((t_r / (2 * iunit)) * sx, 0, 0, [0, 1], mode="add")
    model.set_hop((t_r / (2 * iunit)) * sx, 1, 1, [0, 1], mode="add")
    model.set_hop((-t_r / (2 * iunit)) * sy, 0, 0, [1, 0], mode="add")
    model.set_hop((-t_r / (2 * iunit)) * sy, 1, 1, [1, 0], mode="add")

    model.set_hop(tphx / 2, 0, 0, [1, 0], mode="add")
    model.set_hop(tphx / 2, 1, 1, [1, 0], mode="add")
    model.set_hop(tphy / 2, 0, 0, [0, 1], mode="add")
    model.set_hop(tphy / 2, 1, 1, [0, 1], mode="add")

    model.set_hop((tmx / 2) * (-iunit) * sx, 0, 1, [1, 0], mode="add")
    model.set_hop((tmx / 2) * (+iunit) * sx, 1, 0, [1, 0], mode="add")
    model.set_hop((tmy / 2) * (-iunit) * sy, 0, 1, [0, 1], mode="add")
    model.set_hop((tmy / 2) * (+iunit) * sy, 1, 0, [0, 1], mode="add")

    model.set_hop((f011 / (2 * iunit)) * sx, 0, 0, [1, 0], mode="add")
    model.set_hop((f011 / (2 * iunit)) * sx, 1, 1, [1, 0], mode="add")
    model.set_hop((f012 / (2 * iunit)) * sx, 0, 0, [0, 1], mode="add")
    model.set_hop((f012 / (2 * iunit)) * sx, 1, 1, [0, 1], mode="add")
    model.set_hop((f021 / (2 * iunit)) * sy, 0, 0, [1, 0], mode="add")
    model.set_hop((f021 / (2 * iunit)) * sy, 1, 1, [1, 0], mode="add")
    model.set_hop((f022 / (2 * iunit)) * sy, 0, 0, [0, 1], mode="add")
    model.set_hop((f022 / (2 * iunit)) * sy, 1, 1, [0, 1], mode="add")
    model.set_hop((f031 / (2 * iunit)) * sz, 0, 0, [1, 0], mode="add")
    model.set_hop((f031 / (2 * iunit)) * sz, 1, 1, [1, 0], mode="add")
    model.set_hop((f032 / (2 * iunit)) * sz, 0, 0, [0, 1], mode="add")
    model.set_hop((f032 / (2 * iunit)) * sz, 1, 1, [0, 1], mode="add")
    model.set_hop(fcx10 / 2, 0, 1, [1, 0], mode="add")
    model.set_hop(fcx10 / 2, 1, 0, [1, 0], mode="add")

    return model


def _run_ti2d_spin(mode: str):
    from spin_resolved_analysis import get_PsP_evals, get_PsP_evecs
    from nestedWilsonLib import wannier_band_basis_array
    from nestedWilsonLib import wf_array

    if mode == "fast":
        numkpts_bulk = 301
        numkpts_ribbon = 101
        n1, n2 = 31, 101
    else:
        numkpts_bulk = 1001
        numkpts_ribbon = 201
        n1, n2 = 51, 201

    model = _ti2d_model()
    nt = _nsta(model)

    gamma = [0.0, 0.0]
    x = [0.5, 0.0]
    y = [0.0, 0.5]
    m = [0.5, 0.5]
    path = [gamma, x, m, y, gamma, m, x, y]
    k_vec, k_dist, k_node = model.k_path(path, numkpts_bulk, report=False)
    k_dist, k_node = _normalize_k_path_to_legacy_units(k_dist, k_node)

    bulk_evals = _normalize_band_energies(_solve_all_compat(model, k_vec), nk=len(k_vec))
    spin_sz_evals = np.asarray([get_PsP_evals(model, [0, 0, 1], [0, 1], k) for k in k_vec], dtype=float)

    xribbon = _cut_piece_compat(model, 21, 0, glue=False)
    ribbon_path = [[-0.5], [0.0], [0.5]]
    xribbon_k_vec, xribbon_k_dist, xribbon_k_node = xribbon.k_path(ribbon_path, numkpts_ribbon, report=False)
    xribbon_k_dist, xribbon_k_node = _normalize_k_path_to_legacy_units(xribbon_k_dist, xribbon_k_node)
    ribbon_evals = _normalize_band_energies(_solve_all_compat(xribbon, xribbon_k_vec), nk=len(xribbon_k_vec))

    wf_arr = _build_wf_array(model, [n1, n2], [-0.5, -0.5])
    wbb = wannier_band_basis_array(wf_arr, [0, 1], 0)
    wbb.solve_wannier_band_basis()
    wilson_wbe = np.asarray(wbb._wannier_band_energy, dtype=float)

    k1_list = np.linspace(-0.5, 0.5, num=n1, endpoint=True)
    k2_list = np.linspace(-0.5, 0.5, num=n2, endpoint=True)
    ps_wfs = wf_array(model, [n1, n2])
    occ_ind = [0, 1]
    for i, k1 in enumerate(k1_list):
        for j, k2 in enumerate(k2_list):
            ps_wfs[i, j] = get_PsP_evecs(model=model, spin_dir=[0, 0, 1], occ=occ_ind, k=[k1, k2])
    ps_wfs.impose_pbc(0, 0)
    ps_wfs.impose_pbc(1, 1)

    minus = wannier_band_basis_array(ps_wfs, list(np.arange(len(occ_ind) // 2)), 0)
    plus = wannier_band_basis_array(ps_wfs, list(np.arange(nt - len(occ_ind) // 2, nt)), 0)
    minus.solve_wannier_band_basis()
    plus.solve_wannier_band_basis()

    return {
        "k_dist": np.asarray(k_dist, dtype=float),
        "k_node": np.asarray(k_node, dtype=float),
        "bulk_evals": bulk_evals,
        "spin_sz_evals": spin_sz_evals,
        "xribbon_k_dist": np.asarray(xribbon_k_dist, dtype=float),
        "xribbon_k_node": np.asarray(xribbon_k_node, dtype=float),
        "xribbon_evals": ribbon_evals,
        "wilson_wbe": wilson_wbe,
        "minus_wbe": np.asarray(minus._wannier_band_energy, dtype=float),
        "plus_wbe": np.asarray(plus._wannier_band_energy, dtype=float),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Run parity probes and save numeric outputs.")
    parser.add_argument("--repo-root", required=True, help="Repository root to import src modules from.")
    parser.add_argument("--case", required=True, choices=["rice_mele", "fragile_spin", "ti2d_spin"])
    parser.add_argument("--mode", default="fast", choices=["fast", "full"])
    parser.add_argument("--output", required=True, help="Output .npz file path.")
    return parser.parse_args()


def main():
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    _prepend_repo_src(repo_root)

    if args.case == "rice_mele":
        payload = _run_rice_mele(mode=args.mode)
    elif args.case == "ti2d_spin":
        payload = _run_ti2d_spin(mode=args.mode)
    else:
        payload = _run_fragile_spin(mode=args.mode)

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)


if __name__ == "__main__":
    main()
