"""
Break down solve_wannier_band_basis into its core components.

For a 2D model with dir=0, it loops over N_perp perpendicular k-points,
each calling:
  1. _one_berry_loop_wilson_matrix (overlap + SVD + chain + VG + expand)
  2. _wilson_eigs (Schur decomposition + sort)

This script instruments a single call to solve_wannier_band_basis
with the [51,501] mesh used in the fragile_2D momentum-dependence loops.

Run from the src_v2 directory:
  cd src_v2
  python time_profile/profile_solve_wannier.py
"""

import sys
import os
import numpy as np
import timeit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pythtb import TBModel, WFArray, Lattice, Mesh
from nestedWilsonLib import wannier_band_basis_array, _one_berry_loop_wilson_matrix, _wilson_eigs, VG_mat

# ===================== Model setup =====================

sx = np.array([0,1,0,0], dtype=complex)
sy = np.array([0,0,1,0], dtype=complex)
sz = np.array([0,0,0,1], dtype=complex)
s0 = np.array([1,0,0,0], dtype=complex)

pi = np.pi
I = +1j
t1 = 5.0; t2 = 1.5; vm = -1.5; tPH = 0.1; vs = 1.3; vMz = 0.4
vmu = 8.25*vm; vC = 4.0; vCS = 0.45*vC

lat = [[1,0],[0,1]]
orbs = [[0,0],[0,0],[0.5,0],[0,0.5]]

def fragile_2D_model():
    lattice = Lattice(lat, orbs, periodic_dirs=[0,1])
    model = TBModel(lattice, spinful=True)
    model.set_hop(t1/2,0,0,[1,0],mode="add"); model.set_hop(-t1/2,1,1,[1,0],mode="add")
    model.set_hop(t1/2,0,0,[0,1],mode="add"); model.set_hop(-t1/2,1,1,[0,1],mode="add")
    model.set_hop(t2/2,0,1,[1,0],mode="add"); model.set_hop(t2/2,1,0,[1,0],mode="add")
    model.set_hop(-t2/2,0,1,[0,1],mode="add"); model.set_hop(-t2/2,1,0,[0,1],mode="add")
    model.set_onsite([vm,-vm,vmu,vmu],mode="add")
    model.set_hop(tPH/2,0,0,[1,0],mode="add"); model.set_hop(tPH/2,1,1,[1,0],mode="add")
    model.set_hop(tPH/2,0,0,[0,1],mode="add"); model.set_hop(tPH/2,1,1,[0,1],mode="add")
    model.set_hop(-I*vs/((2*I)**2)*sz,0,1,[1,1],mode="add")
    model.set_hop(I*vs/((2*I)**2)*sz,1,0,[1,1],mode="add")
    model.set_hop(I*vs/((2*I)**2)*sz,0,1,[1,-1],mode="add")
    model.set_hop(-I*vs/((2*I)**2)*sz,1,0,[1,-1],mode="add")
    model.set_hop(sy*vMz/(2*I),0,0,[1,0],mode="add"); model.set_hop(-sy*vMz/(2*I),1,1,[1,0],mode="add")
    model.set_hop(-sx*vMz/(2*I),0,0,[0,1],mode="add"); model.set_hop(sx*vMz/(2*I),1,1,[0,1],mode="add")
    model.set_hop(vC/2,1,2,[0,0],mode="add"); model.set_hop(vC/2,1,2,[-1,0],mode="add")
    model.set_hop(vC/2,1,3,[0,0],mode="add"); model.set_hop(vC/2,1,3,[0,-1],mode="add")
    model.set_hop(0.5*sy*I*vCS,1,2,[0,0],mode="add"); model.set_hop(-0.5*sy*I*vCS,1,2,[-1,0],mode="add")
    model.set_hop(-0.5*sx*I*vCS,1,3,[0,0],mode="add"); model.set_hop(+0.5*sx*I*vCS,1,3,[0,-1],mode="add")
    return model

my_model = fragile_2D_model()

# ===================== Prepare a solved WFArray =====================

print("Preparing solved WFArray [51, 501]...")
mesh1 = Mesh(['k','k']); mesh1.build_grid([51,501], gamma_centered=False, k_endpoints=True)
a1 = WFArray(my_model.lattice, mesh1, spinful=True)
a1.solve_model(my_model)
print(f"  _wfs shape: {a1._wfs.shape}")  # [51, 501, 8, 4, 2]

energy_band_ind = [0,1,2,3,4,5]
dir1 = 0  # Wilson loop along kx (axis 0), perpendicular is ky (axis 1, 501 pts)

# ===================== Manual solve_wannier with sub-timing =====================

print(f"\nProfiling solve_wannier_band_basis(dir={dir1}) with {a1._wfs.shape[1]} perp k-points...")
print(f"  Wilson loop along axis {dir1}: {a1._wfs.shape[dir1]} k-points")
print(f"  Perpendicular axis: {a1._wfs.shape[1]} k-points")
print(f"  nocc={len(energy_band_ind)}, nstate={my_model.nstate}")

VG = VG_mat(my_model, my_model.periodic_dirs[dir1])

N_perp = a1._wfs.shape[1]

# Time accumulators
t_wf_slice = 0.0
t_wilson_matrix = 0.0
t_wilson_eigs = 0.0

# Further breakdown of _one_berry_loop_wilson_matrix
t_flatten = 0.0
t_projector_check = 0.0
t_overlap = 0.0
t_svd = 0.0
t_chain = 0.0
t_vg_boundary = 0.0
t_expand = 0.0

for i in range(N_perp):
    # 1. Slice wavefunctions
    t0 = timeit.default_timer()
    wf_use = a1._wfs[:, i, :, :][:, energy_band_ind, :]
    t1 = timeit.default_timer()
    t_wf_slice += t1 - t0

    # 2. Wilson matrix computation (manual breakdown)
    wf = wf_use
    nocc = wf.shape[1]
    nkpt = wf.shape[0]

    t0 = timeit.default_timer()
    wf_flat = wf.reshape(nkpt, nocc, -1)
    nstate = wf_flat.shape[2]
    t1 = timeit.default_timer()
    t_flatten += t1 - t0

    t0 = timeit.default_timer()
    V0 = wf_flat[0].T
    VN = wf_flat[-1].T
    Pk = V0 @ V0.conj().T
    PkG = VN @ VN.conj().T
    assert np.max(np.abs(Pk - Pk @ Pk)) < 1.0E-8
    assert np.max(np.abs(PkG - PkG @ PkG)) < 1.0E-8
    assert np.max(np.abs(PkG - VG.conj().T @ Pk @ VG)) < 1.0E-8
    t1 = timeit.default_timer()
    t_projector_check += t1 - t0

    t0 = timeit.default_timer()
    ovr_mats = wf_flat[:-1].conj() @ wf_flat[1:].swapaxes(-2, -1)
    t1 = timeit.default_timer()
    t_overlap += t1 - t0

    t0 = timeit.default_timer()
    U_svd, _, Vh_svd = np.linalg.svd(ovr_mats, full_matrices=False)
    U_link = U_svd @ Vh_svd
    t1 = timeit.default_timer()
    t_svd += t1 - t0

    t0 = timeit.default_timer()
    W_band = U_link[0]
    for j in range(1, len(U_link)):
        W_band = W_band @ U_link[j]
    t1 = timeit.default_timer()
    t_chain += t1 - t0

    t0 = timeit.default_timer()
    VG_overlap = wf_flat[-1].conj() @ (VG.conj().T @ wf_flat[0].T)
    U_svd_vg, _, Vh_svd_vg = np.linalg.svd(VG_overlap, full_matrices=False)
    U_link_vg = U_svd_vg @ Vh_svd_vg
    W_band = W_band @ U_link_vg
    t1 = timeit.default_timer()
    t_vg_boundary += t1 - t0

    t0 = timeit.default_timer()
    wilson_matrix = V0 @ W_band @ V0.conj().T
    t1 = timeit.default_timer()
    t_expand += t1 - t0

    t_wilson_matrix += (t_flatten + t_projector_check + t_overlap + t_svd
                        + t_chain + t_vg_boundary + t_expand) - t_wilson_matrix  # wrong accumulation, fix below

    # 3. Wilson eigs
    t0 = timeit.default_timer()
    _wilson_eigs(my_model, wilson_matrix, wnum=len(energy_band_ind))
    t1 = timeit.default_timer()
    t_wilson_eigs += t1 - t0

# Total from sub-components
t_wilson_total = t_flatten + t_projector_check + t_overlap + t_svd + t_chain + t_vg_boundary + t_expand
t_all = t_wf_slice + t_wilson_total + t_wilson_eigs

print(f"\n{'='*70}")
print(f"solve_wannier_band_basis BREAKDOWN ({N_perp} perpendicular k-points)")
print(f"{'='*70}")
print(f"  {'Component':<30s} {'Total (s)':>10} {'Per call':>10} {'%':>7}")
print(f"  {'-'*60}")
print(f"  {'wf_slice':<30s} {t_wf_slice:>10.4f} {t_wf_slice/N_perp:>10.6f} {100*t_wf_slice/t_all:>6.1f}%")
print(f"  {'--- Wilson matrix ---':<30s}")
print(f"  {'  flatten':<30s} {t_flatten:>10.4f} {t_flatten/N_perp:>10.6f} {100*t_flatten/t_all:>6.1f}%")
print(f"  {'  projector_check':<30s} {t_projector_check:>10.4f} {t_projector_check/N_perp:>10.6f} {100*t_projector_check/t_all:>6.1f}%")
print(f"  {'  overlap (matmul)':<30s} {t_overlap:>10.4f} {t_overlap/N_perp:>10.6f} {100*t_overlap/t_all:>6.1f}%")
print(f"  {'  SVD':<30s} {t_svd:>10.4f} {t_svd/N_perp:>10.6f} {100*t_svd/t_all:>6.1f}%")
print(f"  {'  chain multiply':<30s} {t_chain:>10.4f} {t_chain/N_perp:>10.6f} {100*t_chain/t_all:>6.1f}%")
print(f"  {'  VG boundary':<30s} {t_vg_boundary:>10.4f} {t_vg_boundary/N_perp:>10.6f} {100*t_vg_boundary/t_all:>6.1f}%")
print(f"  {'  expand to full basis':<30s} {t_expand:>10.4f} {t_expand/N_perp:>10.6f} {100*t_expand/t_all:>6.1f}%")
print(f"  {'  WILSON MATRIX SUBTOTAL':<30s} {t_wilson_total:>10.4f} {t_wilson_total/N_perp:>10.6f} {100*t_wilson_total/t_all:>6.1f}%")
print(f"  {'-'*60}")
print(f"  {'wilson_eigs (Schur)':<30s} {t_wilson_eigs:>10.4f} {t_wilson_eigs/N_perp:>10.6f} {100*t_wilson_eigs/t_all:>6.1f}%")
print(f"  {'-'*60}")
print(f"  {'TOTAL':<30s} {t_all:>10.4f} {t_all/N_perp:>10.6f} {'100.0%':>7}")

# Also show what the shapes look like
print(f"\n  Key array shapes:")
print(f"    wf_use:    [{nkpt}, {nocc}, 4, 2]  (kpnt, band, orb, spin)")
print(f"    wf_flat:   [{nkpt}, {nocc}, {nstate}]  (kpnt, band, orb*spin)")
print(f"    ovr_mats:  [{nkpt-1}, {nocc}, {nocc}]  (overlaps)")
print(f"    W_band:    [{nocc}, {nocc}]")
print(f"    wilson_mat:[{nstate}, {nstate}]")
