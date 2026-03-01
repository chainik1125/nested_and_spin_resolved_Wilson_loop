"""
Full section-by-section profiling of fragile_2D.py.

Tracks timing of every major computation section, with sub-component
breakdown for the expensive momentum-dependence loops (section 7).

Run from the src_v2 directory:
  cd src_v2
  python time_profile/profile_fragile_2D_full.py
"""

import sys
import os
import numpy as np
import timeit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pythtb import TBModel, WFArray, Lattice, Mesh
from nestedWilsonLib import wannier_band_basis_array

# ===================== Model setup (from fragile_2D.py) =====================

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

# ===================== Timing infrastructure =====================

timings = {}  # ordered dict of (label -> seconds)

def record(label, dt):
    timings[label] = dt
    print(f"  [{label}] {dt:.3f}s")

# ===================== Section 1: Bulk energy bands =====================

print("=" * 70)
print("Section 1: 2D bulk energy bands")
t0 = timeit.default_timer()
Gamma = [0.0,0.0]; X = [0.5,0.0]; M = [0.5,0.5]
(k_vec,k_dist,k_node) = my_model.k_path([Gamma,X,M,Gamma],1001,report=False)
evals = my_model.solve_ham(k_vec)
record("1_bulk_bands", timeit.default_timer() - t0)

# ===================== Section 2: Symmetry check =====================

print("\nSection 2: Symmetry check (C4, My)")
t0 = timeit.default_timer()
random_k_list = np.random.random((100,2))
for random_k in random_k_list:
    my_model.solve_ham(random_k)
    my_model.solve_ham(np.array([-random_k[1], random_k[0]]))
    my_model.solve_ham(np.array([random_k[0], -random_k[1]]))
record("2_symmetry_check", timeit.default_timer() - t0)

# ===================== Section 3: Ribbon bands =====================

print("\nSection 3: 1D ribbon energy bands")
t0 = timeit.default_timer()
xribbon = my_model.cut_piece(20,0,glue_edges=False)
(xk,xd,xn) = xribbon.k_path([[-0.5],[0.0],[0.5]],201,report=False)
xribbon.solve_ham(xk)
record("3a_ribbon_x", timeit.default_timer() - t0)

t0 = timeit.default_timer()
yribbon = my_model.cut_piece(20,1,glue_edges=False)
(yk,yd,yn) = yribbon.k_path([[-0.5],[0.0],[0.5]],201,report=False)
yribbon.solve_ham(yk)
record("3b_ribbon_y", timeit.default_timer() - t0)

# ===================== Section 4: Wilson loop P_2 (fragile bands) =====================

print("\nSection 4: Wilson loop for P_2 (2 fragile bands)")

t0 = timeit.default_timer()
mesh1 = Mesh(['k','k']); mesh1.build_grid([51,501], gamma_centered=False, k_endpoints=True)
a1 = WFArray(my_model.lattice, mesh1, spinful=True); a1.solve_model(my_model)
a2 = wannier_band_basis_array(a1,[4,5],0); a2.solve_wannier_band_basis()
record("4a_P2_kx_directed", timeit.default_timer() - t0)

t0 = timeit.default_timer()
mesh1 = Mesh(['k','k']); mesh1.build_grid([501,51], gamma_centered=False, k_endpoints=True)
a1 = WFArray(my_model.lattice, mesh1, spinful=True); a1.solve_model(my_model)
a2 = wannier_band_basis_array(a1,[4,5],1); a2.solve_wannier_band_basis()
record("4b_P2_ky_directed", timeit.default_timer() - t0)

# ===================== Section 5+6: Nested Wilson loop P_6 (fixed base point) =====================

print("\nSection 5+6: Nested Wilson loop P_6 (base=[0,0])")

# kx then ky
t0 = timeit.default_timer()
mesh1 = Mesh(['k','k']); mesh1.build_grid([51,501], gamma_centered=False, k_endpoints=True)
a1 = WFArray(my_model.lattice, mesh1, spinful=True); a1.solve_model(my_model)
t1 = timeit.default_timer()
record("5a_P6_solve_model_51x501", t1 - t0)

t0 = timeit.default_timer()
a2 = wannier_band_basis_array(a1,[0,1,2,3,4,5],0); a2.solve_wannier_band_basis()
t1 = timeit.default_timer()
record("5a_P6_solve_wannier_dir0", t1 - t0)

t0 = timeit.default_timer()
w1, w2 = -0.96*pi, +0.96*pi
a2.nested_berry_phase([w1,w2],0,contin=False,berry_evals=True,wnum=4)
a2.nested_berry_phase([w2,w1],0,contin=False,berry_evals=True,wnum=2)
record("6a_nested_berry_kx_ky", timeit.default_timer() - t0)

# ky then kx
t0 = timeit.default_timer()
mesh1 = Mesh(['k','k']); mesh1.build_grid([501,51], gamma_centered=False, k_endpoints=True)
a1 = WFArray(my_model.lattice, mesh1, spinful=True); a1.solve_model(my_model)
record("5b_P6_solve_model_501x51", timeit.default_timer() - t0)

t0 = timeit.default_timer()
a2 = wannier_band_basis_array(a1,[0,1,2,3,4,5],1); a2.solve_wannier_band_basis()
record("5b_P6_solve_wannier_dir1", timeit.default_timer() - t0)

t0 = timeit.default_timer()
a2.nested_berry_phase([w1,w2],0,contin=False,berry_evals=True,wnum=4)
a2.nested_berry_phase([w2,w1],0,contin=False,berry_evals=True,wnum=2)
record("6b_nested_berry_ky_kx", timeit.default_timer() - t0)

# ===================== Section 7: Momentum-dependence loops =====================

energy_band_ind = [0,1,2,3,4,5]
w1, w2 = -0.96*pi, +0.96*pi
N_base = 101

print(f"\nSection 7a: Momentum-dep loop 1 (kx base points, {N_base} iters)")

# Sub-component accumulators
loop1_build_mesh = 0.0
loop1_solve_model = 0.0
loop1_wba_init = 0.0
loop1_solve_wannier = 0.0
loop1_nested_berry = 0.0

t_loop1_start = timeit.default_timer()
for k in np.linspace(-0.5, 0.5, num=N_base, endpoint=True):
    t0 = timeit.default_timer()
    mesh1 = Mesh(['k','k'])
    k1_pts = np.linspace(k, k + 1.0, num=51, endpoint=True)
    k2_pts = np.linspace(0.0, 1.0, num=501, endpoint=True)
    custom_points = np.stack(np.meshgrid(k1_pts, k2_pts, indexing='ij'), axis=-1)
    mesh1.build_custom(custom_points)
    t1 = timeit.default_timer()
    loop1_build_mesh += t1 - t0

    a1 = WFArray(my_model.lattice, mesh1, spinful=True)
    a1.solve_model(my_model)
    t2 = timeit.default_timer()
    loop1_solve_model += t2 - t1

    a2 = wannier_band_basis_array(a1, energy_band_ind, 0)
    t3 = timeit.default_timer()
    loop1_wba_init += t3 - t2

    a2.solve_wannier_band_basis()
    t4 = timeit.default_timer()
    loop1_solve_wannier += t4 - t3

    a2.nested_berry_phase([w1,w2], 0, contin=False, berry_evals=True, wnum=4)
    a2.nested_berry_phase([w2,w1], 0, contin=False, berry_evals=True, wnum=2)
    t5 = timeit.default_timer()
    loop1_nested_berry += t5 - t4

t_loop1 = timeit.default_timer() - t_loop1_start
timings["7a_loop1_total"] = t_loop1
print(f"  [7a_loop1_total]        {t_loop1:.3f}s")
print(f"    build_mesh:           {loop1_build_mesh:.3f}s  ({100*loop1_build_mesh/t_loop1:.1f}%)")
print(f"    solve_model:          {loop1_solve_model:.3f}s  ({100*loop1_solve_model/t_loop1:.1f}%)")
print(f"    wba_init (deepcopy):  {loop1_wba_init:.3f}s  ({100*loop1_wba_init/t_loop1:.1f}%)")
print(f"    solve_wannier:        {loop1_solve_wannier:.3f}s  ({100*loop1_solve_wannier/t_loop1:.1f}%)")
print(f"    nested_berry_phase:   {loop1_nested_berry:.3f}s  ({100*loop1_nested_berry/t_loop1:.1f}%)")

print(f"\nSection 7b: Momentum-dep loop 2 (ky base points, {N_base} iters)")

loop2_build_mesh = 0.0
loop2_solve_model = 0.0
loop2_wba_init = 0.0
loop2_solve_wannier = 0.0
loop2_nested_berry = 0.0

t_loop2_start = timeit.default_timer()
for k in np.linspace(-0.5, 0.5, num=N_base, endpoint=True):
    t0 = timeit.default_timer()
    mesh1 = Mesh(['k','k'])
    k1_pts = np.linspace(0.0, 1.0, num=501, endpoint=True)
    k2_pts = np.linspace(k, k + 1.0, num=51, endpoint=True)
    custom_points = np.stack(np.meshgrid(k1_pts, k2_pts, indexing='ij'), axis=-1)
    mesh1.build_custom(custom_points)
    t1 = timeit.default_timer()
    loop2_build_mesh += t1 - t0

    a1 = WFArray(my_model.lattice, mesh1, spinful=True)
    a1.solve_model(my_model)
    t2 = timeit.default_timer()
    loop2_solve_model += t2 - t1

    a2 = wannier_band_basis_array(a1, energy_band_ind, 1)
    t3 = timeit.default_timer()
    loop2_wba_init += t3 - t2

    a2.solve_wannier_band_basis()
    t4 = timeit.default_timer()
    loop2_solve_wannier += t4 - t3

    a2.nested_berry_phase([w1,w2], 0, contin=False, berry_evals=True, wnum=4)
    a2.nested_berry_phase([w2,w1], 0, contin=False, berry_evals=True, wnum=2)
    t5 = timeit.default_timer()
    loop2_nested_berry += t5 - t4

t_loop2 = timeit.default_timer() - t_loop2_start
timings["7b_loop2_total"] = t_loop2
print(f"  [7b_loop2_total]        {t_loop2:.3f}s")
print(f"    build_mesh:           {loop2_build_mesh:.3f}s  ({100*loop2_build_mesh/t_loop2:.1f}%)")
print(f"    solve_model:          {loop2_solve_model:.3f}s  ({100*loop2_solve_model/t_loop2:.1f}%)")
print(f"    wba_init (deepcopy):  {loop2_wba_init:.3f}s  ({100*loop2_wba_init/t_loop2:.1f}%)")
print(f"    solve_wannier:        {loop2_solve_wannier:.3f}s  ({100*loop2_solve_wannier/t_loop2:.1f}%)")
print(f"    nested_berry_phase:   {loop2_nested_berry:.3f}s  ({100*loop2_nested_berry/t_loop2:.1f}%)")

# ===================== Summary =====================

print("\n" + "=" * 70)
print("TIMING SUMMARY")
print("=" * 70)

total = sum(timings.values())
for label, dt in timings.items():
    pct = 100 * dt / total
    bar = "#" * int(pct / 2)
    print(f"  {label:<35s} {dt:8.3f}s  {pct:5.1f}%  {bar}")
print(f"  {'TOTAL':<35s} {total:8.3f}s")

# Per-iteration averages
print("\n" + "-" * 70)
print(f"PER-ITERATION AVERAGES ({N_base} iterations each)")
print("-" * 70)
print(f"  Loop 1 (kx scan, [51,501] mesh):")
print(f"    build_mesh:           {loop1_build_mesh/N_base:.4f}s/iter")
print(f"    solve_model:          {loop1_solve_model/N_base:.4f}s/iter")
print(f"    wba_init (deepcopy):  {loop1_wba_init/N_base:.4f}s/iter")
print(f"    solve_wannier:        {loop1_solve_wannier/N_base:.4f}s/iter")
print(f"    nested_berry_phase:   {loop1_nested_berry/N_base:.4f}s/iter")
print(f"    TOTAL per iter:       {t_loop1/N_base:.4f}s/iter")
print(f"  Loop 2 (ky scan, [501,51] mesh):")
print(f"    build_mesh:           {loop2_build_mesh/N_base:.4f}s/iter")
print(f"    solve_model:          {loop2_solve_model/N_base:.4f}s/iter")
print(f"    wba_init (deepcopy):  {loop2_wba_init/N_base:.4f}s/iter")
print(f"    solve_wannier:        {loop2_solve_wannier/N_base:.4f}s/iter")
print(f"    nested_berry_phase:   {loop2_nested_berry/N_base:.4f}s/iter")
print(f"    TOTAL per iter:       {t_loop2/N_base:.4f}s/iter")
