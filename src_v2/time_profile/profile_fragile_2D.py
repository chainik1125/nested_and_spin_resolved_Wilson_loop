"""
Profile _one_nested_berry_loop_wannier_window using the fragile_2D model.

Model dimensions:
  n_orb = 8 (4 orbitals x 2 spin), 6 occupied bands
  wnum = 4 (inner) / 2 (outer), N = 501 k-points along loop

Run from the src_v2 directory:
  cd src_v2
  python time_profile/profile_fragile_2D.py
"""

import sys
import os
import numpy as np
import timeit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pythtb import TBModel, WFArray, Lattice, Mesh
import nestedWilsonLib
from nestedWilsonLib import wannier_band_basis_array
from line_profiler import LineProfiler

# ===================== Model setup (from fragile_2D.py) =====================

# Pauli matrices
sx = np.array([0,1,0,0], dtype=complex)
sy = np.array([0,0,1,0], dtype=complex)
sz = np.array([0,0,0,1], dtype=complex)
s0 = np.array([1,0,0,0], dtype=complex)

pi = np.pi
I = +1j
t1 = 5.0
t2 = 1.5
vm = -1.5
tPH = 0.1
vs = 1.3
vMz = 0.4
vmu = 8.25 * vm
vC = 4.0
vCS = 0.45 * vC

lat = [[1,0],[0,1]]
x1 = [0,0]
x2 = [0,0]
x2cx = [0.5,0]
x2cy = [0,0.5]
orbs = [x1, x2, x2cx, x2cy]

def fragile_2D_model():
    lattice = Lattice(lat, orbs, periodic_dirs=[0,1])
    model = TBModel(lattice, spinful=True)
    model.set_hop(t1/2, 0, 0, [1,0], mode="add")
    model.set_hop(-t1/2, 1, 1, [1,0], mode="add")
    model.set_hop(t1/2, 0, 0, [0,1], mode="add")
    model.set_hop(-t1/2, 1, 1, [0,1], mode="add")
    model.set_hop(t2/2, 0, 1, [1,0], mode="add")
    model.set_hop(t2/2, 1, 0, [1,0], mode="add")
    model.set_hop(-t2/2, 0, 1, [0,1], mode="add")
    model.set_hop(-t2/2, 1, 0, [0,1], mode="add")
    model.set_onsite([vm, -vm, vmu, vmu], mode="add")
    model.set_hop(tPH/2, 0, 0, [1,0], mode="add")
    model.set_hop(tPH/2, 1, 1, [1,0], mode="add")
    model.set_hop(tPH/2, 0, 0, [0,1], mode="add")
    model.set_hop(tPH/2, 1, 1, [0,1], mode="add")
    model.set_hop(-I*vs/((2*I)**2)*sz, 0, 1, [1,1], mode="add")
    model.set_hop(I*vs/((2*I)**2)*sz, 1, 0, [1,1], mode="add")
    model.set_hop(I*vs/((2*I)**2)*sz, 0, 1, [1,-1], mode="add")
    model.set_hop(-I*vs/((2*I)**2)*sz, 1, 0, [1,-1], mode="add")
    model.set_hop(sy*vMz/(2*I), 0, 0, [1,0], mode="add")
    model.set_hop(-sy*vMz/(2*I), 1, 1, [1,0], mode="add")
    model.set_hop(-sx*vMz/(2*I), 0, 0, [0,1], mode="add")
    model.set_hop(sx*vMz/(2*I), 1, 1, [0,1], mode="add")
    model.set_hop(vC/2, 1, 2, [0,0], mode="add")
    model.set_hop(vC/2, 1, 2, [-1,0], mode="add")
    model.set_hop(vC/2, 1, 3, [0,0], mode="add")
    model.set_hop(vC/2, 1, 3, [0,-1], mode="add")
    model.set_hop(0.5*sy*I*vCS, 1, 2, [0,0], mode="add")
    model.set_hop(-0.5*sy*I*vCS, 1, 2, [-1,0], mode="add")
    model.set_hop(-0.5*sx*I*vCS, 1, 3, [0,0], mode="add")
    model.set_hop(+0.5*sx*I*vCS, 1, 3, [0,-1], mode="add")
    return model

print("Constructing fragile_2D model...")
my_model = fragile_2D_model()

# ===================== Wilson loop setup =====================

print("Building Wannier band basis (51x501 mesh, 6 occupied bands, spinful)...")
t0 = timeit.default_timer()

dir1 = 0
energy_band_ind = [0,1,2,3,4,5]
mesh1 = Mesh(['k','k'])
mesh1.build_grid([51, 501], gamma_centered=False, k_endpoints=True)
array1 = WFArray(my_model.lattice, mesh1, spinful=True)
array1.solve_model(my_model)
array2 = wannier_band_basis_array(array1, energy_band_ind, dir1)
array2.solve_wannier_band_basis()

print(f"Setup done in {timeit.default_timer() - t0:.2f}s\n")

window_1 = -0.96 * np.pi
window_2 = +0.96 * np.pi

# ===================== Profile =====================

lp = LineProfiler()
lp.add_function(nestedWilsonLib._one_nested_berry_loop_wannier_window)

print("Profiling nested_berry_phase (inner window, wnum=4)...")
t0 = timeit.default_timer()
lp.enable_by_count()
nested_inner = array2.nested_berry_phase(
    [window_1, window_2], 0, contin=False, berry_evals=True, wnum=4
)
lp.disable_by_count()
t_inner = timeit.default_timer() - t0
print(f"  inner: {t_inner:.4f}s")

print("Profiling nested_berry_phase (outer window, wnum=2)...")
t0 = timeit.default_timer()
lp.enable_by_count()
nested_outer = array2.nested_berry_phase(
    [window_2, window_1], 0, contin=False, berry_evals=True, wnum=2
)
lp.disable_by_count()
t_outer = timeit.default_timer() - t0
print(f"  outer: {t_outer:.4f}s")

# ===================== Results =====================

print("\n" + "=" * 70)
print("PROFILING RESULTS")
print(f"Total wall time: inner={t_inner:.4f}s + outer={t_outer:.4f}s = {t_inner+t_outer:.4f}s")
print("=" * 70)
lp.print_stats()

print("\nSanity check — nested Wilson loop eigenphases (units of pi):")
print(f"  inner: {nested_inner / np.pi}")
print(f"  outer: {nested_outer / np.pi}")
