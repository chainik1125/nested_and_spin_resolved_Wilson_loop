"""
Profile _one_nested_berry_loop_wannier_window using line_profiler.

Uses the BBH quadrupole 2D model as the test case:
  n_orb = 4, wnum = 1, N = 101 k-points.

Run from the src_v2 directory:
  cd src_v2
  python time_profile/profile_nested_berry_loop.py
"""

import sys
import os
import numpy as np

# ensure src_v2 is on the path so we can import nestedWilsonLib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pythtb import TBModel, WFArray, Lattice, Mesh
import nestedWilsonLib
from nestedWilsonLib import wannier_band_basis_array
from line_profiler import LineProfiler

# ===================== Model setup (from BBH_quadrupole_2D.py) =====================

gamma_x = 0.75
lambda_x = 1.0
gamma_y = 0.75
lambda_y = 1.0

lat = [[1.0, 0.0], [0.0, 1.0]]
orbs = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]

lattice = Lattice(lat, orbs, periodic_dirs=[0, 1])
my_model = TBModel(lattice, spinful=False)

my_model.set_hop(gamma_x, 0, 2, [0, 0], mode="add")
my_model.set_hop(gamma_x, 1, 3, [0, 0], mode="add")
my_model.set_hop(gamma_y, 0, 3, [0, 0], mode="add")
my_model.set_hop(-gamma_y, 1, 2, [0, 0], mode="add")
my_model.set_hop(lambda_x, 0, 2, [1, 0], mode="add")
my_model.set_hop(lambda_x, 3, 1, [1, 0], mode="add")
my_model.set_hop(lambda_y, 0, 3, [0, 1], mode="add")
my_model.set_hop(-lambda_y, 2, 1, [0, 1], mode="add")

# ===================== Wilson loop setup =====================

print("Building Wannier band basis...")
dir1 = 0
energy_band_ind = [0, 1]
mesh1 = Mesh(['k', 'k'])
mesh1.build_grid([101, 101], gamma_centered=True, k_endpoints=True)
array1 = WFArray(my_model.lattice, mesh1)
array1.solve_model(my_model)
array2 = wannier_band_basis_array(array1, energy_band_ind, dir1)
array2.solve_wannier_band_basis()
print("Done.\n")

window_1 = -0.75 * np.pi
window_2 = +0.0 * np.pi

# ===================== Profile =====================

lp = LineProfiler()
lp.add_function(nestedWilsonLib._one_nested_berry_loop_wannier_window)

print("Profiling nested_berry_phase (inner window)...")
lp.enable_by_count()
nested_inner = array2.nested_berry_phase(
    [window_1, window_2], 0, contin=False, berry_evals=True, wnum=1
)
lp.disable_by_count()

print("Profiling nested_berry_phase (outer window)...")
lp.enable_by_count()
nested_outer = array2.nested_berry_phase(
    [window_2, window_1], 0, contin=False, berry_evals=True, wnum=1
)
lp.disable_by_count()

# ===================== Results =====================

print("\n" + "=" * 70)
print("PROFILING RESULTS")
print("=" * 70)
lp.print_stats()

# Sanity check: print the physics result too
print("\nSanity check — nested Wilson loop eigenphases (units of pi):")
print(f"  inner: {nested_inner / np.pi}")
print(f"  outer: {nested_outer / np.pi}")
