"""
Time profile of the helical_HOTI_3D nested Wilson loop computation.
Tests with small grids first, then scales up.

Run from the src_v2 directory:
  cd src_v2
  python time_profile/profile_helical_HOTI_3D.py
"""

import sys
import os
import numpy as np
import timeit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pythtb import TBModel, WFArray, Lattice, Mesh
import nestedWilsonLib
from nestedWilsonLib import wannier_band_basis_array

# ===================== Model setup =====================

sx = np.array([0,1,0,0], dtype=complex)
sy = np.array([0,0,1,0], dtype=complex)
sz = np.array([0,0,0,1], dtype=complex)
s0 = np.array([1,0,0,0], dtype=complex)

pi = np.pi
I = +1j
m1 = -3.0; vx = 1.0; vz = 1.0; ux = 1.0; uz = 1.0
m2 = 0.3; m3 = 0.2; vy = 2.0; mv1 = -0.4; mv2 = 0.2
vH = 1.2; A_spin_mix = 0.5; f323 = 0.25
t_a = 11.0; t_b = -0.5; t_c = 1.5; t_d = 0.5

u3x = 0.35; u3y = 0.15; u3z = 0.31
lat = [[1,0,0],[0,1,0],[0,0,1]]
orbs = [[0,0,0],[0,0,0],[0,0,0],[0,0,0],
        [u3x,u3y,u3z],[u3x,u3y,u3z],[-u3x,-u3y,-u3z],[-u3x,-u3y,-u3z]]

def helicalHOTI():
    lattice = Lattice(lat, orbs, periodic_dirs=[0,1,2])
    model = TBModel(lattice, spinful=True)
    model.set_onsite([m1,m1,-m1,-m1,0.0,0.0,0.0,0.0], mode="add")
    model.set_onsite([m3,-m3,-m3,m3,0.0,0.0,0.0,0.0], mode="add")
    model.set_onsite([mv1,-mv1,mv1,-mv1,0.0,0.0,0.0,0.0], mode="add")
    model.set_hop(0.5*vx,0,0,[-1,0,0],mode="add"); model.set_hop(0.5*vx,1,1,[-1,0,0],mode="add")
    model.set_hop(-0.5*vx,2,2,[-1,0,0],mode="add"); model.set_hop(-0.5*vx,3,3,[-1,0,0],mode="add")
    model.set_hop(0.5*vy,0,0,[0,-1,0],mode="add"); model.set_hop(0.5*vy,1,1,[0,-1,0],mode="add")
    model.set_hop(-0.5*vy,2,2,[0,-1,0],mode="add"); model.set_hop(-0.5*vy,3,3,[0,-1,0],mode="add")
    model.set_hop(0.5*vz,0,0,[0,0,-1],mode="add"); model.set_hop(0.5*vz,1,1,[0,0,-1],mode="add")
    model.set_hop(-0.5*vz,2,2,[0,0,-1],mode="add"); model.set_hop(-0.5*vz,3,3,[0,0,-1],mode="add")
    model.set_hop(1*ux/(2*I),0,3,[-1,0,0],mode="add"); model.set_hop(-1*ux/(2*I),1,2,[-1,0,0],mode="add")
    model.set_hop(-1*ux/(2*I),2,1,[-1,0,0],mode="add"); model.set_hop(1*ux/(2*I),3,0,[-1,0,0],mode="add")
    model.set_hop(-1*uz/(2*I),0,2,[0,0,-1],mode="add"); model.set_hop(-1*uz/(2*I),1,3,[0,0,-1],mode="add")
    model.set_hop(-1*uz/(2*I),2,0,[0,0,-1],mode="add"); model.set_hop(-1*uz/(2*I),3,1,[0,0,-1],mode="add")
    model.set_hop(m2,0,1,[0,0,0],mode="add"); model.set_hop(-m2,2,3,[0,0,0],mode="add")
    model.set_hop(mv2,0,1,[0,0,0],mode="add"); model.set_hop(mv2,2,3,[0,0,0],mode="add")
    model.set_hop((-vH/(2*I))*(-I)*sz,0,2,[0,-1,0],mode="add")
    model.set_hop((-vH/(2*I))*(+I)*sz,1,3,[0,-1,0],mode="add")
    model.set_hop((-vH/(2*I))*(+I)*sz,2,0,[0,-1,0],mode="add")
    model.set_hop((-vH/(2*I))*(-I)*sz,3,1,[0,-1,0],mode="add")
    model.set_hop((-A_spin_mix/(2*I))*(-I)*sx,0,2,[0,0,-1],mode="add")
    model.set_hop((-A_spin_mix/(2*I))*(-I)*sx,1,3,[0,0,-1],mode="add")
    model.set_hop((-A_spin_mix/(2*I))*(+I)*sx,2,0,[0,0,-1],mode="add")
    model.set_hop((-A_spin_mix/(2*I))*(+I)*sx,3,1,[0,0,-1],mode="add")
    model.set_hop(f323*(-I)*sz,0,1,[0,0,0],mode="add")
    model.set_hop(f323*(+I)*sz,2,3,[0,0,0],mode="add")
    model.set_hop(t_a,4,6,[0,0,0],mode="add"); model.set_hop(t_a,5,7,[0,0,0],mode="add")
    model.set_onsite([0.0,0.0,0.0,0.0,t_b,t_b,t_b,t_b], mode="add")
    model.set_onsite([0.0,0.0,0.0,0.0,t_c,-t_c,t_c,-t_c], mode="add")
    model.set_hop(t_d,0,4,[0,0,0],mode="add"); model.set_hop(t_d,0,5,[0,0,0],mode="add")
    model.set_hop(t_d,0,6,[0,0,0],mode="add"); model.set_hop(t_d,0,7,[0,0,0],mode="add")
    model.set_hop(t_d,1,4,[0,0,0],mode="add"); model.set_hop(t_d,1,5,[0,0,0],mode="add")
    model.set_hop(t_d,1,6,[0,0,0],mode="add"); model.set_hop(t_d,1,7,[0,0,0],mode="add")
    return model

print("Constructing helical HOTI model (8 orbitals, spinful -> n_orb=16)...")
my_model = helicalHOTI()

# ===================== Test with different grid sizes =====================

energy_band_ind = [2,3,4,5,6,7]  # 6 occupied bands
dir1 = 2  # Wilson loop along kz
dir2 = 1  # nested along ky

window_1 = -0.02 * np.pi
window_2 = +0.02 * np.pi

grid_sizes = [
    (5, 5, 5),
    (11, 11, 11),
    (21, 11, 11),
    (51, 11, 11),
    (51, 31, 31),
    # (201, 31, 31),  # full size — uncomment if you want to wait
]

print(f"\n{'Grid':<20} {'solve_model':>12} {'solve_wannier':>14} {'nested_berry':>13} {'total':>10}")
print("-" * 72)

for (k1, k2, k3) in grid_sizes:
    timings = {}

    t0 = timeit.default_timer()
    mesh = Mesh(['k','k','k'])
    mesh.build_grid([k1, k2, k3], gamma_centered=True, k_endpoints=True)
    array1 = WFArray(my_model.lattice, mesh, spinful=True)
    array1.solve_model(my_model)
    timings["solve_model"] = timeit.default_timer() - t0

    t0 = timeit.default_timer()
    array2 = wannier_band_basis_array(array1, energy_band_ind, dir1)
    array2.solve_wannier_band_basis()
    timings["solve_wannier"] = timeit.default_timer() - t0

    t0 = timeit.default_timer()
    in_data = array2.nested_berry_phase([window_1, window_2], dir2, contin=False, berry_evals=True, wnum=2)
    out_data = array2.nested_berry_phase([window_2, window_1], dir2, contin=False, berry_evals=True, wnum=4)
    timings["nested_berry"] = timeit.default_timer() - t0

    total = sum(timings.values())
    grid_str = f"[{k1},{k2},{k3}]"
    print(f"{grid_str:<20} {timings['solve_model']:>11.3f}s {timings['solve_wannier']:>13.3f}s {timings['nested_berry']:>12.3f}s {total:>9.3f}s")

print("\nDone.")
