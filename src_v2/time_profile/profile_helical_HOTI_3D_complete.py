"""
Full timing of helical_HOTI_3D example, step by step (reduced parameters).

Run from the src_v2 directory:
  cd src_v2
  python time_profile/profile_helical_HOTI_3D_complete.py
"""

import sys
import os
import numpy as np
import timeit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pythtb import TBModel, WFArray, Lattice, Mesh
from nestedWilsonLib import wannier_band_basis_array

sx = np.array([0,1,0,0], dtype=complex)
sy = np.array([0,0,1,0], dtype=complex)
sz = np.array([0,0,0,1], dtype=complex)

pi = np.pi; I = +1j
m1=-3.0; vx=1.0; vz=1.0; ux=1.0; uz=1.0; m2=0.3; m3=0.2
vy=2.0; mv1=-0.4; mv2=0.2; vH=1.2; A_spin_mix=0.5; f323=0.25
t_a=11.0; t_b=-0.5; t_c=1.5; t_d=0.5
u3x=0.35; u3y=0.15; u3z=0.31

lat=[[1,0,0],[0,1,0],[0,0,1]]
orbs=[[0,0,0],[0,0,0],[0,0,0],[0,0,0],
      [u3x,u3y,u3z],[u3x,u3y,u3z],[-u3x,-u3y,-u3z],[-u3x,-u3y,-u3z]]

def helicalHOTI():
    lattice = Lattice(lat, orbs, periodic_dirs=[0,1,2])
    model = TBModel(lattice, spinful=True)
    model.set_onsite([m1,m1,-m1,-m1,0,0,0,0],mode="add")
    model.set_onsite([m3,-m3,-m3,m3,0,0,0,0],mode="add")
    model.set_onsite([mv1,-mv1,mv1,-mv1,0,0,0,0],mode="add")
    model.set_hop(0.5*vx,0,0,[-1,0,0],mode="add"); model.set_hop(0.5*vx,1,1,[-1,0,0],mode="add")
    model.set_hop(-0.5*vx,2,2,[-1,0,0],mode="add"); model.set_hop(-0.5*vx,3,3,[-1,0,0],mode="add")
    model.set_hop(0.5*vy,0,0,[0,-1,0],mode="add"); model.set_hop(0.5*vy,1,1,[0,-1,0],mode="add")
    model.set_hop(-0.5*vy,2,2,[0,-1,0],mode="add"); model.set_hop(-0.5*vy,3,3,[0,-1,0],mode="add")
    model.set_hop(0.5*vz,0,0,[0,0,-1],mode="add"); model.set_hop(0.5*vz,1,1,[0,0,-1],mode="add")
    model.set_hop(-0.5*vz,2,2,[0,0,-1],mode="add"); model.set_hop(-0.5*vz,3,3,[0,0,-1],mode="add")
    model.set_hop(ux/(2*I),0,3,[-1,0,0],mode="add"); model.set_hop(-ux/(2*I),1,2,[-1,0,0],mode="add")
    model.set_hop(-ux/(2*I),2,1,[-1,0,0],mode="add"); model.set_hop(ux/(2*I),3,0,[-1,0,0],mode="add")
    model.set_hop(-uz/(2*I),0,2,[0,0,-1],mode="add"); model.set_hop(-uz/(2*I),1,3,[0,0,-1],mode="add")
    model.set_hop(-uz/(2*I),2,0,[0,0,-1],mode="add"); model.set_hop(-uz/(2*I),3,1,[0,0,-1],mode="add")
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
    model.set_onsite([0,0,0,0,t_b,t_b,t_b,t_b],mode="add")
    model.set_onsite([0,0,0,0,t_c,-t_c,t_c,-t_c],mode="add")
    for orb in [4,5,6,7]:
        model.set_hop(t_d,0,orb,[0,0,0],mode="add")
        model.set_hop(t_d,1,orb,[0,0,0],mode="add")
    return model

my_model = helicalHOTI()

timings = {}

# --- 1. Bulk energy bands ---
t0 = timeit.default_timer()
GM=[0,0,0]; X=[0.5,0,0]; Y=[0,0.5,0]; S=[0.5,0.5,0]
Z=[0,0,0.5]; U=[0.5,0,0.5]; T=[0,0.5,0.5]; R=[0.5,0.5,0.5]
path=[GM,X,S,Y,GM,Z,U,R,T,Z,Y,T,U,X,S,R,GM]
(k_vec,k_dist,k_node) = my_model.k_path(path, 201, report=False)
evals = my_model.solve_ham(k_vec)
timings["1. Bulk energy bands"] = timeit.default_timer() - t0

# --- 2. Slab energy bands (finite along z, 8 layers) ---
t0 = timeit.default_timer()
zslab = my_model.cut_piece(8, 2, glue_edges=False)
timings["2a. cut_piece (z-slab, 8 layers)"] = timeit.default_timer() - t0

t0 = timeit.default_timer()
slab_path = [[0,0],[0.5,0],[0.5,0.5],[0,0.5],[0,0],[0.5,0.5],[0.5,0],[0,0.5]]
(zslab_k_vec, zslab_k_dist, zslab_k_node) = zslab.k_path(slab_path, 101, report=False)
zslab_evals = zslab.solve_ham(zslab_k_vec)
timings["2b. Slab band structure"] = timeit.default_timer() - t0

# --- 3. Slab Wilson loop ---
t0 = timeit.default_timer()
mesh = Mesh(['k','k']); mesh.build_grid([51,21], gamma_centered=True, k_endpoints=True)
zslab_array = WFArray(zslab.lattice, mesh, spinful=True); zslab_array.solve_model(zslab)
zslab_phs = zslab_array.berry_phase(axis_idx=1, state_idx=np.arange(zslab.nstate//2), berry_evals=True, contin=False)
timings["3. Slab Wilson loop [51,21]"] = timeit.default_timer() - t0

# --- 4. Rod energy bands (finite along y and z, 8x8) ---
t0 = timeit.default_timer()
temp = my_model.cut_piece(8, 1, glue_edges=False)
xrod = temp.cut_piece(8, 2, glue_edges=False)
(xrod_k_vec, xrod_k_dist, xrod_k_node) = xrod.k_path([[-0.5],[0],[0.5]], 51, report=False)
xrod_evals = xrod.solve_ham(xrod_k_vec)
timings["4. Rod bands (8x8 cut, 51 kpts)"] = timeit.default_timer() - t0

# --- 5a. Wilson loop P_4 [5,51,21] ---
t0 = timeit.default_timer()
mesh = Mesh(['k','k','k']); mesh.build_grid([5,51,21], gamma_centered=True, k_endpoints=True)
my_array = WFArray(my_model.lattice, mesh, spinful=True); my_array.solve_model(my_model)
phs = my_array.berry_phase(axis_idx=2, state_idx=[4,5,6,7], berry_evals=True, contin=False)
timings["5a. Wilson loop P_4 [5,51,21]"] = timeit.default_timer() - t0

# --- 5b. Wilson loop P_6 [5,51,21] ---
t0 = timeit.default_timer()
mesh = Mesh(['k','k','k']); mesh.build_grid([5,51,21], gamma_centered=True, k_endpoints=True)
my_array = WFArray(my_model.lattice, mesh, spinful=True); my_array.solve_model(my_model)
phs = my_array.berry_phase(axis_idx=2, state_idx=[2,3,4,5,6,7], berry_evals=True, contin=False)
timings["5b. Wilson loop P_6 [5,51,21]"] = timeit.default_timer() - t0

# --- 6. Nested Wilson loop [51,11,11] ---
t0 = timeit.default_timer()
mesh = Mesh(['k','k','k']); mesh.build_grid([51,11,11], gamma_centered=True, k_endpoints=True)
array1 = WFArray(my_model.lattice, mesh, spinful=True); array1.solve_model(my_model)
timings["6a. solve_model [51,11,11]"] = timeit.default_timer() - t0

t0 = timeit.default_timer()
array2 = wannier_band_basis_array(array1, [2,3,4,5,6,7], 2)
array2.solve_wannier_band_basis()
timings["6b. solve_wannier (6 bands, dir=2)"] = timeit.default_timer() - t0

t0 = timeit.default_timer()
window_1 = -0.02*pi; window_2 = 0.02*pi
in_data = array2.nested_berry_phase([window_1, window_2], 1, contin=False, berry_evals=True, wnum=2)
out_data = array2.nested_berry_phase([window_2, window_1], 1, contin=False, berry_evals=True, wnum=4)
timings["6c. nested_berry_phase"] = timeit.default_timer() - t0

# ===================== Print results =====================

total = sum(timings.values())

print("\n" + "=" * 72)
print("HELICAL_HOTI_3D FULL EXAMPLE — STEP-BY-STEP TIMING")
print("=" * 72)
print(f"{'Step':<45} {'Time (s)':>10} {'% Total':>8}")
print("-" * 72)
for name, t in timings.items():
    print(f"{name:<45} {t:>10.3f} {100*t/total:>7.1f}%")
print("-" * 72)
print(f"{'TOTAL':<45} {total:>10.3f} {'100.0%':>8}")

# Sanity check
print(f"\nNested Wilson loop eigenphases (inner, units of pi):")
for i in range(min(5, in_data.shape[0])):
    print(f"  kx[{i}]: {in_data[i]/pi}")
