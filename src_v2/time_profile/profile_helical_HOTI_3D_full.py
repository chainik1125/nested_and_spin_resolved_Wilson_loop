"""
Time the helical_HOTI_3D at production grid size [201,31,31].

Run from the src_v2 directory:
  cd src_v2
  python time_profile/profile_helical_HOTI_3D_full.py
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

# ===================== Production grid [201, 31, 31] =====================

print("Grid [201, 31, 31] — production parameters")
print(f"  8 orbitals x 2 spin = 16 states, 6 occupied bands")
print(f"  Total k-points: {201*31*31}")
print()

t0 = timeit.default_timer()
mesh = Mesh(['k','k','k'])
mesh.build_grid([201, 31, 31], gamma_centered=True, k_endpoints=True)
array1 = WFArray(my_model.lattice, mesh, spinful=True)
array1.solve_model(my_model)
t_solve = timeit.default_timer() - t0
print(f"  solve_model:          {t_solve:.3f}s")

t0 = timeit.default_timer()
array2 = wannier_band_basis_array(array1, [2,3,4,5,6,7], 2)
array2.solve_wannier_band_basis()
t_wannier = timeit.default_timer() - t0
print(f"  solve_wannier:        {t_wannier:.3f}s")

t0 = timeit.default_timer()
in_data = array2.nested_berry_phase([-0.02*pi, 0.02*pi], 1, contin=False, berry_evals=True, wnum=2)
out_data = array2.nested_berry_phase([0.02*pi, -0.02*pi], 1, contin=False, berry_evals=True, wnum=4)
t_nested = timeit.default_timer() - t0
print(f"  nested_berry_phase:   {t_nested:.3f}s")

total = t_solve + t_wannier + t_nested
print(f"\n  TOTAL:                {total:.3f}s")
print(f"\n  Breakdown: solve_model={100*t_solve/total:.1f}%, solve_wannier={100*t_wannier/total:.1f}%, nested_berry={100*t_nested/total:.1f}%")
