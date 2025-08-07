from EXCALIBUR.Objects import *
from EXCALIBUR.Grid3D import *
from EXCALIBUR.Integrator import *
from EXCALIBUR.Constants import *
import numpy as np
import matplotlib.pyplot as plt

N = 200
physical_size = 1000
grid = Grid3D(N, physical_size=physical_size)

M = 10**13  # Msun
M = 3827342418118.8184 * 0.72 # Msun
M = 1.411316e14 * 0.72  # Msun
R = 3  # Mpc
center = np.array([0.5, 0.5, 0.5]) * grid.physical_size  

halo = spherical_mass(M, R, center=center)
ellipsoidal_halo = ellipsoidal_mass(M, 2*R, R/2, center=center)

grid.set_density(halo.density)

grid.set_phi(grid.poisson_solver())

indices = np.indices((N, N, N), dtype=float)
x = (indices[0] + 0.5) * grid.dx
y = (indices[1] + 0.5) * grid.dx
z = (indices[2] + 0.5) * grid.dx
phi_analytical = halo.potential(x, y, z)

phi_poisson_slice = grid.get_slice(axis="z", quantity="phi", value=0.5)
phi_analytical_slice = phi_analytical[:, :, int(0.5 * N)]

plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.title("Potential from Poisson Solver")
plt.imshow(phi_poisson_slice, origin="lower", extent=[0, grid.physical_size, 0, grid.physical_size])
plt.colorbar(label="Potential (Poisson)")

plt.subplot(1, 2, 2)
plt.title("Potential from Analytical Solution")
plt.imshow(phi_analytical_slice, origin="lower", extent=[0, grid.physical_size, 0, grid.physical_size])
plt.colorbar(label="Potential (Analytical)")

plt.tight_layout()
plt.show()

difference = np.abs(phi_poisson_slice - phi_analytical_slice)

print("Maximum difference between potentials:", np.max(difference))

epsilon = 1e-10  
relative_difference = np.abs(phi_poisson_slice - phi_analytical_slice) / (np.abs(phi_analytical_slice) + epsilon)

plt.figure(figsize=(6, 6))
plt.title("Relative Difference Between Potentials")
plt.imshow(relative_difference, origin="lower", extent=[0, grid.physical_size, 0, grid.physical_size], cmap="viridis")
plt.colorbar(label="Relative Difference")
plt.xlabel("X [physical units]")
plt.ylabel("Y [physical units]")
plt.tight_layout()
plt.show()

print("Maximum relative difference between potentials:", np.max(relative_difference))