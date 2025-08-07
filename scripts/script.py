import numpy as np
from EXCALIBUR.Objects import *
from EXCALIBUR.Integrator import *
from EXCALIBUR.Grid3D import *
import matplotlib.pyplot as plt
from numba import njit, jit

N = 2**8 # = 256, and 1000/256 = 3.90625 Mpc
physical_size = 1000 # Mpc
grid = Grid3D(N, physical_size=physical_size)

M = 10**13  # Msun
R = grid.dx  # Mpc
center = (0.5, 0.5, 0.5) * physical_size  # Centre de la sphère

halo = spherical_mass(M, R, center, density_type='uniform')

grid.set_phi(halo.potential)
grid.set_density(halo.uniform_density)
grid.compute_gradients()
#grid.save(filename="halo_test.npz")
#grid.load(filename="halo_test.npz")

print("Grid defined")

# Photon integration
# Initial conditions
c = 3e8  # m/s
c = c * 3.24078e-23 / (60*60*24*365.25*1e9)  # Mpc/Gyr

observing_angle = (np.pi/4, np.pi/4)  # Theta, Phi in radians
observer_position = (0, 0, 0)  # Position de l'observateur
aperture_angle = np.pi / 8  # Angle d'ouverture en radians, en degré: 7.5°


n_photons = 100
photons = np.zeros((n_photons, 8))  # 8 variables: t, x, y, z, dt/dlambda, dx/dlambda, dy/dlambda, dz/dlambda

photons[:, 0:4] = np.array([0, 0, 0, 0]) 
speeds = generate_speed_in_cone(n_photons, c, cone_orientation=observing_angle, aperture_angle=aperture_angle)
photons[:, 5:8] = speeds
photons[:,4] = np.sum(photons[:,4:8]**2, axis=1)**0.5

#integrate 

dt = 0.001  # Gyr
t0 = 0.0  # Gyr
t1 = 1.0  # Gyr

results = [] 
for photon in photons:
    y0 = photon

    f = f_curved_spacetime
    integrator = "rk4"

    result = integrate_system(y0, f, integrator, dt, t0, t1, grid)
    results.append(result)
    # Save the results for each photon
    
#plot the results
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')
ax.set_title("Photon Trajectories")
for i in range(n_photons):
    ax.plot(results[0][:,1]-results[i][:, 1], results[0][:,2]-results[i][:, 2],results[0][:,3]- results[i][:, 3], label=f"Photon {i+1}")
ax.set_xlabel("X (Mpc)")
ax.set_ylabel("Y (Mpc)")
ax.set_zlabel("Z (Mpc)")
plt.show()

