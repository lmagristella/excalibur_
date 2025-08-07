import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button
from EXCALIBUR.Objects import *
from EXCALIBUR.Integrator import *
from EXCALIBUR.Grid3D import *
    

filename = "spherical_mass_grid_N-2p9_R3dx_M10p13.npz"

grid = Grid3D.load_from_file(filename=filename)
physical_scale = 1e9 * 3.086e22  # Gpc to meters

    
observer_position = grid.observer_position  # Position de l'observateur
observing_angle = grid.observing_angle  # Orientation de l'observateur (theta, phi)
aperture_angle = grid.aperture_angle  # Angle d'ouverture de l'observateur

# Physical quantities
G = 6.67430e-11  # Gravitational constant in m^3 kg^-1 s^-2
M = 10**13       # Mass of the sphere in kg
R = 3 * grid.dx  # Radius of the sphere in meters
c = 3e8          # Speed of light in m/s

num_samples = 10
initial_conditions = np.zeros((num_samples, 8))  # Shape (num_samples, 8)
initial_conditions[:, 0:4] = (0.0, 0.0, 0.0, 0.0)  # Position initiale (x, y, z)
initial_conditions[:, 5:8] = generate_speed_in_cone(num_samples, c, observing_angle, aperture_angle)  # Vitesse initiale (vx, vy, vz)
initial_conditions[:, 4] = np.sqrt(initial_conditions[:, 5]**2 + initial_conditions[:, 6]**2 + initial_conditions[:, 7]**2) # speed time component in flat spacetime

# generated initial conditions for the photons, starting integration
dt = 0.001  # Time step
t = 0
t0 = 0.0  # Initial time
t1 = 0.1  # Final time
#quantities = (c, grid.a_p, grid.a, grid.phi, grid.dphidx, grid.dphidy, grid.dphidz)

results = []
for i in range(num_samples):
    y0 = initial_conditions[i]
    result = integrate_system(y0, f_ds2_0, "rk4", dt, t0, t1, grid)
    results.append(result)
    grid.a = 1.0
    grid.a_p = grid.friedmann(grid.a)

from mpl_toolkits.mplot3d import Axes3D

# Visualize the trajectories of photons in 3D
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot the trajectories for all photons
for i in range(num_samples):
    ax.plot(results[i, :, 1], results[i, :, 2], results[i, :, 3], alpha=0.6)

# Customize the plot
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
ax.set_title('3D Trajectories of Photons')
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_zlim(0, 1)
plt.show()

from mpl_toolkits.mplot3d import Axes3D

# Your result data (as a NumPy array)
result = np.array([
[ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00,  4.83526621e-01,  3.11144136e-01,  8.18163391e-01],
[ 1.10301549e-03, -1.24591078e-01, -1.24781218e-01, -1.24221968e-01,  1.22090558e+00, -2.76891205e+02, -2.77101667e+02, -2.76482645e+02],
[ 2.49954248e-03, -4.42703391e-01, -4.43133885e-01, -4.41867697e-01,  1.60848741e+00, -3.68010503e+02, -3.68286891e+02, -3.67473968e+02],
[ 4.48039808e-03, -9.03581152e-01, -9.04344795e-01, -9.02098728e-01,  2.48511124e+00, -5.88071883e+02, -5.88480546e+02, -5.87278549e+02],
[ 8.27379696e-03, -2.38003309e+00, -2.37748905e+00, -2.38512725e+00,  6.41195564e+00, -3.58850923e+03, -3.57549482e+03, -3.61433013e+03],
[ 6.71234757e-02, -3.57245061e+01, -3.56034569e+01, -3.59646998e+01,  3.51121409e+03, -2.00673990e+06, -1.99970921e+06, -2.02068713e+06],
[ 5.35138490e+19, -3.12043971e+22, -3.11592359e+22, -3.12939509e+22,  6.29304261e+45, -3.69384439e+48, -3.69096486e+48, -3.69955111e+48],
[            np.inf,             np.nan,             np.nan,             np.nan,             np.nan,             np.nan,             np.nan,             np.nan]
])

# Remove invalid rows (where x, y, z are nan or inf)
valid = np.isfinite(result[:, 1]) & np.isfinite(result[:, 2]) & np.isfinite(result[:, 3])
result_clean = result[valid]

# Extract coordinates
x = result_clean[:, 1]
y = result_clean[:, 2]
z = result_clean[:, 3]
t = result_clean[:, 0]

# Plot 3D trajectory
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot(x, y, z, label='3D Trajectory')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
ax.set_title('Time Evolution of 3D Trajectory')
plt.legend()
plt.show()


