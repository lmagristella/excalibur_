from EXCALIBUR.Objects import *
from EXCALIBUR.Grid3D import *
from EXCALIBUR.Integrator import *
from EXCALIBUR.Constants import *
from EXCALIBUR.Distributions import *
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# This test checks if the expansion happens correctly on the grid. 
# 1/ Create a grid with a halo in the center.
# 2/ Define time step
# 3/ Update the grid with the expansion 
# 4/ Create an animation to visualize the expansion.

N = 200
physical_size = 1000  # Mpc
grid = Grid3D(N, physical_size=physical_size)
k = 0  # grid curvature parameter, 0 for flat universe
center = np.array([0.5, 0.5, 0.5]) * grid.physical_size
M = 10**15  # Msun
concentration = 5
R = 25  # Mpc
R /= concentration  # Radius in Mpc, adjusted for concentration
halo1 = generate_halo(M, R, center=center, density_type='uniform', concentration=concentration)
halos = [halo1]

grid.apply_to_grid(halos)
grid.compute_gradients()

dlambda = -100*grid.dx / (c_cosmo)  # Gyr

t0 = 15  # Gyr
t1 = 0  # Gyr
t = t0

slice_index = N // 2  

fig, ax = plt.subplots()
im = ax.imshow(grid.phi[:, :, slice_index], origin='lower', extent=(0, grid.physical_size, 0, grid.physical_size))
plt.colorbar(im, ax=ax, label='Potential (Phi)')
ax.set_title(f'Grid Slice at t = {t:.2f} Gyr')
ax.set_xlabel('X (Mpc)')
ax.set_ylabel('Y (Mpc)')

def update(frame):
    global t, dlambda
    grid.update_grid_cosmology(dlambda)
    grid.scale_grid_to_cosmology()
    t += dlambda
    dlambda = -200*grid.dx / (c_cosmo)  # Gyr
    m = ax.imshow(grid.phi[:, :, slice_index], origin='lower', extent=(0, grid.physical_size, 0, grid.physical_size))
    ax.set_title(f'Grid Slice at t = {t:.2f} Gyr')
    return im, ax

ani = FuncAnimation(fig, update, frames=int((t0 - t1) / abs(dlambda)), interval=100, blit=False)

plt.show()

print(grid.a_values)
print(grid.physical_sizes)