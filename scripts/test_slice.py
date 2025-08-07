from EXCALIBUR.Grid3D import *
from EXCALIBUR.Objects import *
from EXCALIBUR.Integrator import *
from EXCALIBUR.Constants import *
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

N = 100
grid = Grid3D(N)

M = 10**13
R = grid.dx
center = np.array([0.5, 0.5, 0.5]) * grid.physical_size
halo = spherical_mass(M, R, center=center)

grid.set_phi(halo.potential)
grid.set_density(halo.uniform_density)

slice_test = grid.get_slice(quantity="phi",value=0.5*grid.physical_size)
plt.imshow(slice_test)
plt.show()
normal_vector = np.array([0,0,1]) * grid.physical_size
point_on_plane = np.array([0.5,0.5,0.5]) * grid.physical_size
slice_test_normal = grid.get_slice_normal(normal_vector=normal_vector, point_on_plane=point_on_plane,quantity="phi")
plt.imshow(slice_test_normal)
plt.show()
print(slice_test==slice_test_normal)
# Animation parameters
normal_vector = np.array([1, 1, 1]) * grid.physical_size
num_frames = 50  # Number of slices for the animation
resolution = 200  # Resolution of each slice

# Generate slices along the [1, 1, 1] axis
points_on_plane = np.linspace(0.1, 0.9, num_frames)  # Positions along the diagonal
slices = []

for t in points_on_plane:
    point_on_plane = np.array([t, t, t])* grid.physical_size  # Move along the diagonal
    slice_diagonal = grid.get_slice_normal(
        normal_vector=normal_vector,
        point_on_plane=point_on_plane,
        quantity="phi",
        resolution=resolution,
    )
    slices.append(slice_diagonal)

# Create the animation
fig, ax = plt.subplots()
im = ax.imshow(slices[0], origin="lower", extent=[-0.5, 0.5, -0.5, 0.5], cmap="viridis")
plt.colorbar(im, ax=ax, label="Phi")
ax.set_title("Slice Animation Along [1, 1, 1] Axis")

def update(frame):
    im.set_array(slices[frame])
    ax.set_title(f"Slice at t = {points_on_plane[frame]:.2f}")
    return [im]

ani = FuncAnimation(fig, update, frames=num_frames, interval=100, blit=True)

# Save or display the animation
plt.show()  # Display the animation