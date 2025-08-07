import numpy as np
import matplotlib.pyplot as plt
import os

# === Config ===
filename = "raygal_sim/potential/density_rhogrid_00008.dat"
grid_size = 512

# === Load data ===
potential = np.fromfile(filename, dtype=np.float32).reshape((grid_size, grid_size, grid_size))

# === Stats ===
print("Stats for", os.path.basename(filename))
print(f"Min      : {np.min(potential):.4e} Mpc²/Gyr²")
print(f"Max      : {np.max(potential):.4e} Mpc²/Gyr²")
print(f"Mean     : {np.mean(potential):.4e} Mpc²/Gyr²")
print(f"Std dev  : {np.std(potential):.4e} Mpc²/Gyr²")

# === Histogram ===
plt.figure(figsize=(7, 5))
plt.hist(potential.flatten(), bins=200, color='steelblue', alpha=0.8)
plt.xlabel("Potential [Mpc² / Gyr²]")
plt.ylabel("Voxels")
plt.title("Histogram of Gravitational Potential Values")
plt.tight_layout()
plt.grid(True)
plt.show()

# === 2D Slice Visualization ===
mid_z = grid_size // 2
plt.figure(figsize=(6, 6))
plt.imshow(potential[:, :, mid_z], origin="lower", cmap="plasma")
plt.colorbar(label="Potential [Mpc² / Gyr²]")
plt.title("Central Z Slice of Gravitational Potential")
plt.tight_layout()
plt.show()

# === Animation of Mid Slices ===
from matplotlib.animation import FuncAnimation
import matplotlib.animation as animation
# === Config ===
input_dir = "raygal_sim/potential/"
grid_size = 512
snapshot_order = [
    "density_rhogrid_00008", "density_rhogrid_00010", "density_rhogrid_00013", "density_rhogrid_00019", "density_rhogrid_00027",
    "density_rhogrid_00032", "density_rhogrid_00035", "density_rhogrid_00041", "density_rhogrid_00047", "density_rhogrid_00052"
]
frame_delay = 500  # milliseconds

# === Load data ===
slices = []
for snap in snapshot_order:
    path = os.path.join(input_dir, f"{snap}.dat")
    if not os.path.exists(path):
        print(f"File missing: {path}")
        continue
    potential = np.fromfile(path, dtype=np.float32).reshape((grid_size, grid_size, grid_size))
    mid_z = grid_size // 2
    slices.append(potential[:, :, mid_z])

# === Plot setup ===
fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(slices[0], origin='lower', cmap='plasma')
cbar = plt.colorbar(im, ax=ax, label="Potential [Mpc² / Gyr²]")
title = ax.set_title("Snapshot: " + snapshot_order[0])

def update(frame):
    im.set_data(slices[frame])
    title.set_text(f"Snapshot: {snapshot_order[frame]}")
    return im, title

anim = FuncAnimation(fig, update, frames=len(slices), interval=frame_delay, blit=False)

plt.tight_layout()
plt.show()