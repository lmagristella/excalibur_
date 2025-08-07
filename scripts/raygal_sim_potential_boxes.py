import os
import numpy as np
from scipy.fft import fftn, ifftn, fftfreq
from density_units import get_redshift_from_folder, density_field_to_physical, density_to_potential_units

# === Configurations ===
input_dir = "raygal_sim/density/"
output_dir = "raygal_sim/potential/"
os.makedirs(output_dir, exist_ok=True)

box_size_mpc = 2625 / 0.7  # Mpc (convert from Mpc/h)
grid_size = 512

# === Loop over all snapshots ===
for filename in os.listdir(input_dir):
    if not filename.endswith(".dat"):
        continue

    snapshot_name = filename.replace(".dat", "")
    snapshot_path = os.path.join(input_dir, filename)
    output_path = os.path.join(output_dir, filename)

    print(f"Processing {snapshot_name}...")

    # Load density cube (unitless)
    rho = np.fromfile(snapshot_path, dtype=np.float32).reshape((grid_size, grid_size, grid_size))

    # Convert to physical units
    z = get_redshift_from_folder(snapshot_name)
    rho_physical = density_field_to_physical(rho, redshift=z)
    source_term = density_to_potential_units(rho_physical)  # Units: Mpc^2 / Gyr^2
    
    
    # === Poisson solver ===
    dx = box_size_mpc / grid_size
    kx = fftfreq(grid_size, d=dx) * 2 * np.pi
    ky = fftfreq(grid_size, d=dx) * 2 * np.pi
    kz = fftfreq(grid_size, d=dx) * 2 * np.pi
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
    k_squared = KX**2 + KY**2 + KZ**2
    k_squared[0, 0, 0] = 1  # avoid division by zero

    source_k = fftn(source_term)
    potential_k = -source_k / k_squared
    potential_k[0, 0, 0] = 0  # mean mode → 0

    potential = np.real(ifftn(potential_k)).astype(np.float32)

    # Save
    potential.tofile(output_path)
    print(f"Saved potential to {output_path}")
