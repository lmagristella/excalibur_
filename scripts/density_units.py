from typing import Optional
import numpy as np
from EXCALIBUR.Constants import G_cosmo

# Constants
#G_NEWTON = 4.49975e-06  # Mpc^3 / (Msun * Gyr^2)
G_NEWTON = G_cosmo  # Use cosmological G if available
HUBBLE_PARAM = 0.7
MASS_PARTICLE_MSUNH = 1.88e10  # Msun/h
VOLUME_MPC_H = 2625
N_PARTICLES = 4096**3

def mean_density_z0() -> float:
    volume_mpc3 = (VOLUME_MPC_H / HUBBLE_PARAM)**3
    mass_total = MASS_PARTICLE_MSUNH * N_PARTICLES / HUBBLE_PARAM
    return mass_total / volume_mpc3

def density_field_to_physical(density_field: np.ndarray, redshift: float, mean_rho_z0: Optional[float] = None) -> np.ndarray:
    if mean_rho_z0 is None:
        mean_rho_z0 = mean_density_z0()
    mean_rho_z = mean_rho_z0 * (1 + redshift)**3
    return density_field * mean_rho_z

def density_to_potential_units(physical_density: np.ndarray) -> np.ndarray:
    return 4 * np.pi * G_NEWTON * physical_density

SNAPSHOT_REDSHIFTS = {
    "raygal_sim/rhogrid_00008": 2.3,
    "raygal_sim/rhogrid_00010": 2,
    "raygal_sim/rhogrid_00013": 1.5,
    "raygal_sim/rhogrid_00019": 1.0,
    "raygal_sim/rhogrid_00027": 0.67,
    "raygal_sim/rhogrid_00032": 0.50,
    "raygal_sim/rhogrid_00035": 0.43,
    "raygal_sim/rhogrid_00041": 0.25,
    "raygal_sim/rhogrid_00047": 0.11,
    "raygal_sim/rhogrid_00052": 0.0,
}

SNAPSHOT_REDSHIFTS = {
    "raygal_sim/density/density_rhogrid_00008.dat": 2.3,
    "raygal_sim/density/density_rhogrid_00010.dat": 2,
    "raygal_sim/density/density_rhogrid_00013.dat": 1.5,
    "raygal_sim/density/density_rhogrid_00019.dat": 1.0,
    "raygal_sim/density/density_rhogrid_00027.dat": 0.67,
    "raygal_sim/density/density_rhogrid_00032.dat": 0.50,
    "raygal_sim/density/density_rhogrid_00035.dat": 0.43,
    "raygal_sim/density/density_rhogrid_00041.dat": 0.25,
    "raygal_sim/density/density_rhogrid_00047.dat": 0.11,
    "raygal_sim/density/density_rhogrid_00052.dat": 0.0,
}

def get_redshift_from_folder(folder: str) -> float:
    return SNAPSHOT_REDSHIFTS.get(folder, 0.0)

__all__ = [
    "mean_density_z0",
    "density_field_to_physical",
    "density_to_potential_units",
    "get_redshift_from_folder",
    "SNAPSHOT_REDSHIFTS",
]
