import numpy as np

# Constants.py

# Physical constants in SI units
c = 299792458  # Speed of light in m/s
G = 6.67430e-11  # Gravitational constant in m^3 kg^-1 s^-2
h = 6.62607015e-34  # Planck's constant in m^2 kg / s
k_B = 1.380649e-23  # Boltzmann constant in m^2 kg s^-2 K^-1
M_sun = 1.98847e30  # Solar mass in kg
pc = 3.085677581e16  # Parsec in meters
Mpc = 1e6 * pc  # Megaparsec in meters
yr = 365.25 * 24 * 3600  # Year in seconds
Gyr = 1e9 * yr  # Gigayear in seconds


G_cosmo = G * M_sun * Gyr**2 / Mpc**3 # Mpc^3 Msun^-1 Gyr^-2
c_cosmo = c * Gyr/Mpc  # Mpc/Gyr

# Conversion factors
def meters_to_Mpc(m):
    """Convert meters to megaparsecs."""
    return m / Mpc

def Mpc_to_meters(Mpc_val):
    """Convert megaparsecs to meters."""
    return Mpc_val * Mpc

def kg_to_Msun(kg):
    """Convert kilograms to solar masses."""
    return kg / M_sun

def Msun_to_kg(Msun_val):
    """Convert solar masses to kilograms."""
    return Msun_val * M_sun

def seconds_to_Gyr(seconds):
    """Convert seconds to gigayears."""
    return seconds / Gyr

def Gyr_to_seconds(Gyr_val):
    """Convert gigayears to seconds."""
    return Gyr_val * Gyr

# General conversion function
def convert_units(value, from_unit, to_unit):
    """
    Convert between different units.
    Supported units: meters, Mpc, kg, Msun, seconds, Gyr
    """
    conversions = {
        ('meters', 'Mpc'): meters_to_Mpc,
        ('Mpc', 'meters'): Mpc_to_meters,
        ('kg', 'Msun'): kg_to_Msun,
        ('Msun', 'kg'): Msun_to_kg,
        ('seconds', 'Gyr'): seconds_to_Gyr,
        ('Gyr', 'seconds'): Gyr_to_seconds,
    }
    try:
        return conversions[(from_unit, to_unit)](value)
    except KeyError:
        raise ValueError(f"Conversion from {from_unit} to {to_unit} is not supported.")

# Example: Combined conversions for speeds
def speed_conversion(speed, from_unit, to_unit):
    """
    Convert speeds between different units.
    Supported units: m/s, Mpc/Gyr
    """
    if from_unit == 'm/s' and to_unit == 'Mpc/Gyr':
        return speed * meters_to_Mpc(1) * seconds_to_Gyr(1)
    elif from_unit == 'Mpc/Gyr' and to_unit == 'm/s':
        return speed * Mpc_to_meters(1) / Gyr_to_seconds(1)
    else:
        raise ValueError(f"Conversion from {from_unit} to {to_unit} is not supported.")