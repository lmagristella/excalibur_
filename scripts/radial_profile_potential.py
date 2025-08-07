from EXCALIBUR.Objects import *
from EXCALIBUR.Grid3D import *
from EXCALIBUR.Integrator import *
from EXCALIBUR.Constants import *
import numpy as np
import matplotlib.pyplot as plt

def radial_profile_potential(grid, num_bins=100):
    """
    Compute the radial profile of the potential in the grid.

    Parameters:
    - grid: Grid3D object containing the potential data.
    - num_bins: Number of bins for the radial profile.

    Returns:
    - radii: Array of radial distances.
    - potentials: Array of average potentials in each bin.
    """
    # Get a slice of the grid
    slice_phi = grid.get_slice(value=0.5, axis='z')
    
    # Compute the radial profile by averaging the potential in circular bins
    center = np.array([0.5, 0.5]) * grid.physical_size
    x, y = np.indices(slice_phi.shape)
    x = (x + 0.5) * grid.dx
    y = (y + 0.5) * grid.dx
    phi = slice_phi.flatten()
    radii = np.sqrt((x - center[0])**2 + (y - center[1])**2).flatten()
    max_radius = np.max(radii)
    bins = np.linspace(0, max_radius, num_bins)
    bin_indices = np.digitize(radii, bins) - 1
    potentials = np.zeros(num_bins)
    counts = np.zeros(num_bins)
    for i in range(len(phi)):
        if 0 <= bin_indices[i] < num_bins:
            potentials[bin_indices[i]] += phi[i]
            counts[bin_indices[i]] += 1
    # Avoid division by zero
    potentials /= np.maximum(counts, 1)
    return bins[:-1], potentials[:-1]
    
def plot_radial_profile(radii, potentials):
    """
    Plot the radial profile of the potential.
    Parameters:
    - radii: Array of radial distances.
    - potentials: Array of average potentials in each bin.
    """
    plt.figure(figsize=(8, 6))
    plt.plot(radii, potentials, label='Radial Profile of Potential', color='blue')
    plt.xlabel('Radius (Mpc)')
    plt.ylabel('Potential (J/kg)')
    plt.title('Radial Profile of Potential')
    plt.grid()
    plt.legend()
    plt.show()
def main():
    #Create a grid
    grid_resolution = 200
    physical_size = 1000  # Mpc
    grid = Grid3D(grid_resolution, physical_size=physical_size)

    #Compare the radial profile for two masses of the same mass with different radii
    mass1 = 1e15  # Mass in solar masses
    radius1 = 10*grid.dx  # Radius in Mpc
    halo1 = spherical_mass(mass1, radius1, center=np.array([0.5, 0.5, 0.5]) * grid.physical_size)
    grid.set_density(halo1.uniform_density)
    grid.set_phi(halo1.potential)
    radii1, potentials1 = radial_profile_potential(grid)
    plot_radial_profile(radii1, potentials1)
    # Reset the grid for the second halo
    
    grid.set_density(np.zeros_like(grid.rho))
    grid.set_phi(np.zeros_like(grid.phi))
    mass2 = 1e15  # Mass in solar masses
    radius2 = 15*grid.dx  # Radius in Mpc
    halo2 = spherical_mass(mass2, radius2, center=np.array([0.5, 0.5, 0.5]) * grid.physical_size)
    grid.set_density(halo2.uniform_density)
    grid.set_phi(halo2.potential, add=False)
    radii2, potentials2 = radial_profile_potential(grid)
    plot_radial_profile(radii2, potentials2)
    
    grid.set_density(np.zeros_like(grid.rho))
    grid.set_phi(np.zeros_like(grid.phi))
    mass3 = 1e15  # Mass in solar masses
    radius3 = 20*grid.dx  # Radius in Mpc
    halo3 = spherical_mass(mass2, radius2, center=np.array([0.5, 0.5, 0.5]) * grid.physical_size)
    grid.set_density(halo3.uniform_density)
    grid.set_phi(halo3.potential, add=False)
    radii3, potentials3 = radial_profile_potential(grid)
    plot_radial_profile(radii3, potentials3)
    
    # Compare the two radial profiles
    plt.figure(figsize=(8, 6))
    plt.plot(radii1, potentials1, label=f'Radius {radius1} Mpc', color='blue')
    plt.plot(radii2, potentials2, label=f'Radius {radius2} Mpc', color='red')
    plt.plot(radii3, potentials3, label=f'Radius {radius3} Mpc', color='orange')
    plt.xlabel('Radius (Mpc)')
    plt.ylabel('Potential (J/kg)')
    plt.title('Comparison of Radial Profiles of Potential')
    plt.grid()
    plt.legend()
    plt.show()
    
    #plot the relative difference between the two radial profiles
    relative_difference = (potentials2 - potentials1) / np.abs(potentials1)
    plt.figure(figsize=(8, 6))
    plt.plot(radii1, relative_difference, label='Relative Difference', color='green')
    plt.xlabel('Radius (Mpc)')
    plt.ylabel('Relative Difference')
    plt.title('Relative Difference between Radial Profiles of Potential')
    plt.grid()
    plt.legend()
    plt.show()
if __name__ == "__main__":
    main()