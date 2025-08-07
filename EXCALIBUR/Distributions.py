import numpy as np
from .Objects import *

def generate_halo(M, R, center, density_type='uniform', concentration=None):
    """
    Crée un halo sphérique et retourne l'objet (sans l'appliquer à une grille).
    """
    return spherical_mass(mass=M, radius=R, center=center, density_type=density_type, concentration=concentration)

def donut_shape(center, normal=np.array([0, 0, 1]), radius=70, halo_radius=10,
                 total_mass=1e20, num_halos=20, density_type='uniform', concentration=None):
    halos = []
    mass_per_halo = total_mass / num_halos
    normal = normal / np.linalg.norm(normal)

    if np.allclose(normal, [0, 0, 1]):
        u = np.array([1, 0, 0])
    else:
        u = np.cross(normal, [0, 0, 1])
        u /= np.linalg.norm(u)
    v = np.cross(normal, u)

    for i in range(num_halos):
        angle = 2 * np.pi * i / num_halos
        offset = radius * (np.cos(angle) * u + np.sin(angle) * v)
        halo_center = center + offset
        halos.append(generate_halo(mass_per_halo, halo_radius, halo_center, density_type, concentration))
    return halos

def straight_line(start, end, halo_radius=10, total_mass=1e20, num_halos=20,
                  density_type='uniform', concentration=None):
    halos = []
    mass_per_halo = total_mass / num_halos
    direction = end - start
    length = np.linalg.norm(direction)
    direction /= length

    for i in range(num_halos):
        t = i / (num_halos - 1)
        halo_center = start + t * direction * length
        halos.append(generate_halo(mass_per_halo, halo_radius, halo_center, density_type, concentration))
    return halos

def random_in_sphere(center, radius, total_mass=1e20, num_halos=20,
                     halo_radius=5, density_type='uniform', concentration=None):
    halos = []
    mass_per_halo = total_mass / num_halos
    for _ in range(num_halos):
        while True:
            point = np.random.uniform(-1, 1, 3)
            if np.linalg.norm(point) <= 1:
                break
        halo_center = center + point * radius
        halos.append(generate_halo(mass_per_halo, halo_radius, halo_center, density_type, concentration))
    return halos

def cube_grid(center, size, spacing, total_mass=1e20, halo_radius=5,
              density_type='uniform', concentration=None):
    halos = []
    positions = np.arange(-size/2, size/2 + spacing, spacing)
    coords = np.array(np.meshgrid(positions, positions, positions)).reshape(3, -1).T
    mass_per_halo = total_mass / len(coords)
    for offset in coords:
        halo_center = center + offset
        halos.append(generate_halo(mass_per_halo, halo_radius, halo_center, density_type, concentration))
    return halos

def flat_disc(center, normal=np.array([0, 0, 1]), radius=100, num_halos=100,
              total_mass=1e20, halo_radius=5, density_type='uniform', concentration=None):
    halos = []
    normal = normal / np.linalg.norm(normal)
    if np.allclose(normal, [0, 0, 1]):
        u = np.array([1, 0, 0])
    else:
        u = np.cross(normal, [0, 0, 1])
        u /= np.linalg.norm(u)
    v = np.cross(normal, u)

    mass_per_halo = total_mass / num_halos
    for _ in range(num_halos):
        r = radius * np.sqrt(np.random.rand())
        theta = 2 * np.pi * np.random.rand()
        offset = r * (np.cos(theta) * u + np.sin(theta) * v)
        halo_center = center + offset
        halos.append(generate_halo(mass_per_halo, halo_radius, halo_center, density_type, concentration))
    return halos

def apply_to_grid(grid, halos, add=True):
    """
    Applique les halos à la grille en utilisant .set_density et .set_phi
    """
    for halo in halos:
        grid.set_density(halo.density, add=add)
        grid.set_phi(halo.potential, add=add)
