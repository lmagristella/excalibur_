# test_integrator.py

from EXCALIBUR.Objects import *
from EXCALIBUR.Grid3D import *
from EXCALIBUR.Integrator import *
from EXCALIBUR.Constants import *
import numpy as np
import matplotlib.pyplot as plt
import pickle
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import os

# Shared global grid object
GRID = None

def init_worker(grid):
    global GRID
    GRID = grid

def integrate_photon_worker(args):
    photon, t0, t1, dlambda = args
    return integrate_system(photon, f_curved_spacetime, integrator="rk4", dlambda=dlambda, t0=t0, t1=t1, grid=GRID)

def run_simulation(
    mass=1e15,
    radius=20,
    observer_position=[0, 0, 0],
    n_photons=1000,
    grid_resolution=200,
    shape='single',
    aperture_angle_deg=10
):
    # Crée la grille
    physical_size = 1000  # Mpc
    grid = Grid3D(grid_resolution, physical_size=physical_size)

    def add_halo(M, R, center):
        halo = spherical_mass(M, R, center=center)
        grid.set_density(halo.uniform_density)
        grid.set_phi(halo.potential)
        return halo

    def make_halos():
        if shape == "single":
            return [add_halo(mass, radius, center=np.array([0.5, 0.5, 0.5]) * grid.physical_size)]
        elif shape == "donut":
            halos = []
            num_halos = 20
            radius_donut = 70
            mass_per_halo = mass / num_halos
            center_donut = np.array([0.5, 0.5, 0.5]) * grid.physical_size
            for i in range(num_halos):
                angle = 2 * np.pi * i / num_halos
                offset = np.array([np.cos(angle), np.sin(angle), 0]) * radius_donut
                halo_center = center_donut + offset
                halos.append(add_halo(mass_per_halo, radius, halo_center))
            return halos
        elif shape == "line":
            halos = []
            num_halos = 20
            mass_per_halo = mass / num_halos
            start = np.array([0.5, 0.5, 0.5]) * grid.physical_size
            end = np.array([0.5, 0.5, 0.8]) * grid.physical_size
            for i in range(num_halos):
                t = i / (num_halos - 1)
                center = start + t * (end - start)
                halos.append(add_halo(mass_per_halo, radius, center))
            return halos
        else:
            raise ValueError(f"Unknown halo shape: {shape}")

    halos = make_halos()
    grid.compute_gradients()
    
    observer_position = np.array(observer_position) * grid.physical_size
    grid_center = np.array([0.5, 0.5, 0.5]) * grid.physical_size
    direction_vector = grid_center - observer_position

    observing_angle = np.array([
        np.arctan2(direction_vector[1], direction_vector[0]),
        np.arccos(direction_vector[2] / np.linalg.norm(direction_vector))
    ])

    throwing_angle = observing_angle
    aperture_angle = np.deg2rad(aperture_angle_deg)

    distance_estimate = np.linalg.norm([grid.physical_size]*3)
    time_estimate = distance_estimate / c_cosmo
    t0 = time_estimate
    t1 = 0
    dlambda = -grid.dx / (10 * c_cosmo)

    photons = np.zeros((n_photons, 8))
    speeds = generate_speed_in_cone(n_photons, c=c_cosmo, cone_orientation=throwing_angle, aperture_angle=aperture_angle)
    photons[:, 0] = t0
    photons[:, 1:4] = observer_position
    photons[:, 4] = -1
    photons[:, 5:8] = -speeds

    args_list = [(photon, t0, t1, dlambda) for photon in photons]

    print(f"Launching integration with {n_photons} photons...")

    with Pool(processes=cpu_count(), initializer=init_worker, initargs=(grid,)) as pool:
        integrated_photons = list(tqdm(pool.imap(integrate_photon_worker, args_list), total=n_photons))

    # Filtrage
    tolerance = 1.01 * np.linalg.norm([1, 1, 1]) * grid.physical_size
    grid_center = np.array([0.5, 0.5, 0.5]) * grid.physical_size
    filtered = []
    for traj in integrated_photons:
        traj = np.array(traj)
        x, y, z = traj[:,1] - grid_center[0], traj[:,2] - grid_center[1], traj[:,3] - grid_center[2]
        d = np.sqrt(x**2 + y**2 + z**2)
        if np.all(d <= tolerance):
            filtered.append(traj)

    print(f"{len(filtered)} photons kept / {n_photons}")

    # Nom de fichier
    obs_str = "_".join(map(str, np.round(observer_position, 1)))
    fname = f"integrated_photons_{obs_str}_{n_photons}_{int(mass):.0e}msunR{radius}_dx:{int(grid.dx)}.pkl"

    # Sauvegarde
    with open(fname, "wb") as f:
        pickle.dump(filtered, f)
    print("Saved to:", fname)

    return fname

if __name__ == "__main__":
    run_simulation()
