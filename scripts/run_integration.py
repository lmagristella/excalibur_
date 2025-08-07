import argparse
from run_photons import run_simulation  
from EXCALIBUR.Constants import c_cosmo



def main():
    parser = argparse.ArgumentParser(description="Run photon integration simulation")

    parser.add_argument('--mass', type=float, default=1e15, help="Mass of lens (Msun)")
    parser.add_argument('--cell_radius', type=float, default=2, help="Radius of lens (in cells of grid)")
    parser.add_argument('--n_photons', type=int, default=1000, help="Number of photons")
    parser.add_argument('--grid_resolution', type=int, default=200, help="Number of cells in grid")
    parser.add_argument('--obs_pos', nargs=3, type=float, default=[0, 0, 0], help="Observer position (x y z) in fraction of box size")
    parser.add_argument('--shape', type=str, choices=['single', 'donut', 'line'], default='single', help="Mass configuration shape")

    args = parser.parse_args()

    run_simulation(
        mass=args.mass,
        radius=args.radius,
        n_photons=args.n_photons,
        grid_resolution=args.grid_resolution,
        observer_position=args.obs_pos,
        shape=args.shape
    )

if __name__ == '__main__':
    main()
