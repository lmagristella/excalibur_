from EXCALIBUR.Objects import *
from EXCALIBUR.Grid3D import *
from EXCALIBUR.Integrator import *
from EXCALIBUR.Constants import *
from EXCALIBUR.Distributions import *
import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor


N = 200
physical_size = 1000 #Mpc
grid = Grid3D(N, physical_size=physical_size)
k = 0 # grid curvature parameter, 0 for flat universe

center = np.array([0.5, 0.5, 0.5]) * grid.physical_size
M = 10**15  # Msun
concentration = 5
R = 25 # Mpc
R /= concentration  # Radius in Mpc, adjusted for concentration

halo1 = generate_halo(M, R, center=center, density_type='nfw', concentration=concentration)

halos = [halo1]

# halos = donut_shape(center=center, normal=np.array([1, 1, 1]), radius=70)
# halos = straight_line(start=center - [0, 0, 100], end=center + [0, 0, 100])
# halos = random_in_sphere(center=center, radius=400, num_halos=50)
# halos = cube_grid(center=center, size=200, spacing=40)
# halos = flat_disc(center=center, radius=100, num_halos=60)


grid.compute_gradients()


observer_position = np.array([0.5, 0.5, 0]) * grid.physical_size  
grid_center = np.array([0.5, 0.5, 0.5]) * grid.physical_size

direction_vector = grid_center - observer_position

observing_angle = np.array([
    np.arctan2(direction_vector[1], direction_vector[0]),  
    np.arccos(direction_vector[2] / np.linalg.norm(direction_vector) )  
])

photon_throwing_offset = np.array([0,0]) * np.pi/180
throwing_angle = observing_angle + photon_throwing_offset
aperture_angle = 15 * np.pi/180 # 7 deg to rad

print("observing angle: ", observing_angle* 180/np.pi)

distance_estimate = np.sqrt(grid.physical_size**2 + grid.physical_size**2 + grid.physical_size**2)
time_estimate = distance_estimate/c_cosmo
t0 = time_estimate
t1 = 0

dlambda = -grid.dx / (10 * c_cosmo)  # Gyr

print("time estimate: ", time_estimate)
print("dlambda: ", dlambda, "Gyrs")
print("t0: ", t0)
print("t1: ", t1)

n_photons = 10
photons = np.zeros((n_photons,8))

initial_speeds = generate_speed_in_cone(n_photons, c=c_cosmo, cone_orientation=throwing_angle, aperture_angle=aperture_angle)

norm_speed = np.sqrt(np.sum(initial_speeds**2,axis=1))
photons[:,0] = time_estimate
photons[:,1:4] = observer_position #Mpc, Mpc, Mpc
photons[:,4] = - grid.a/(c_cosmo*(1+k*np.sum(observer_position**2))) * np.sqrt(np.sum(initial_speeds**2))                    #initial time speed component for photons
photons[:,5:8] = -initial_speeds       #initial spatial speed components

"""integrated_photons = []
for photon in photons:
    integrated_photon = integrate_system(photon, f_curved_spacetime, integrator="rk4", dlambda=dlambda, t0=t0, t1=t1, grid=grid)
    integrated_photons.append(integrated_photon)"""



def integrate_photon(photon):
    return integrate_system(photon, f_curved_spacetime, integrator="rk4", dlambda=dlambda, t0=t0, t1=t1, grid=grid)

with ProcessPoolExecutor() as executor:
    integrated_photons = list(executor.map(integrate_photon, photons))

tolerance_distance = 1.01 * np.linalg.norm([1,1,1])* grid.physical_size

x_min, x_max = 0, tolerance_distance
y_min, y_max = 0, tolerance_distance
z_min, z_max = 0, tolerance_distance

filtered_photons = []
outside_count = 0
inside_count = 0
for photon_trajectory in integrated_photons:
    photon_trajectory = np.array(photon_trajectory)  # Convert to NumPy array
    x, y, z = photon_trajectory[:, 1], photon_trajectory[:, 2], photon_trajectory[:, 3]
    x0, y0, z0 = 0.5 * grid.physical_size, 0.5 * grid.physical_size, 0.5 * grid.physical_size
    x = x - x0
    y = y - y0
    z = z - z0
    distances = np.sqrt(x**2 + y**2 + z**2)
    if np.all(distances <= tolerance_distance):
        filtered_photons.append(photon_trajectory)
        inside_count += 1
    else:
        outside_count += 1
    
print("Number of photons outside the tolerance distance: ", outside_count)
print("Number of photons inside the tolerance distance: ", inside_count)
integrated_photons = filtered_photons



def plot_photon_results(trajectories, halos):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Plot all halos dynamically
    for halo in halos:
        center = halo.center
        R = halo.radius
        u = np.linspace(0, 2 * np.pi, 5)
        v = np.linspace(0, np.pi, 5)
        x = center[0] + R * np.outer(np.cos(u), np.sin(v))
        y = center[1] + R * np.outer(np.sin(u), np.sin(v))
        z = center[2] + R * np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(x, y, z, color='purple', alpha=0.5, label='Spherical Mass')

    # Plot photon trajectories
    for photon_trajectory in trajectories:
        photon_trajectory = np.array(photon_trajectory)  # Convert to NumPy array
        ax.plot(photon_trajectory[:, 1], photon_trajectory[:, 2], photon_trajectory[:, 3])

    # Set labels and title
    ax.set_xlabel("X (Mpc)")
    ax.set_ylabel("Y (Mpc)")
    ax.set_zlabel("Z (Mpc)")
    ax.set_title("3D Photon Trajectories and Spherical Masses")
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim([0, grid.physical_size])
    ax.set_ylim([0, grid.physical_size])
    ax.set_zlim([0, grid.physical_size])

    plt.show()

#plot_photon_results(integrated_photons, halos)
#Save the trajectories to a file, to make statistics in the future
#np.save("integrated_photons_test.npy", integrated_photons)

import pickle 
with open("integrated_photons_testnomass_dx:10.pkl", "wb") as f:
    pickle.dump(integrated_photons, f)
