import numpy as np
import matplotlib.pyplot as plt
import re
from matplotlib.colors import LogNorm
#from EXCALIBUR.Constants import *
import healpy as hp
import pickle

def extract_observer_position(fname):
    match = re.search(r'_x([-\d.]+)_y([-\d.]+)_z([-\d.]+)', fname)
    if match:
        x = float(match.group(1))
        y = float(match.group(2))
        z = float(match.group(3))
        return np.array([x, y, z])
    return None

################################################################
# Physical constants in SI units
c = 299792458  # Speed of light in m/s
G = 6.67430e-11  # Gravitational constant in m^3 kg^-1 s^-2
h = 6.62607015e-34  # Planck's constant in m^2 kg / s
k_B = 1.380649e-23  # Boltzmann constant in m^2 kg s^-2 K^-1
M_sun = 1.98847e30  # Solar mass in kg
pc = 3.085677581e16  # 1 Parsec in meters
Mpc = 1e6 * pc  # 1 Megaparsec in meters
yr = 365.25 * 24 * 3600  # Year in seconds
Gyr = 1e9 * yr  # Gigayear in seconds


G_cosmo = G * M_sun * Gyr**2 / Mpc**3 # Mpc^3 Msun^-1 Gyr^-2
c_cosmo = c * Gyr/Mpc  # Mpc/Gyr
################################################################

filename = "photon_trajectories/integrated_photons_0.0_0.0_0.0_5000_5e+16msunR5.0_dx:5.pkl"
filename = "photon_trajectories/integrated_photons_0.0_0.0_0.0_5000_1e+16msunR5.0_dx:2_grad4th.pkl"
filename = "photon_trajectories/integrated_photons_0.0_0.0_0.0_5000_1e+12msunR5.0_dx:1_grad4th.pkl"
filename = "photon_trajectories/integrated_photons_0.0_0.0_0.0_5000_1e+13msunR5.0_dx:1.pkl"
#filename = "photon_trajectories/integrated_photons_0.0_0.0_0.0_5000_1e+12msunR5.0_dx:2.pkl"
#filename = "photon_trajectories/integrated_photons_000_10000_16donut_cic_dx:10_interp_2ndordergrad.pkl"
#filename = "photon_trajectories/integrated_photons_testnomass_dx:10.pkl"
#filename = "photon_trajectories/integrated_photons_test_dx:100.pkl"
filename = "photon_trajectories/integrated_photons_0.0_0.0_0.0_10000_1e+15msunR10.0_dx:5.pkl"

filename = "photon_trajectories/integrated_photons_000_10000_5-12msunR2dx_cic_dx:5Mpc_interp_2ndordergrad.pkl"
filename = "photon_trajectories/integrated_photons_000_10000_15msunR5dx_cic_dx:10_interp_2ndordergrad.pkl"
filename = "photon_trajectories/integrated_photons_000_10000_nomass_cic_dx:10_interp_2ndordergrad.pkl"
filename = "photon_trajectories/integrated_photons_000_10000_15msun_cic_dx:10_interp_2ndordergrad.pkl"
filename = "integrated_photons_000_1000_raygal.pkl"
filename0 = "raygal_trajectories/raygal_obs0_x0.00_y0.00_z0.00_n15000.pkl"
filename1 = "raygal_trajectories/raygal_obs1_x0.00_y0.00_z1.00_n15000.pkl"
filename2 = "raygal_trajectories/raygal_obs2_x0.00_y1.00_z0.00_n15000.pkl"
filename3 = "raygal_trajectories/raygal_obs3_x1.00_y0.00_z0.00_n15000.pkl"
filename4 = "raygal_trajectories/raygal_obs4_x0.00_y1.00_z1.00_n15000.pkl"
filename5 = "raygal_trajectories/raygal_obs5_x1.00_y0.00_z1.00_n15000.pkl"
filename6 = "raygal_trajectories/raygal_obs6_x1.00_y1.00_z0.00_n15000.pkl"
filename7 = "raygal_trajectories/raygal_obs7_x1.00_y1.00_z1.00_n15000.pkl"
filename8 = "raygal_trajectories/raygal_obs8_x0.50_y0.00_z0.00_n15000.pkl"
filename9 = "raygal_trajectories/raygal_obs9_x0.00_y0.50_z0.00_n15000.pkl"
filename10 = "raygal_trajectories/raygal_obs10_x0.00_y0.00_z0.50_n15000.pkl"
filename11 = "raygal_trajectories/raygal_obs11_x0.50_y0.50_z0.00_n15000.pkl"
filename12 = "raygal_trajectories/raygal_obs12_x0.50_y0.00_z0.50_n15000.pkl"
filename13 = "raygal_trajectories/raygal_obs13_x0.00_y0.50_z0.50_n15000.pkl"
filename14 = "raygal_trajectories/raygal_obs14_x1.00_y0.50_z0.00_n15000.pkl"
filename15 = "raygal_trajectories/raygal_obs15_x0.50_y1.00_z0.00_n15000.pkl"

filenames = [filename0, filename1, filename2, filename3, filename4, filename5, filename6, filename7,
			filename8, filename9, filename10, filename11, filename12, filename13, filename14, filename15]

delay_means = []
delay_stds = []

for obs_id, filename in enumerate(filenames):

	with open(filename, "rb") as f:
		integrated_photons = pickle.load(f)
	integrated_photons = np.load(filename,allow_pickle=True)

	flat_value = 0.0014650697616326231 #Gyr

	#Rayon de la sphère d'arrêt de l'integration, en Mpc
	R = 1.0 * np.linalg.norm([1,1,1]) * 1000
	R = 1000 
	print("R: ", R, " Mpc")
	print("t:", R/c_cosmo, " Gyr")

	delays = []
	thetas = []
	phis = []
	print(len(integrated_photons[0]))
	print(integrated_photons[1][:,1])
	print(integrated_photons[1][0][1])
	print(integrated_photons[1][1][1])

	for photon_trajectory in integrated_photons:
		photon_trajectory = np.array(photon_trajectory)
		x,y,z = photon_trajectory[:,1],photon_trajectory[:,2],photon_trajectory[:,3]
		
		#le signe - c'est normal 
		initial_speed = - photon_trajectory[0,5:8]
		norm_speed = np.linalg.norm(initial_speed)
	
		second_position = photon_trajectory[1,1:4]
		norm_position = np.linalg.norm(second_position)
	
		segment_distances = np.sqrt(np.diff(x)**2 + np.diff(y)**2 + np.diff(z)**2)
		total_distance = np.sum(segment_distances)

		delay = (total_distance - R)/c_cosmo
		theta = np.arccos(initial_speed[2]/norm_speed)
		phi = np.arctan2(initial_speed[1],initial_speed[0])

		#time_travelled = photon_trajectory[0,0]-photon_trajectory[-1, 0]   # en Gyr
		#delay = time_travelled


		delays.append(delay)
		thetas.append(theta)
		phis.append(phi)




	thetas = np.array(thetas)
	phis = np.array(phis)
	delays = np.array(delays) * 1e9 * 365.25 #days

	delay_means.append(np.mean(delays))
	delay_stds.append(np.std(delays))
 
	n_bins = 49
	bins_theta = np.linspace(thetas.min(), thetas.max(), n_bins) 
	bins_phi = np.linspace(phis.min(), phis.max(), n_bins) 

	hist, theta_edges, phi_edges = np.histogram2d(thetas,phis, bins=[bins_theta,bins_phi], weights=delays)

	counts,_,_ = np.histogram2d(thetas, phis, bins = [bins_theta,bins_phi])
	hist /= np.maximum(counts, 1)

	#Cette portion pour récupérer la position angulaire de la lentille
	##################################################################
	observer_position = extract_observer_position(filename) * 1890
	grid_center = np.array([0.5, 0.5, 0.5]) * 1890

	direction_vector = grid_center - observer_position

	observing_angle = np.array([
		np.arctan2(direction_vector[1], direction_vector[0]),  
		np.arccos(direction_vector[2] / np.linalg.norm(direction_vector) )  
	])

	photon_throwing_offset = np.array([0,0]) * np.pi/180
	throwing_angle = observing_angle + photon_throwing_offset

	throwing_theta = throwing_angle[1]  # Polar angle
	throwing_phi = throwing_angle[0]  # Azimuthal angle
	###################################################################
	healpy_png_delay_map_title = f"raygal_plots/delay_maps_healpy/delay_map_hp_obs{obs_id}_x{observer_position[0]/1890:.2f}_y{observer_position[1]/1890:.2f}_z{observer_position[2]/1890:.2f}.pdf"
	# ========= 1. Vecteur centre du cône =========
	vx = np.sin(throwing_theta) * np.cos(throwing_phi)
	vy = np.sin(throwing_theta) * np.sin(throwing_phi)
	vz = np.cos(throwing_theta)
	v_center = np.array([vx, vy, vz])  # vecteur unitaire

	# ========= 2. Repère local orthonormal tangent à la sphère =========
	# Axe z = v_center
	z_axis = v_center / np.linalg.norm(v_center)

	# Axe x : choisi perpendiculaire à z
	if np.allclose(z_axis, [0, 0, 1]):
		x_temp = np.array([1, 0, 0])
	else:
		x_temp = np.array([0, 0, 1])

	x_axis = np.cross(x_temp, z_axis)
	x_axis /= np.linalg.norm(x_axis)

	# Axe y = z × x
	y_axis = np.cross(z_axis, x_axis)
	y_axis /= np.linalg.norm(y_axis)

	# ========= 3. Vecteurs de lancement des photons =========
	# photon_trajectory[0,5:8] = - initial speed
	initial_speeds = []
	for photon in integrated_photons:
		v = -np.array(photon[0,5:8])
		v /= np.linalg.norm(v)  # unit vector
		initial_speeds.append(v)

	initial_speeds = np.array(initial_speeds)  # shape: (N, 3)

	# ========= 4. Projeter les vecteurs dans le plan tangent =========
	x_coords = initial_speeds @ x_axis  # produit scalaire avec e1
	y_coords = initial_speeds @ y_axis  # produit scalaire avec e2
 
	x_coords = x_coords * 180/ np.pi  # Convertir en degrés
	y_coords = y_coords * 180/ np.pi  # Convertir en degrés

	# ========= 5. Plot cartésien 2D =========
	plt.figure(figsize=(6, 5))
	plt.scatter(x_coords, y_coords, c=delays, s=5, cmap='viridis')
	plt.colorbar(label="Delay (days)")
	plt.xlabel(f"X centered on: {throwing_theta*180/np.pi:.2f} (deg)")
	plt.ylabel(f"Y centered on: {throwing_phi*180/np.pi:.2f}(deg)")
	plt.title(f"Photon delay map \nobserver {obs_id} at {observer_position[0]/1890:.2f}, {observer_position[1]/1890:.2f}, {observer_position[2]/1890:.2f}")
	plt.axis('equal')
	plt.tight_layout()	
	plt.savefig(healpy_png_delay_map_title)
	plt.clf()	


	print("Throwing angle: ", throwing_angle )

	plt.figure(figsize=(10,6))
	plt.imshow(hist.T, extent = [thetas.min(),thetas.max(),phis.min(),phis.max()], origin = "lower", aspect = "auto", cmap="viridis")
	plt.colorbar(label="Delay (Days)")

	min_delay = delays[np.argmin(delays[delays > 0])]


	#plt.imshow(hist.T, extent=[thetas.min(), thetas.max(), phis.min(), phis.max()],
			#origin="lower", aspect="auto", cmap="viridis", norm=LogNorm(vmin=min_delay, vmax=hist.max()))
	#plt.colorbar(label="Delay (Days, log scale)")

	#plt.scatter(throwing_theta, throwing_phi, color="red", marker="x", label="Throwing Angle")

	theta = 0.0231 # 10 Mpc
	#theta = 0.0569 # 25 Mpc
	radius = theta/2

	angles = np.linspace(0, 2 * np.pi, 100)
	x = radius * np.cos(angles) + throwing_theta
	y = radius * np.sin(angles) + throwing_phi
	#plt.plot(x, y, color="red", linestyle="--", label="Lens Size")

	plot_png_delay_distribution_title = f"raygal_plots/delay_distributions/delay_distribution_obs{obs_id}_x{observer_position[0]/1890:.2f}_y{observer_position[1]/1890:.2f}_z{observer_position[2]/1890:.2f}.pdf"


	plt.xlabel("Polar Angle (theta, radians)")
	plt.ylabel("Azimuthal Angle (phi, radians)")
	plt.title("Delay distribution vs launching angle")
	plt.legend()
	plt.savefig(plot_png_delay_distribution_title)
	#plt.show()
	plt.clf()


	plt.hist(delays, bins=300)
	#plt.show()
	plt.clf()


	max_delay = np.max(hist) # in Gyr

	min_delay = delays[np.argmin(delays[delays > 0])] # in Gyr
	print("Minimum delay: ", min_delay)
	print("Maximum delay: ", max_delay)
	print("difference: ", max_delay - min_delay)

	plot_png_delay_angular_distance_title = f"raygal_plots/delay_with_angular_distances/delay_angular_distance_obs{obs_id}_x{observer_position[0]/1890:.2f}_y{observer_position[1]/1890:.2f}_z{observer_position[2]/1890:.2f}.png"
	angular_dist = np.sqrt((thetas - throwing_theta)**2 + (phis - throwing_phi)**2)
	plt.scatter(angular_dist, delays, s=1, alpha=0.5)
	plt.xlabel("Angular distance (radians)")
	plt.ylabel("Delay (Gyr)")
	plt.title("Delay vs Angular distance")
	plt.savefig(plot_png_delay_angular_distance_title)
	#plt.xscale("log")
	#plt.yscale("log")
	
	#plt.show()
	plt.clf()

	"""distances = np.array([np.sum(np.sqrt(np.diff(p[:,1])**2 + np.diff(p[:,2])**2 + np.diff(p[:,3])**2)) for p in integrated_photons])
	plt.scatter(angular_dist, distances)
	plt.xlabel("Angular distance (rad)")
	plt.ylabel("Total trajectory length (Mpc)")
	plt.title("Path length vs angular distance")
	#plt.show()
	plt.clf()
	"""
delay_means = np.array(delay_means)
delay_stds = np.array(delay_stds)

print("Delay means: ", delay_means)
print("Delay stds: ", delay_stds)
print("mean of delay means: ", np.mean(delay_means))
print("std of delay means: ", np.std(delay_means))

#Present the results in a table format, with an additional row for the mean and std of the delays
print("\nObserver Position (x, y, z) | Mean Delay (days) | Std Delay (days)")
print("-" * 60)
for obs_id, filename in enumerate(filenames):
	observer_position = extract_observer_position(filename)
	mean_delay = delay_means[obs_id]
	std_delay = delay_stds[obs_id]
	print(f"Obs {obs_id}: ({observer_position[0]:.1f}, {observer_position[1]:.1f}, {observer_position[2]:.1f}) | {mean_delay:.4f} | {std_delay:.4f}")
print("-" * 60)
print(f"Overall Mean Delay: {np.mean(delay_means):.4f} days")
print(f"Overall Std Delay: {np.std(delay_means):.4f} days")
print("-" * 60)