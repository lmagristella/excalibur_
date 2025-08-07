import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button
from EXCALIBUR.Grid3D import *
from EXCALIBUR.Objects import *
from EXCALIBUR.Integrator import *


#Initiating and calculating all quantities for a new grid, some visualization options (cone slices, mass/radius slider)
if __name__ == "__mains__":
    
    # Paramètres de la grille
    N = 2**9
    
    # x-axis oriented cone
    obs_position = (0.0, 0.5, 0.5)  # Position de l'observateur
    cone_orientation = (np.pi/2, 0)  # Theta, Phi en radians
    cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians
    
    # z-axis oriented cone
    obs_position = (0.5, 0.5, 0.0)  # Position de l'observateur
    cone_orientation = (0, 0)  # Theta, Phi en radians
    cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians
    
    # y-axis oriented cone
    obs_position = (0.5, 0.0, 0.5)  # Position de l'observateur
    cone_orientation = (np.pi/2, np.pi/2)  # Theta, Phi en radians
    cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians
    
    # cone oriented towards the center of the grid, observer in a corner (0,0,0)
    obs_position = (0.0, 0.0, 0.0)  # Position de l'observateur
    cone_orientation = (np.pi/4, np.pi/4)  # Theta, Phi en radians
    cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians

    cone = (obs_position, cone_orientation, cone_opening_angle)
    #grid = Grid3D_sparse_support(N, obs_position=obs_position, cone_orientation=cone_orientation, cone_opening_angle=cone_opening_angle)
    grid = Grid3D(N,cone=cone)

    G = 6.67430e-11  # Constante gravitationnelle en m^3 kg^-1 s^-2
    M = 10**13  # Masse de la sphère 
    R = 3*grid.dx  # Rayon de la sphère
    center = (0.5, 0.5, 0.5)  # Centre de la sphère
    density_type = 'uniform'  # Type de densité ('uniform' ou 'test')

    sphere = spherical_mass(G*M, R, center, density_type)


    # Remplir la grille avec phi_example dans le cône
    grid.set_phi(sphere.potential)
    grid.set_density(sphere.uniform_density)
    grid.compute_gradients()
    #grid.save(filename="spherical_mass_grid.npz")
    # Exemple d'évaluation de phi en un point en utilisant NGP et CIC
    x_pt, y_pt, z_pt = 0.3, 0.45, 0.6
    phi_ngp = grid.get_phi(x_pt, y_pt, z_pt, method='NGP')
    phi_cic = grid.get_phi(x_pt, y_pt, z_pt, method='CIC')
    
    print("Phi (NGP) en ({:.2f}, {:.2f}, {:.2f}) = {:.4f}".format(x_pt, y_pt, z_pt, phi_ngp))
    print("Phi (CIC) en ({:.2f}, {:.2f}, {:.2f}) = {:.4f}".format(x_pt, y_pt, z_pt, phi_cic))
    

    
    fig, ax = plt.subplots(figsize=(6, 5))
    # Initialisation de l'image avec une slice à z=0
    if grid.is_sparse:
        slice_img = grid.get_slice(axis='z', value=0.0).todense()
    else:
        slice_img = grid.get_slice(axis='z', value=0.0)
    im = ax.imshow(slice_img, origin='lower', extent=[0, 1, 0, 1], cmap='viridis')
    fig.colorbar(im, ax=ax, label=r'$\phi$')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'Slice de $\phi$ pour z=0.0')

    n_frames = 101
    vmin = np.min(grid.phi)
    vmax = 0.0

    def update(frame):
        z_val = frame / (n_frames-1)
        if grid.is_sparse:
            slice_img = grid.get_slice(axis='z', value=z_val).todense()
        else:
            slice_img = grid.get_slice(axis='z', value=z_val)
        im.set_data(slice_img)
        im.set_clim(vmin, vmax)
        ax.set_title(f'Slice de $\phi$ pour z={z_val:.2f}')
        return im, ax

    anim = FuncAnimation(fig, update, frames=n_frames, interval=100, blit=False)
    plt.show()

    fig, ax = plt.subplots(figsize=(6, 5))
    # Initialisation de l'image avec une slice à z=0
    if grid.is_sparse:
        slice_img = grid.get_slice(axis='z', value=0.0).todense()
    else:
        slice_img = grid.get_slice(axis='z', value=0.0)
    im = ax.imshow(slice_img, origin='lower', extent=[0, 1, 0, 1], cmap='viridis', vmin=0, vmax=np.max(grid.rho))    
    fig.colorbar(im, ax=ax, label=r'$\rho$')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'Slice de $\\rho$ pour z=0.0')

    def update_density(frame):
        z_val = frame / (n_frames-1)
        if grid.is_sparse:
            slice_img = grid.get_slice(axis='z', quantity="density", value=z_val).todense()
        else:
            slice_img = grid.get_slice(axis='z', quantity="density", value=z_val)
        im.set_data(slice_img)
        ax.set_title(f'Slice de $\\rho$ pour z={z_val:.2f}')
        return im, ax

    anim_density = FuncAnimation(fig, update_density, frames=n_frames, interval=100, blit=False)
    plt.show()

    # AJout d'un slider pour voir l'effet de la masse et du rayon sur le potentiel
    fig, ax = plt.subplots(figsize=(6, 5))
    plt.subplots_adjust(left=0.25, bottom=0.25)

    z_val = 0.5
    if grid.is_sparse:
        slice_img = grid.get_slice(axis='z', value=z_val).todense()
    else:
        slice_img = grid.get_slice(axis='z', value=z_val, quantity='phi')
    vmin = -1e8
    vmax = 0.0
    im = ax.imshow(slice_img, origin='lower', extent=[0, 1, 0, 1], cmap='viridis', vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, label=r"$\phi$")
    ax.set_title(f"Potentiel $\phi$ pour z={z_val:.2f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    axcolor = 'lightgoldenrodyellow'
    ax_gm = plt.axes([0.25, 0.1, 0.65, 0.03], facecolor=axcolor)
    ax_r = plt.axes([0.25, 0.15, 0.65, 0.03], facecolor=axcolor)
    ax_z = plt.axes([0.25, 0.2, 0.65, 0.03], facecolor=axcolor)

    slider_gm = Slider(ax_gm, 'GM', 1e6, 1e7, valinit=G*M, valstep=0.01)
    slider_r = Slider(ax_r, 'Rayon R', grid.dx, 10*grid.dx, valinit=R, valstep=0.01)
    slider_z = Slider(ax_z, 'z', 0.0, 1.0, valinit=z_val, valstep=0.01)

    reset_ax = plt.axes([0.8, 0.025, 0.1, 0.04])
    button_reset = Button(reset_ax, 'Reset', color=axcolor, hovercolor='0.975')


    def update(val):
        gm = slider_gm.val
        r = slider_r.val
        z_val = slider_z.val

        new_sphere = spherical_mass(gm, r, center)
        grid.set_phi(new_sphere.potential)
        if grid.is_sparse:
            new_slice = grid.get_slice(axis='z', value=z_val, quantity='phi').todense()
        else:
            new_slice = grid.get_slice(axis='z', value=z_val, quantity='phi')
        im.set_data(new_slice)
        im.set_clim(vmin, vmax)
        ax.set_title(f"Potentiel $\phi$ (GM={gm:.2f}, R={r:.2f}) pour z={z_val:.2f}")
        fig.canvas.draw_idle()

    def reset(event):
        slider_gm.reset()
        slider_r.reset()
        slider_z.reset()

    slider_gm.on_changed(update)
    slider_r.on_changed(update)
    slider_z.on_changed(update)
    button_reset.on_clicked(reset)

    plt.show()
    
#Visualizing the cone 
if __name__ == "__mains__":
    N = 2**5
    grid = Grid3D(N)    
    # x-axis oriented cone
    obs_position = (0.0, 0.5, 0.5)  # Position de l'observateur
    cone_orientation = (np.pi/2, 0)  # Theta, Phi en radians
    cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians
    
    # z-axis oriented cone
    obs_position = (0.5, 0.5, 0.0)  # Position de l'observateur
    cone_orientation = (0, 0)  # Theta, Phi en radians
    cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians
    
    # y-axis oriented cone
    obs_position = (0.5, 0.0, 0.5)  # Position de l'observateur
    cone_orientation = (np.pi/2, np.pi/2)  # Theta, Phi en radians
    cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians
    
    # cone oriented towards the center of the grid, observer in a corner (0,0,0)
    obs_position = (0.0, 0.0, 0.0)  # Position de l'observateur
    cone_orientation = (np.pi/4, np.pi/4)  # Theta, Phi en radians
    cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians
    
    # Création d'indices pour chaque direction (shape: (grid_size, grid_size, grid_size))
    indices = np.indices((grid.grid_size, grid.grid_size, grid.grid_size), dtype=float)
    x = (indices[0] + 0.5) * grid.dx
    y = (indices[1] + 0.5) * grid.dx
    z = (indices[2] + 0.5) * grid.dx

    # Calcul des vecteurs directionnels
    cx, cy, cz = obs_position
    vx, vy, vz = x - cx, y - cy, z - cz
    norm = np.sqrt(vx**2 + vy**2 + vz**2)
    vx, vy, vz = vx / norm, vy / norm, vz / norm  # Normalisation

    # Orientation du cône
    theta, phi = cone_orientation
    cone_dir = np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta)
    ])

    # Produit scalaire pour vérifier si les points sont dans le cône
    dot_product = vx * cone_dir[0] + vy * cone_dir[1] + vz * cone_dir[2]
    cone_mask = dot_product >= np.cos(cone_opening_angle) 

    # Récupérer les coordonnées des points dans le cône
    x_cone = x[cone_mask]
    y_cone = y[cone_mask]
    z_cone = z[cone_mask]

    # Affichage 3D des pixels dans le cône
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(x_cone, y_cone, z_cone, c='blue', s=1)  # Couleur uniforme (bleu)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_title('Pixels dans le cône')
    plt.show()
    
#Load a precalculated grid, generate initial conditions for photons and integrate
if __name__ == "__mains__":
    grid = Grid3D.load_from_file(filename="spherical_mass_grid_N-2p9_R10dx.npz")
    
    r0 = (0.0, 0.0, 0.0)  # Position initiale du photon
    

    # Example usage
    num_samples = 1000
    c = 3e8  # Speed of light in m/s
    cone_orientation = (np.pi / 4, np.pi / 4)  # Orientation of the cone
    cone_opening_angle = np.pi / 10  # Opening angle of the cone

    starting_speeds = generate_speed_in_cone(num_samples, c, cone_orientation, cone_opening_angle)

    #Using the generated speeds to integrate the system
    # Paramètres de l'intégration
    dt = 0.01  # Pas de temps
    t0 = 0.0  # Temps initial
    t1 = 1.0  # Temps final

    # Initialiser les conditions initiales pour chaque photon
    initial_conditions = np.zeros((num_samples, 8))  # Shape (num_samples, 8)
    initial_conditions[:, 0] = 0.0  # Eta initiale (1)
    initial_conditions[:, 1:4] = r0  # Position initiale (x, y, z)
    initial_conditions[:, 5:8] = starting_speeds  # Vitesse initiale (vx, vy, vz)
    initial_conditions[:, 4] = np.sqrt(initial_conditions[:, 5]**2 + initial_conditions[:, 6]**2 + initial_conditions[:, 7]**2)  
    print(initial_conditions[1])

    # Quantités à passer à la fonction d'intégration
    quantities = (c, grid.a_p, grid.a, grid.phi, grid.dphidx, grid.dphidy, grid.dphidz)

    # Intégrer le système pour chaque photon
    results = []
    for i in range(num_samples):
        y0 = initial_conditions[i]
        result = integrate_system(y0, f_ds2_0, "rk4", dt, t0, t1, grid)
        results.append(result)

    results = np.array(results)  # Shape (num_samples, num_steps, 8)
    
    # Visualiser les résultats pour le premier photon
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(results[0, :, 1], results[0, :, 2], label='Trajectoire du photon')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Trajectoire du photon dans le cône')
    ax.legend()
    plt.show()
    # Visualiser les résultats pour le deuxième photon

if __name__ == "__mains__":
    N = 2**9
    observer_position = (0.0, 0.0, 0.0)  # Position de l'observateur
    observing_angle = (np.pi/4, np.pi/4)  # Orientation de l'observateur (theta, phi)
    aperture_angle = np.pi / 12  # Angle d'ouverture de l'observateur
    cone = (observer_position, observing_angle, aperture_angle)
    grid = Grid3D(N, cone=cone)
    
    mass = 10**13
    radius = 3*grid.dx
    center = (0.5, 0.5, 0.5)  # Centre de la sphère
    density_type = 'uniform'  # Type de densité ('uniform' ou 'test')
    sphere = spherical_mass(mass, radius, center, density_type)
    
    # Remplir la grille avec phi_example dans le cône
    grid.set_phi(sphere.potential)
    print("phi done")
    grid.set_density(sphere.uniform_density)
    print("density done")
    grid.compute_gradients()
    print("gradients done")
    
    grid.save(filename="spherical_mass_grid_N-2p9_R3dx_M10p13.npz")


# Create and save two grids, one with a spherical mass, and one empty
if __name__ == "__mains__":
    N = 2**9
    
    # x-axis oriented cone
    obs_position = (0.0, 0.5, 0.5)  # Position de l'observateur
    cone_orientation = (np.pi/2, 0)  # Theta, Phi en radians
    cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians
    
    # z-axis oriented cone
    obs_position = (0.5, 0.5, 0.0)  # Position de l'observateur
    cone_orientation = (0, 0)  # Theta, Phi en radians
    cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians
    
    # y-axis oriented cone
    obs_position = (0.5, 0.0, 0.5)  # Position de l'observateur
    cone_orientation = (np.pi/2, np.pi/2)  # Theta, Phi en radians
    cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians
    
    # cone oriented towards the center of the grid, observer in a corner (0,0,0)
    obs_position = (0.0, 0.0, 0.0)  # Position de l'observateur
    cone_orientation = (np.pi/4, np.pi/4)  # Theta, Phi en radians
    cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians

    cone = (obs_position, cone_orientation, cone_opening_angle)
    
    grid = Grid3D(N,cone=cone)
    
    G = 6.67430e-11  # Constante gravitationnelle en m^3 kg^-1 s^-2
    M = 10**13  # Masse de la sphère
    R = 3*grid.dx  # Rayon de la sphère
    center = (0.5, 0.5, 0.5)  # Centre de la sphère
    density_type = 'uniform'  # Type de densité ('uniform' ou 'test')
    sphere = spherical_mass(G*M, R, center, density_type)
    
    
    grid.set_phi(sphere.potential)
    grid.set_density(sphere.uniform_density)
    grid.compute_gradients()
    grid.save(filename="spherical_mass_grid_N-2p9_R3dx_M10p13.npz")
    
    del grid, sphere
    grid = Grid3D(N,cone=cone)
    grid.compute_gradients()
    grid.save(filename="empty_grid_N-2p9.npz")
    


if __name__ == "__mains__" : 
    filename = "spherical_mass_grid_N-2p9_R3dx_M10p13.npz"

    grid = Grid3D.load_from_file(filename=filename)
    physical_scale = 1e9 * 3.086e22  # Gpc to meters
    
     
    observer_position = grid.observer_position  # Position de l'observateur
    observing_angle = grid.observing_angle  # Orientation de l'observateur (theta, phi)
    aperture_angle = grid.aperture_angle  # Angle d'ouverture de l'observateur

    # Physical quantities
    G = 6.67430e-11  # Gravitational constant in m^3 kg^-1 s^-2
    M = 10**13       # Mass of the sphere in kg
    R = 3 * grid.dx  # Radius of the sphere in meters
    c = 3e8          # Speed of light in m/s

    num_samples = 10
    initial_conditions = np.zeros((num_samples, 8))  # Shape (num_samples, 8)
    initial_conditions[:, 0:4] = (0.0, 0.0, 0.0, 0.0)  # Position initiale (x, y, z)
    initial_conditions[:, 5:8] = generate_speed_in_cone(num_samples, c, observing_angle, aperture_angle)  # Vitesse initiale (vx, vy, vz)
    initial_conditions[:, 4] = np.sqrt(initial_conditions[:, 5]**2 + initial_conditions[:, 6]**2 + initial_conditions[:, 7]**2) # speed time component in flat spacetime

    # generated initial conditions for the photons, starting integration
    dt = 0.001  # Time step
    t = 0
    t0 = 0.0  # Initial time
    t1 = 0.1  # Final time
    #quantities = (c, grid.a_p, grid.a, grid.phi, grid.dphidx, grid.dphidy, grid.dphidz)
    
    results = []
    for i in range(num_samples):
        y0 = initial_conditions[i]
        result = integrate_system(y0, f_ds2_0, "rk4", dt, t0, t1, grid)
        results.append(result)
        grid.a = 1.0
        grid.a_p = grid.friedmann(grid.a)
    
    from mpl_toolkits.mplot3d import Axes3D
    
    # Visualize the trajectories of photons in 3D
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot the trajectories for all photons
    for i in range(num_samples):
        ax.plot(results[i, :, 1], results[i, :, 2], results[i, :, 3], alpha=0.6)
    
    # Customize the plot
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_title('3D Trajectories of Photons')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    plt.show()
    
from mpl_toolkits.mplot3d import Axes3D

# Your result data (as a NumPy array)
result = np.array([
    [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00,  4.83526621e-01,  3.11144136e-01,  8.18163391e-01],
    [ 1.10301549e-03, -1.24591078e-01, -1.24781218e-01, -1.24221968e-01,  1.22090558e+00, -2.76891205e+02, -2.77101667e+02, -2.76482645e+02],
    [ 2.49954248e-03, -4.42703391e-01, -4.43133885e-01, -4.41867697e-01,  1.60848741e+00, -3.68010503e+02, -3.68286891e+02, -3.67473968e+02],
    [ 4.48039808e-03, -9.03581152e-01, -9.04344795e-01, -9.02098728e-01,  2.48511124e+00, -5.88071883e+02, -5.88480546e+02, -5.87278549e+02],
    [ 8.27379696e-03, -2.38003309e+00, -2.37748905e+00, -2.38512725e+00,  6.41195564e+00, -3.58850923e+03, -3.57549482e+03, -3.61433013e+03],
    [ 6.71234757e-02, -3.57245061e+01, -3.56034569e+01, -3.59646998e+01,  3.51121409e+03, -2.00673990e+06, -1.99970921e+06, -2.02068713e+06],
    [ 5.35138490e+19, -3.12043971e+22, -3.11592359e+22, -3.12939509e+22,  6.29304261e+45, -3.69384439e+48, -3.69096486e+48, -3.69955111e+48],
    [            np.inf,             np.nan,             np.nan,             np.nan,             np.nan,             np.nan,             np.nan,             np.nan]
])

# Remove invalid rows (where x, y, z are nan or inf)
valid = np.isfinite(result[:, 1]) & np.isfinite(result[:, 2]) & np.isfinite(result[:, 3])
result_clean = result[valid]

# Extract coordinates
x = result_clean[:, 1]
y = result_clean[:, 2]
z = result_clean[:, 3]
t = result_clean[:, 0]

# Plot 3D trajectory
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot(x, y, z, label='3D Trajectory')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
ax.set_title('Time Evolution of 3D Trajectory')
plt.legend()
plt.show()
    

