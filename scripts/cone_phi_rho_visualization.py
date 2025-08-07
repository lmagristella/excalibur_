import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button
from EXCALIBUR.Objects import *
from EXCALIBUR.Integrator import *
from EXCALIBUR.Grid3D import *

N = 2**7
physical_size = 1000 # Mpc

###################### Choosing between different observation cones #####################

# x-axis oriented cone
obs_position = (0.0, 0.5, 0.5)  # Observer position in normalized comoving coordinates
cone_orientation = (np.pi/2, 0)  # Theta, Phi in radians
cone_opening_angle = np.pi / 12  # Aperture angle in radians

# z-axis oriented cone
obs_position = (0.5, 0.5, 0.0)  
cone_orientation = (0, 0)  
cone_opening_angle = np.pi / 12  

# y-axis oriented cone
obs_position = (0.5, 0.0, 0.5)  
cone_orientation = (np.pi/2, np.pi/2)  
cone_opening_angle = np.pi / 12  

# cone oriented towards the center of the grid, observer in a corner (0,0,0)
obs_position = (0.0, 0.0, 0.0)  
cone_orientation = (np.pi/4, np.pi/4)  
cone_opening_angle = np.pi / 12  

##########################################################################################
cone = (obs_position, cone_orientation, cone_opening_angle)

grid = Grid3D(N,cone=cone, physical_size=physical_size) 

M = 10**13  # Masse de la sphère 
R = 3*grid.dx  # Rayon de la sphère
center = np.array([0.5, 0.5, 0.5]) * physical_size  # Centre de la sphère
density_type = 'uniform'  # Type de densité ('uniform' ou 'test')

sphere = spherical_mass(M, R, center, density_type)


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


#Récupérer une slice de la grille à z=0.5, pour phi et rho, et les plots sur deux subplots
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
# Initialisation de l'image avec une slice à z=0.5
if grid.is_sparse:
    slice_img = grid.get_slice(axis='z', value=0.5).todense()
else:
    slice_img = grid.get_slice(axis='z', value=0.5)
im = ax[0].imshow(slice_img, origin='lower',  cmap='viridis')
fig.colorbar(im, ax=ax[0], label=r'$\phi$'+' in Mpc²/Gyr²')
ax[0].set_xlabel('x')
ax[0].set_ylabel('y')
ax[0].set_title(f'Slice de $\phi$ pour z=0.5')
if grid.is_sparse:
    slice_img = grid.get_slice(axis='z', value=0.5, quantity="density").todense()
else:
    slice_img = grid.get_slice(axis='z', value=0.5, quantity="density")
im = ax[1].imshow(slice_img, origin='lower', extent=[0, 1, 0, 1], cmap='viridis', vmin=0, vmax=np.max(grid.rho))
fig.colorbar(im, ax=ax[1], label=r'$\rho$'+' in Msun/Mpc³')
ax[1].set_xlabel('x')
ax[1].set_ylabel('y')
ax[1].set_title(f'Slice de $\\rho$ pour z=0.5')
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(6, 5))
# Initialisation de l'image avec une slice à z=0
if grid.is_sparse:
    slice_img = grid.get_slice(axis='z', value=0.0).todense()
else:
    slice_img = grid.get_slice(axis='z', value=0.0)
im = ax.imshow(slice_img, origin='lower',  cmap='viridis')
fig.colorbar(im, ax=ax, label=r'$\phi$'+'in Mpc^2/Gyr^2')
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
    
vmin = np.min(grid.phi)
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

slider_gm = Slider(ax_gm, 'M', 1e10, 1e13, valinit=M, valstep=1e10)
slider_r = Slider(ax_r, 'Rayon R', grid.dx, 50*grid.dx, valinit=R, valstep=grid.dx)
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
    ax.set_title(f"Potentiel $\phi$ (GM={gm:.2e}, R={r:.2e}) pour z={z_val:.2f}")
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