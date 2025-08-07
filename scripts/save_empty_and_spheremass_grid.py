import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button
from EXCALIBUR.Objects import *
from EXCALIBUR.Integrator import *
from EXCALIBUR.Grid3D import *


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