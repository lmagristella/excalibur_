import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button
"""from EXCALIBUR import Objects
from EXCALIBUR.Integrator import *
from EXCALIBUR.Grid3D import *"""
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'EXCALIBUR')))
from Grid3D import *
from Objects import *
from Constants import *


N = 2**4
physical_size = 1000 # Mpc
grid = Grid3D(N, physical_size=physical_size)    
# x-axis oriented cone
obs_position = np.array([0.0, 0.5, 0.5]) * physical_size  # Position de l'observateur
cone_orientation = (np.pi/2, 0)  # Theta, Phi en radians
cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians

# z-axis oriented cone
obs_position = np.array([0.5, 0.5, 0.0]) * physical_size  # Position de l'observateur
cone_orientation = (0, 0)  # Theta, Phi en radians
cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians



# cone oriented towards the center of the grid, observer in a corner (0,0,0)
obs_position = np.array([0.0, 0.0, 0.0]) * physical_size  # Position de l'observateur
cone_orientation = (np.pi/4, np.pi/4)  # Theta, Phi en radians
cone_opening_angle = np.pi / 12  # Angle d'ouverture en radians

# cone for test
obs_position = np.array([0, 0, 0]) * physical_size  # Position de l'observateur
cone_orientation = (np.arccos(np.sqrt(3)/3), np.pi/4)  # Theta, Phi en radians
cone_opening_angle = 7 * np.pi/180  # Angle d'ouverture en radians

# y-axis oriented cone
obs_position = np.array([0.5, 0.0, 0.5]) * physical_size  # Position de l'observateur
cone_orientation = (np.pi/2, np.pi/2)  # Theta, Phi en radians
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

ax.set_box_aspect([1, 1, 1])
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
ax.set_title('Pixels dans le cône')
plt.show()