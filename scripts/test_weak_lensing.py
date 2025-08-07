import numpy as np
import matplotlib.pyplot as plt
from EXCALIBUR.Grid3D import *
from EXCALIBUR.Objects import *
from EXCALIBUR.Distributions import *
from EXCALIBUR.Lensing import *
from EXCALIBUR.Integrator import *

# Configuration de la grille
N = 512
physical_size = 100  # Mpc
grid = Grid3D(N, physical_size=physical_size)

# Création des halos
M = 10**15  # Masse en Msun
concentration = 1
R = 100*grid.dx
R /= concentration  # Rayon en Mpc

halo1 = generate_halo(M, R, center=np.array([0.5, 0.5, 0.5]) * grid.physical_size, density_type='nfw', concentration=concentration)
halos = [halo1]

# Ajout des halos à la grille
apply_to_grid(grid, halos)

# Construire plan de potentiel projeté
dx = grid.dx  # Pas de grille
phi = grid.phi  # Potentiel gravitationnel 3D
psi = project_potential(phi, dx, axis='z', method='sum')  # Potentiel projeté le long de l'axe z

# Calcul des champs de lentille
flexion = True  # Calculer les champs de flexion

if flexion:
    kappa, gamma1, gamma2, f1, f2, g1, g2 = compute_lensing_fields(psi, dx, flexion=True)
else:
    kappa, gamma1, gamma2 = compute_lensing_fields(psi, dx, flexion=False)
# Affichage des résultats
plt.figure(figsize=(12, 8))
plt.subplot(3, 3, 1)
plt.imshow(kappa, origin='lower', extent=(0, grid.physical_size, 0, grid.physical_size), cmap='viridis')
plt.colorbar(label='Convergence (κ)')
plt.title('Convergence (κ)')    
plt.subplot(3, 3, 2)
plt.imshow(gamma1, origin='lower', extent=(0, grid.physical_size, 0, grid.physical_size), cmap='viridis')
plt.colorbar(label='Shear (γ1)')
plt.title('Shear (γ1)')
plt.subplot(3, 3, 3)
plt.imshow(gamma2, origin='lower', extent=(0, grid.physical_size, 0, grid.physical_size), cmap='viridis')
plt.colorbar(label='Shear (γ2)')
plt.title('Shear (γ2)')
if flexion:
    plt.subplot(3, 3, 4)
    plt.imshow(f1, origin='lower', extent=(0, grid.physical_size, 0, grid.physical_size), cmap='viridis')
    plt.colorbar(label='Flexion (f1)')
    plt.title('Flexion (f1)')
    plt.subplot(3, 3, 5)
    plt.imshow(f2, origin='lower', extent=(0, grid.physical_size, 0, grid.physical_size), cmap='viridis')
    plt.colorbar(label='Flexion (f2)')
    plt.title('Flexion (f2)')
    plt.subplot(3, 3, 6)
    plt.imshow(g1, origin='lower', extent=(0, grid.physical_size, 0, grid.physical_size), cmap='viridis')
    plt.colorbar(label='Flexion (g1)')
    plt.title('Flexion (g1)')
    plt.subplot(3, 3, 7)
    plt.imshow(g2, origin='lower', extent=(0, grid.physical_size, 0, grid.physical_size), cmap='viridis')
    plt.colorbar(label='Flexion (g2)')
    plt.title('Flexion (g2)')
    plt.tight_layout()
    plt.show()
else:
    plt.tight_layout()
    plt.show()