import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt
from scipy.integrate import quad

# Cosmologie LCDM
Omega_m = 0.3
Omega_L = 0.7

def E(a):
    return np.sqrt(Omega_m / a**3 + Omega_L)

def integrand(a):
    return 1.0 / (a**3 * E(a)**3)

def growth_factor_LCDM(a):
    integral, _ = quad(integrand, 0, a)
    D = 5 * Omega_m * E(a) / 2 * integral
    integral_1, _ = quad(integrand, 0, 1)
    D1 = 5 * Omega_m * E(1) / 2 * integral_1
    return D / D1

def a_of_eta(eta):
    return eta**2

def H_of_eta(eta):
    a = a_of_eta(eta)
    da_deta = 1.0  # approx, à remplacer par dérivée précise de a(eta)
    return da_deta / a


# Paramètres boîte
Lbox = 100.0
N = 64
x = np.linspace(0, Lbox, N)
y = np.linspace(0, Lbox, N)
z = np.linspace(0, Lbox, N)

eta_vals = np.linspace(-10, -0.1, 10)

num_clumps = 20
np.random.seed(69)
clump_positions = np.random.uniform(0, Lbox, size=(num_clumps, 3))
clump_amplitudes = np.random.uniform(-1e-5, 0, size=num_clumps)
clump_sigmas = np.random.uniform(3.0, 8.0, size=num_clumps)

xg, yg, zg = np.meshgrid(x, y, z, indexing='ij')

Phi_all = []

v_disp = 1.0  # vitesse comobile arbitraire en Mpc/unité_eta
clump_velocities = np.random.random(size=clump_positions.shape)  # au départ au repos

for i, eta in enumerate(eta_vals):
    a = a_of_eta(eta)
    H_conf = H_of_eta(eta)
    D = growth_factor_LCDM(a)

    # Calcul du potentiel à partir des clumps
    Phi = np.zeros((N, N, N))
    for pos, amp, sig in zip(clump_positions, clump_amplitudes, clump_sigmas):
        dx2 = (xg - pos[0])**2 + (yg - pos[1])**2 + (zg - pos[2])**2
        Phi += amp * np.exp(-dx2 / (2 * sig**2)) * D

    # Gradient du potentiel aux positions des clumps
    # On interpole Phi sur la grille et on calcule gradient par différences finies
    grad_Phi = np.zeros_like(clump_positions)
    for idx, pos in enumerate(clump_positions):
        # Indices proches de la position dans la grille
        ix = np.searchsorted(x, pos[0]) - 1
        iy = np.searchsorted(y, pos[1]) - 1
        iz = np.searchsorted(z, pos[2]) - 1
        # Garder dans l'intervalle
        ix = np.clip(ix, 1, N-2)
        iy = np.clip(iy, 1, N-2)
        iz = np.clip(iz, 1, N-2)

        # Différences finies centrées
        dPhidx = (Phi[ix+1, iy, iz] - Phi[ix-1, iy, iz]) / (x[ix+1] - x[ix-1])
        dPhidy = (Phi[ix, iy+1, iz] - Phi[ix, iy-1, iz]) / (y[iy+1] - y[iy-1])
        dPhidz = (Phi[ix, iy, iz+1] - Phi[ix, iy, iz-1]) / (z[iz+1] - z[iz-1])

        grad_Phi[idx] = np.array([dPhidx, dPhidy, dPhidz])

    # Intégration Euler des vitesses et positions
    d_eta = eta_vals[1] - eta_vals[0]
    clump_velocities += (-grad_Phi - H_conf * clump_velocities) * d_eta
    clump_positions += clump_velocities * d_eta
    clump_positions %= Lbox

    Phi_all.append(Phi)
    
Phi_all = np.array(Phi_all)

phi_interp = RegularGridInterpolator((eta_vals, x, y, z), Phi_all, bounds_error=False, fill_value=0.0)

# Visualisation
fig, axs = plt.subplots(2, 5, figsize=(20, 8))
for i, eta in enumerate(eta_vals):
    ax = axs.flat[i]
    im = ax.imshow(Phi_all[i, :, :, N//2], extent=[0, Lbox, 0, Lbox], origin='lower', cmap='seismic')
    ax.set_title(f"eta = {eta:.2f}")
    ax.set_xlabel("x [Mpc/h]")
    ax.set_ylabel("y [Mpc/h]")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.suptitle("Évolution du potentiel gravitationnel (slice z = milieu)", y=1.02, fontsize=16)
plt.show()
