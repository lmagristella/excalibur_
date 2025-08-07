import numpy as np
import matplotlib.pyplot as plt

def project_potential(phi, dx, axis='z', method='sum'):
    """
    Projette le potentiel 3D phi le long d’un axe donné pour obtenir un potentiel 2D projeté.

    :param phi: ndarray 3D (N, N, N), potentiel gravitationnel.
    :param dx: float, pas de grille (en unités physiques).
    :param axis: str, 'x', 'y' ou 'z' — direction de projection.
    :param method: 'sum' (intégration) ou 'mean' (projection moyenne).
    :return: ndarray 2D (champ projeté)
    """
    axis_map = {'x': 0, 'y': 1, 'z': 2}
    if axis not in axis_map:
        raise ValueError("axis must be 'x', 'y', or 'z'")

    ax = axis_map[axis]

    if method == 'sum':
        return np.sum(phi, axis=ax) * dx  # ∫φ dz ≈ Σ φ_i * dx
    elif method == 'mean':
        return np.mean(phi, axis=ax)
    else:
        raise ValueError("method must be 'sum' or 'mean'")
    
def compute_lensing_fields(psi, dx, flexion=False):
    """
    Calcule kappa, gamma1 et gamma2 à partir du potentiel projeté.
    Si flexion=True, calcule également les champs de flexion.
    :param psi: ndarray 2D, potentiel projeté.
    :param dx: float, pas de grille (en unités physiques).
    :param flexion: bool, si True, calcule les champs de flexion.
    :return: tuple (kappa, gamma1, gamma2) ou (kappa, gamma1, gamma2, flexion1, flexion2)
    """
    # Calcul des dérivées pour gamma1 et gamma2
    dpsi_dx = np.gradient(psi, dx, axis=0)
    dpsi_dy = np.gradient(psi, dx, axis=1)
    d2psi_dxdy = np.gradient(dpsi_dx, dx, axis=1)
    d2psi_dydx = np.gradient(dpsi_dy, dx, axis=0)

    d2psi_dx2 = np.gradient(dpsi_dx, dx, axis=0)
    d2psi_dy2 = np.gradient(dpsi_dy, dx, axis=1)
    
    # Calcul de kappa
    # kappa = 0.5 * (dpsi_dx**2 + dpsi_dy**2)
    
    # Calcul de kappa, gamma1 et gamma2
    kappa = 0.5 * (d2psi_dx2 + d2psi_dy2)
    gamma1 = 0.5 * (d2psi_dx2 - d2psi_dy2)
    gamma2 = 0.5 * (d2psi_dxdy + d2psi_dydx)
    
    if flexion:
        # Calcul des champs de flexion
        f1 = np.gradient(gamma1, dx, axis=0) + np.gradient(gamma2, dx, axis=1)
        f2 = np.gradient(gamma2, dx, axis=0) - np.gradient(gamma1, dx, axis=1)
        g1 = np.gradient(gamma1, dx, axis=0) - np.gradient(gamma2, dx, axis=1)
        g2 = np.gradient(gamma2, dx, axis=0) + np.gradient(gamma1, dx, axis=1)

        return kappa, gamma1, gamma2, f1, f2, g1, g2

    return kappa, gamma1, gamma2

