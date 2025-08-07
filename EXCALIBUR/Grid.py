from . import Constants as cst
import numpy as np
import matplotlib.pyplot as plt
import scipy.fft as fft
import sparse as sp
from pyamg import ruge_stuben_solver
from scipy.sparse import diags
from scipy.integrate import quad
from numba import jit, njit
from astropy.cosmology import LambdaCDM
from astropy import units as u



class Grid4D:
    def __init__(self, eta_vals, grid3d_list, grid_redshifts=None, grid_cosmology=[0.7, 0.3, 0.0, 0.7]):
        """
        eta_vals : liste des temps conformes correspondant aux snapshots
        grid3d_list : liste d'objets Grid3D (même ordre que eta_vals)
        """
        self.eta_vals = np.array(eta_vals)
        self.grid3d_list = grid3d_list
        self.grid_redshifts = grid_redshifts
        self.h = grid_cosmology[0]
        self.Omega_m = grid_cosmology[1]
        self.Omega_r = grid_cosmology[2]
        self.Omega_Lambda = grid_cosmology[3]
        self.Omega_k = 1 - self.Omega_m - self.Omega_r - self.Omega_Lambda
        
        assert len(eta_vals) == len(grid3d_list), "Incohérence eta/snapshots"

    def _find_bracketing_indices(self, eta):
        idx = np.searchsorted(self.eta_vals, eta) - 1
        return np.clip(idx, 0, len(self.eta_vals) - 2)

    def interpolate_scalar(self, eta, pos, field_name="phi"):
        idx = self._find_bracketing_indices(eta)
        eta0, eta1 = self.eta_vals[idx], self.eta_vals[idx + 1]
        w = (eta - eta0) / (eta1 - eta0)

        f0 = getattr(self.grid3d_list[idx], f"get_{field_name}")(*pos)
        f1 = getattr(self.grid3d_list[idx + 1], f"get_{field_name}")(*pos)
        return (1 - w) * f0 + w * f1

    def interpolate_gradient(self, eta, pos, field_name="phi"):
        idx = self._find_bracketing_indices(eta)
        eta0, eta1 = self.eta_vals[idx], self.eta_vals[idx + 1]
        w = (eta - eta0) / (eta1 - eta0)

        grad0 = getattr(self.grid3d_list[idx], f"grad_{field_name}")(*pos)
        grad1 = getattr(self.grid3d_list[idx + 1], f"grad_{field_name}")(*pos)
        return (1 - w) * grad0 + w * grad1

    def dphi_deta(self, eta, pos, field_name="phi", delta_eta=None):
        """Approxime ∂phi/∂η par différence centrale"""
        if delta_eta is None:
            delta_eta = (self.eta_vals[-1] - self.eta_vals[0]) / len(self.eta_vals)

        phi_plus = self.interpolate_scalar(eta + delta_eta, pos, field_name)
        phi_minus = self.interpolate_scalar(eta - delta_eta, pos, field_name)
        return (phi_plus - phi_minus) / (2 * delta_eta)
    
    def time_derivative(self, eta, pos, field_name="phi", delta_eta=None, order=1):
        """
        Approxime la dérivée temporelle d'ordre donné pour un champ spécifié par field_name.
        
        :param eta: Temps conforme actuel.
        :param pos: Position spatiale (x, y, z).
        :param field_name: Nom du champ pour lequel calculer la dérivée.
        :param delta_eta: Pas de temps pour la différence finie. Si None, il est calculé automatiquement.
        :param order: Ordre de la dérivée temporelle (1 pour la première dérivée, 2 pour la seconde, etc.).
        :return: Valeur approximée de la dérivée temporelle.
        """
        if delta_eta is None:
            delta_eta = (self.eta_vals[-1] - self.eta_vals[0]) / len(self.eta_vals)

        if order == 1:
            # Première dérivée (différence centrale)
            field_plus = self.interpolate_scalar(eta + delta_eta, pos, field_name)
            field_minus = self.interpolate_scalar(eta - delta_eta, pos, field_name)
            return (field_plus - field_minus) / (2 * delta_eta)
        elif order == 2:
            # Seconde dérivée (différence centrale)
            field_plus = self.interpolate_scalar(eta + delta_eta, pos, field_name)
            field_minus = self.interpolate_scalar(eta - delta_eta, pos, field_name)
            field_current = self.interpolate_scalar(eta, pos, field_name)
            return (field_plus - 2 * field_current + field_minus) / (delta_eta ** 2)
        else:
            raise ValueError("Seuls les ordres 1 et 2 sont supportés pour le moment.")

    
class Grid3D:
    # cone should be a tuple of (observer_position, observing_angle, aperture_angle)
    # observer_position: (x, y, z) coordinates of the observer
    # observing_angle: (theta, phi) angles in radians
    # aperture_angle: angle in radians defining the cone opening
    def __init__(self, grid_size, physical_size=1000, cone=(None, None, None), h=0.7, Omega_m=0.3, Omega_r=0.0, Omega_Lambda=0.7, redshift=0.0):
        """
        Initialise une grille régulière 3D de taille grid_size sur chaque dimension.
        Les coordonnées du domaine sont normalisées à [0,1].
        Chaque cellule contient une valeur de phi et un facteur d'échelle a(t).
        """
        self.observer_position, self.observing_angle, self.aperture_angle = cone
        self.grid_size = grid_size
        self.physical_size = physical_size  # Mpc
        self.dx = physical_size / grid_size  # Pas de la grille
        self.h = h
        self.H0 = 100 * h  # km/s/Mpc
        self.H0 = self.H0 * 3.24078e-20  # s^-1
        self.H0 = self.H0 * 60 * 60 * 24 * 365.25  # years^-1
        self.H0 = self.H0 * 1e9  # Gyr^-1

        self.Omega_m = Omega_m
        self.Omega_r = Omega_r
        self.Omega_Lambda = Omega_Lambda
        self.Omega_k = 1 - Omega_m - Omega_r - Omega_Lambda

        # Calculate the scale factor a and its derivative a_p based on the given redshift
        self.a = 1.0 / (1.0 + redshift)
        self.a_p = self.friedmann(self.a)

        self.a_values = [self.a]
        self.a_p_values = [self.a_p]
        self.physical_sizes = [self.physical_size]
        self.dx_values = [self.dx]

        self.matter_content = []  # List to store the objects in the grid

        if self.observer_position is None and self.observing_angle is None and self.aperture_angle is None:
            self.is_sparse = False
        else:
            self.is_sparse = True

        if self.is_sparse:
            self.cone_mask = self.is_in_cone()
            self.points_in_cone = np.array(np.where(self.cone_mask))
            coords = self.points_in_cone
            data = np.ones(coords.shape[1], dtype=float)  # 1 instead of 0 because of ambiguity with the fill_value
            data = data - 0.999999999

            self.phi = sp.COO(coords, data, shape=(self.grid_size, self.grid_size, self.grid_size))
            self.rho = sp.COO(coords, data, shape=(self.grid_size, self.grid_size, self.grid_size))
            self.dphi_dx = sp.COO(coords, data, shape=(self.grid_size, self.grid_size, self.grid_size))
            self.dphi_dy = sp.COO(coords, data, shape=(self.grid_size, self.grid_size, self.grid_size))
            self.dphi_dz = sp.COO(coords, data, shape=(self.grid_size, self.grid_size, self.grid_size))
        else:
            self.phi = np.zeros((self.grid_size, self.grid_size, self.grid_size), dtype=float)
            self.rho = np.zeros((self.grid_size, self.grid_size, self.grid_size), dtype=float)
            self.dphi_dx = np.zeros((self.grid_size, self.grid_size, self.grid_size), dtype=float)
            self.dphi_dy = np.zeros((self.grid_size, self.grid_size, self.grid_size), dtype=float)
            self.dphi_dz = np.zeros((self.grid_size, self.grid_size, self.grid_size), dtype=float)
            
    def friedmann(self, a):
        """
        Compute da/dt using the Friedmann equation.
        :param a: Scale factor
        :return: da/dt (derivative of the scale factor)
        """
        return - a * self.H0 * np.sqrt(
            self.Omega_m/a**3 + 
            self.Omega_r/a**4 +
            self.Omega_Lambda +
            self.Omega_k/a**2
        )
    
    def get_a(self, x, y, z):
        """
        Returns the scale factor a(t) at the given coordinates.
        :param x: x-coordinate
        :param y: y-coordinate
        :param z: z-coordinate
        :return: Scale factor a(t)
        """
        return self.a
    
    def get_a_p(self, x, y, z):
        """
        Returns the derivative of the scale factor a(t) at the given coordinates.
        :param x: x-coordinate
        :param y: y-coordinate
        :param z: z-coordinate
        :return: Derivative of the scale factor a(t)
        """
        return self.a_p
    
    def apply_to_grid(self, halos, add=True):
        """
        Applique les halos à la grille en utilisant .set_density et .set_phi des objets. 
        Stocke les objets dans matter_content.
        :param halos: Liste d'objets à appliquer à la grille.
        """
        for halo in halos:
            self.set_density(halo.density, add=add)
            self.set_phi(halo.potential, add=add)
            self.matter_content.append(halo)
    
    def update_grid_cosmology(self, dt):
        """
        Update the scale factor a(t) using the Friedmann equation.
        Stores the values in a_values and a_p_values.
        :param dt: Time step
        """
        k1 = self.a_p
        k2 = self.friedmann(self.a + 0.5 * dt * k1)
        k3 = self.friedmann(self.a + 0.5 * dt * k2)
        k4 = self.friedmann(self.a + dt * k3)
        
        self.a -= dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.a_p = self.friedmann(self.a)
        self.physical_size = self.a * self.physical_sizes[0]
        self.dx = self.physical_size / self.grid_size
        
        self.a_values.append(self.a)
        self.a_p_values.append(self.a_p)
        self.physical_sizes.append(self.physical_size)
        self.dx_values.append(self.dx)
        
    
    def scale_grid_to_cosmology(self):
        """
        Scale the grid to the current cosmological parameters.
        This method updates the physical size and dx based on the current scale factor a(t).
        Then, it updates the phi, rho, and gradient fields accordingly.
        Please note that you can't set a halo to have a radius based on the grid.dx, because the grid.dx is not constant.
        :return: None
        """
        self.physical_size = self.a * self.physical_sizes[0]
        self.dx = self.physical_size / self.grid_size

        if self.is_sparse:
            # Update the sparse grid with the new physical size and dx
            coords = self.points_in_cone
            data = np.ones(coords.shape[1], dtype=float)
            data = data - 0.999999999
            self.phi = sp.COO(coords, data, shape=(self.grid_size, self.grid_size, self.grid_size))
            self.rho = sp.COO(coords, data, shape=(self.grid_size, self.grid_size, self.grid_size))
            self.dphi_dx = sp.COO(coords, data, shape=(self.grid_size, self.grid_size, self.grid_size))
            self.dphi_dy = sp.COO(coords, data, shape=(self.grid_size, self.grid_size, self.grid_size))
            self.dphi_dz = sp.COO(coords, data, shape=(self.grid_size, self.grid_size, self.grid_size))
        else:
            # Update the dense grid with the new physical size and dx
            self.phi = np.zeros((self.grid_size, self.grid_size, self.grid_size), dtype=float)
            self.rho = np.zeros((self.grid_size, self.grid_size, self.grid_size), dtype=float)
            self.dphi_dx = np.zeros((self.grid_size, self.grid_size, self.grid_size), dtype=float)
            self.dphi_dy = np.zeros((self.grid_size, self.grid_size, self.grid_size), dtype=float)
            self.dphi_dz = np.zeros((self.grid_size, self.grid_size, self.grid_size), dtype=float)
            
        for halo in self.matter_content:
            new_center = halo.center * self.physical_size / self.physical_sizes[-2]
            halo.scale_center(new_center)
            self.set_density(halo.density, add=True)
            self.set_phi(halo.potential, add=True)
        # Recompute the gradients after scaling the grid
        self.compute_gradients()
        
        
        
    def is_in_cone(self):
        """
        Returns a 3D boolean array indicating whether each point in the grid is inside the cone.
        """
        indices = np.indices((self.grid_size, self.grid_size, self.grid_size), dtype=float)
        x = (indices[0] + 0.5) * self.dx
        y = (indices[1] + 0.5) * self.dx
        z = (indices[2] + 0.5) * self.dx

        cx, cy, cz = self.observer_position
        vx, vy, vz = x - cx, y - cy, z - cz
        norm = np.sqrt(vx**2 + vy**2 + vz**2)
        vx, vy, vz = vx / norm, vy / norm, vz / norm  # Normalize

        theta, phi = self.observing_angle
        cone_dir = np.array([
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta)
        ])
        dot_product = vx * cone_dir[0] + vy * cone_dir[1] + vz * cone_dir[2]
        return dot_product >= np.cos(self.aperture_angle)
    


    def set_phi(self, phi_calc, add=True):
        """
        Sets the phi grid based on the input type:
        - If phi_calc is a function, it calculates phi values using the function.
        - If phi_calc is a sparse.COO object, it directly assigns it to self.phi.
        - If phi_calc is a numpy ndarray, it directly assigns it to self.phi.
        :param phi_calc: Function, sparse.COO, or numpy.ndarray to set phi.
        :param add: If True, the new potential is added to the existing potential.
                    If False, the existing potential is replaced.
        """
        if not add:
            # Reset the phi grid
            if self.is_sparse:
                self.phi = sp.COO(self.phi.coords, np.zeros_like(self.phi.data), shape=self.phi.shape)
            else:
                self.phi = np.zeros_like(self.phi)
    
        if callable(phi_calc):  # Check if phi_calc is a function
            indices = np.indices((self.grid_size, self.grid_size, self.grid_size), dtype=float)
            x = (indices[0] + 0.5) * self.dx
            y = (indices[1] + 0.5) * self.dx
            z = (indices[2] + 0.5) * self.dx
    
            if self.is_sparse:
                coords = self.points_in_cone
                x_in_cone = x[self.cone_mask]
                y_in_cone = y[self.cone_mask]
                z_in_cone = z[self.cone_mask]
    
                phi_values = phi_calc(x_in_cone, y_in_cone, z_in_cone)
                self.phi += sp.COO(coords, phi_values, shape=(self.grid_size, self.grid_size, self.grid_size))
            else:
                self.phi += phi_calc(x, y, z)
    
        elif isinstance(phi_calc, sp.COO):  # Check if phi_calc is a sparse.COO object
            self.phi += phi_calc
    
        elif isinstance(phi_calc, np.ndarray):  # Check if phi_calc is a numpy ndarray
            self.phi += phi_calc
    
        else:
            raise TypeError("phi_calc must be a function, sparse.COO, or numpy.ndarray")


    def set_density(self, density_calc, add=True):
        """
        Sets the density grid based on the input type:
        - If density_calc is a function, it calculates density values using the function.
        - If density_calc is a sparse.COO object, it directly assigns it to self.rho.
        - If density_calc is a numpy ndarray, it directly assigns it to self.rho.
        :param density_calc: Function, sparse.COO, or numpy.ndarray to set density.
        :param add: If True, the new density is added to the existing density.
                    If False, the existing density is replaced.
        """
        if not add:
            # Reset the density grid
            if self.is_sparse:
                self.rho = sp.COO(self.rho.coords, np.zeros_like(self.rho.data), shape=self.rho.shape)
            else:
                self.rho = np.zeros_like(self.rho)

        if callable(density_calc):  # Check if density_calc is a function
            indices = np.indices((self.grid_size, self.grid_size, self.grid_size), dtype=float)
            x = (indices[0] + 0.5) * self.dx
            y = (indices[1] + 0.5) * self.dx
            z = (indices[2] + 0.5) * self.dx

            if self.is_sparse:
                coords = self.points_in_cone
                x_in_cone = x[self.cone_mask]
                y_in_cone = y[self.cone_mask]
                z_in_cone = z[self.cone_mask]

                density_values = density_calc(x_in_cone, y_in_cone, z_in_cone)
                self.rho += sp.COO(coords, density_values, shape=(self.grid_size, self.grid_size, self.grid_size))
            else:
                self.rho += density_calc(x, y, z)

        elif isinstance(density_calc, sp.COO):  # Check if density_calc is a sparse.COO object
            self.rho += density_calc

        elif isinstance(density_calc, np.ndarray):  # Check if density_calc is a numpy ndarray
            self.rho += density_calc

        else:
            raise TypeError("density_calc must be a function, sparse.COO, or numpy.ndarray")



    def get_phi(self, x, y, z, method='CIC'):
        """
        Retourne la valeur de phi à la position (x, y, z) dans [0,1] selon la méthode
        d'interpolation donnée (NGP ou CIC).
        """
        if method.upper() == 'NGP':
            return self.phi_NGP(x, y, z)
        elif method.upper() == 'CIC':
            return self.phi_CIC(x, y, z)
        else:
            raise ValueError("Méthode d'interpolation inconnue. Choisir 'NGP' ou 'CIC'.")

    def phi_NGP(self, x, y, z):
        """
        Interpolation Nearest Grid Point (NGP).
        Returns the value of phi at the nearest grid point.
        """
        i = int(np.floor(x * self.grid_size)) % self.grid_size
        j = int(np.floor(y * self.grid_size)) % self.grid_size
        k = int(np.floor(z * self.grid_size)) % self.grid_size

        if self.is_sparse:
            # Check if the point exists in the sparse matrix
            if (i, j, k) in zip(*self.phi.coords):
                return self.phi[i, j, k]
            else:
                return 0.0  # Return 0 if the point is outside the sparse region
        else:
            return self.phi[i, j, k]

    def phi_CIC(self, x, y, z):
        """
        Interpolation Cloud-In-Cell (CIC) pour récupérer les valeurs de phi à des positions arbitraires.
        :param x: Coordonnées x des points.
        :param y: Coordonnées y des points.
        :param z: Coordonnées z des points.
        :return: Valeurs interpolées de phi aux positions données.
        """
        # Convertir les coordonnées en indices de grille
        idx = x * self.grid_size - 0.5
        idy = y * self.grid_size - 0.5
        idz = z * self.grid_size - 0.5

        i0 = np.floor(idx).astype(int)
        j0 = np.floor(idy).astype(int)
        k0 = np.floor(idz).astype(int)

        di = idx - i0
        dj = idy - j0
        dk = idz - k0

        # Assurez-vous que les indices restent dans les limites de la grille
        i0 = np.clip(i0, 0, self.grid_size - 2)
        j0 = np.clip(j0, 0, self.grid_size - 2)
        k0 = np.clip(k0, 0, self.grid_size - 2)

        # Interpolation CIC
        phi_interp = (
            (1 - di) * (1 - dj) * (1 - dk) * self.phi[i0, j0, k0] +
            di * (1 - dj) * (1 - dk) * self.phi[i0 + 1, j0, k0] +
            (1 - di) * dj * (1 - dk) * self.phi[i0, j0 + 1, k0] +
            (1 - di) * (1 - dj) * dk * self.phi[i0, j0, k0 + 1] +
            di * dj * (1 - dk) * self.phi[i0 + 1, j0 + 1, k0] +
            di * (1 - dj) * dk * self.phi[i0 + 1, j0, k0 + 1] +
            (1 - di) * dj * dk * self.phi[i0, j0 + 1, k0 + 1] +
            di * dj * dk * self.phi[i0 + 1, j0 + 1, k0 + 1]
        )

        return phi_interp
    
    def phi_CIC_vect(self, x, y, z):
        idx = x / self.dx - 0.5
        idy = y / self.dx - 0.5
        idz = z / self.dx - 0.5

        i0 = np.floor(idx).astype(int) % self.grid_size
        j0 = np.floor(idy).astype(int) % self.grid_size
        k0 = np.floor(idz).astype(int) % self.grid_size

        di = idx - i0
        dj = idy - j0
        dk = idz - k0

        # Vectorized weights
        wx = np.array([1 - di, di])
        wy = np.array([1 - dj, dj])
        wz = np.array([1 - dk, dk])

        # Slice the grid and compute weighted sum
        phi_slice = self.phi[i0:i0+2, j0:j0+2, k0:k0+2]
        return np.sum(phi_slice * wx[:, None, None] * wy[None, :, None] * wz[None, None, :])
    
    def phi_CIC_loop(self, x, y, z):
        """
        Interpolation Cloud-In-Cell (CIC).
        Performs linear interpolation using the 8 neighboring cells.
        """
        idx = x * self.grid_size - 0.5
        idy = y * self.grid_size - 0.5
        idz = z * self.grid_size - 0.5

        i0 = int(np.floor(idx))
        j0 = int(np.floor(idy))
        k0 = int(np.floor(idz))

        di = idx - i0
        dj = idy - j0
        dk = idz - k0

        def index(ind):
            return ind % self.grid_size

        phi_interp = 0.0
        for dx_ in [0, 1]:
            for dy_ in [0, 1]:
                for dz_ in [0, 1]:
                    wx = (1 - di) if dx_ == 0 else di
                    wy = (1 - dj) if dy_ == 0 else dj
                    wz = (1 - dk) if dz_ == 0 else dk

                    i = index(i0 + dx_)
                    j = index(j0 + dy_)
                    k = index(k0 + dz_)

                    if self.is_sparse:
                        if (i, j, k) in zip(*self.phi.coords):
                            phi_interp += self.phi[i, j, k] * wx * wy * wz
                    else:
                        phi_interp += self.phi[i, j, k] * wx * wy * wz

        return phi_interp

    
    def grad_phi(self, x, y, z, method='CIC', periodicity=False):
        """
        Retourne le gradient de phi à la position (x, y, z) dans [0,1] selon la méthode
        d'interpolation donnée (NGP ou CIC ou TSC).
        Si periodicity est True, les bords de la grille sont considérés comme périodiques.
        :param x: Coordonnée x du point.
        :param y: Coordonnée y du point.
        :param z: Coordonnée z du point.
        :param method: Méthode d'interpolation ('NGP', 'CIC', 'TSC').
        :param periodicity: Si True, les bords de la grille sont périodiques.
        """
        if method.upper() == 'NGP':
            return self.dphidx_NGP(x, y, z), self.dphidy_NGP(x, y, z), self.dphidz_NGP(x, y, z)
        elif method.upper() == 'CIC':
            return self.dphidx_CIC(x, y, z, periodicity), self.dphidy_CIC(x, y, z, periodicity), self.dphidz_CIC(x, y, z, periodicity)
        elif method.upper() == 'TSC':
            return self.dphidx_TSC(x, y, z), self.dphidy_TSC(x, y, z), self.dphidz_TSC(x, y, z)
        else:
            raise ValueError("Méthode d'interpolation inconnue. Choisir 'NGP', 'CIC' ou 'TSC'.")

    def dphidx_NGP(self, x, y, z):
        """
        Interpolation Nearest Grid Point (NGP) for the gradient of phi.
        Returns the value of dphi/dx at the nearest grid point.
        """
        i = int(np.floor(x * self.grid_size)) % self.grid_size
        j = int(np.floor(y * self.grid_size)) % self.grid_size
        k = int(np.floor(z * self.grid_size)) % self.grid_size

        if self.is_sparse:
            if (i, j, k) in zip(*self.points_in_cone):
                return self.dphi_dx[i, j, k]
            else:
                return 0.0
        else:
            return self.dphi_dx[i, j, k]
    
    def dphidy_NGP(self, x, y, z):
        """
        Interpolation Nearest Grid Point (NGP) for the gradient of phi.
        Returns the value of dphi/dx at the nearest grid point.
        """
        i = int(np.floor(x * self.grid_size)) % self.grid_size
        j = int(np.floor(y * self.grid_size)) % self.grid_size
        k = int(np.floor(z * self.grid_size)) % self.grid_size

        if self.is_sparse:
            if (i, j, k) in zip(*self.points_in_cone):
                return self.dphi_dy[i, j, k]
            else:
                return 0.0
        else:
            return self.dphi_dy[i, j, k]
    
    def dphidz_NGP(self, x, y, z):
        """
        Interpolation Nearest Grid Point (NGP) for the gradient of phi.
        Returns the value of dphi/dx at the nearest grid point.
        """
        i = int(np.floor(x * self.grid_size)) % self.grid_size
        j = int(np.floor(y * self.grid_size)) % self.grid_size
        k = int(np.floor(z * self.grid_size)) % self.grid_size

        if self.is_sparse:
            if (i, j, k) in zip(*self.points_in_cone):
                return self.dphi_dz[i, j, k]
            else:
                return 0.0
        else:
            return self.dphi_dz[i, j, k]


    def dphidx_CIC(self, x, y, z, periodicity=True):
        """
        Vectorized Cloud-In-Cell (CIC) interpolation for the gradient of phi in the x-direction.
        """
        idx = x / self.dx - 0.5
        idy = y / self.dx - 0.5
        idz = z / self.dx - 0.5

        i0 = np.floor(idx).astype(int)
        j0 = np.floor(idy).astype(int)
        k0 = np.floor(idz).astype(int)

        if periodicity:
            i0 %= self.grid_size
            j0 %= self.grid_size
            k0 %= self.grid_size
        else:
            # Check if the point is out of bounds
            if (i0 < 0 or i0 >= self.grid_size - 1 or
                j0 < 0 or j0 >= self.grid_size - 1 or
                k0 < 0 or k0 >= self.grid_size - 1):
                return 0

        di = idx - i0
        dj = idy - j0
        dk = idz - k0

        # Vectorized weights
        wx = np.array([1 - di, di])
        wy = np.array([1 - dj, dj])
        wz = np.array([1 - dk, dk])

        # Slice the grid and compute weighted sum
        dphi_dx_slice = self.dphi_dx[i0:i0+2, j0:j0+2, k0:k0+2]
        return np.sum(dphi_dx_slice * wx[:, None, None] * wy[None, :, None] * wz[None, None, :])

    def dphidy_CIC(self, x, y, z, periodicity=True):
        """
        Vectorized Cloud-In-Cell (CIC) interpolation for the gradient of phi in the y-direction.
        """
        idx = x / self.dx - 0.5
        idy = y / self.dx - 0.5
        idz = z / self.dx - 0.5

        i0 = np.floor(idx).astype(int)
        j0 = np.floor(idy).astype(int)
        k0 = np.floor(idz).astype(int)

        if periodicity:
            i0 %= self.grid_size
            j0 %= self.grid_size
            k0 %= self.grid_size
        else:
            # Check if the point is out of bounds
            if (i0 < 0 or i0 >= self.grid_size - 1 or
                j0 < 0 or j0 >= self.grid_size - 1 or
                k0 < 0 or k0 >= self.grid_size - 1):
                return 0

        di = idx - i0
        dj = idy - j0
        dk = idz - k0

        # Vectorized weights
        wx = np.array([1 - di, di])
        wy = np.array([1 - dj, dj])
        wz = np.array([1 - dk, dk])

        # Slice the grid and compute weighted sum
        dphi_dy_slice = self.dphi_dy[i0:i0+2, j0:j0+2, k0:k0+2]
        return np.sum(dphi_dy_slice * wx[:, None, None] * wy[None, :, None] * wz[None, None, :])

    def dphidz_CIC(self, x, y, z, periodicity=True):
        """
        Vectorized Cloud-In-Cell (CIC) interpolation for the gradient of phi in the z-direction.
        """
        idx = x / self.dx - 0.5
        idy = y / self.dx - 0.5
        idz = z / self.dx - 0.5
        
        i0 = np.floor(idx).astype(int)
        j0 = np.floor(idy).astype(int)
        k0 = np.floor(idz).astype(int)

        if periodicity:
            i0 %= self.grid_size
            j0 %= self.grid_size
            k0 %= self.grid_size
        else:
            # Check if the point is out of bounds
            if (i0 < 0 or i0 >= self.grid_size - 1 or
                j0 < 0 or j0 >= self.grid_size - 1 or
                k0 < 0 or k0 >= self.grid_size - 1):
                return 0

        di = idx - i0
        dj = idy - j0
        dk = idz - k0

        # Vectorized weights
        wx = np.array([1 - di, di])
        wy = np.array([1 - dj, dj])
        wz = np.array([1 - dk, dk])

        # Slice the grid and compute weighted sum
        dphi_dz_slice = self.dphi_dz[i0:i0+2, j0:j0+2, k0:k0+2]
        return np.sum(dphi_dz_slice * wx[:, None, None] * wy[None, :, None] * wz[None, None, :])

    def dphidx_TSC(self, x, y, z):
        """
        Triangular Shaped Cloud (TSC) interpolation for the gradient of phi in the x-direction.
        :param x: x-coordinates of the points.
        :param y: y-coordinates of the points.
        :param z: z-coordinates of the points.
        :return: Interpolated dphi/dx values at the given positions.
        """
        # Convert coordinates to grid indices
        idx = x / self.dx - 0.5
        idy = y / self.dx - 0.5
        idz = z / self.dx - 0.5

        i0 = np.floor(idx).astype(int)
        j0 = np.floor(idy).astype(int)
        k0 = np.floor(idz).astype(int)

        # Check if the point is out of bounds
        if (i0 - 1 < 0 or i0 + 2 > self.grid_size or
            j0 - 1 < 0 or j0 + 2 > self.grid_size or
            k0 - 1 < 0 or k0 + 2 > self.grid_size):
            return 0


        di = idx - i0
        dj = idy - j0
        dk = idz - k0

        # Compute TSC weights
        wx = np.array([
            0.5 * (1.5 - di)**2 * (di <= 1.5),
            0.75 - (di - 1)**2,
            0.5 * (di - 0.5)**2 * (di >= 0.5)
        ])
        wy = np.array([
            0.5 * (1.5 - dj)**2 * (dj <= 1.5),
            0.75 - (dj - 1)**2,
            0.5 * (dj - 0.5)**2 * (dj >= 0.5)
        ])
        wz = np.array([
            0.5 * (1.5 - dk)**2 * (dk <= 1.5),
            0.75 - (dk - 1)**2,
            0.5 * (dk - 0.5)**2 * (dk >= 0.5)
        ])

        # Ensure weights are valid for all points
        wx = np.clip(wx, 0, 1)
        wy = np.clip(wy, 0, 1)
        wz = np.clip(wz, 0, 1)

        # Slice the grid and compute weighted sum
        dphi_dx_slice = self.dphi_dx[i0-1:i0+2, j0-1:j0+2, k0-1:k0+2]
        return np.sum(dphi_dx_slice * wx[:, None, None] * wy[None, :, None] * wz[None, None, :])
    
    def dphidy_TSC(self, x, y, z):
        """
        Triangular Shaped Cloud (TSC) interpolation for the gradient of phi in the x-direction.
        :param x: x-coordinates of the points.
        :param y: y-coordinates of the points.
        :param z: z-coordinates of the points.
        :return: Interpolated dphi/dx values at the given positions.
        """
        # Convert coordinates to grid indices
        idx = x / self.dx - 0.5
        idy = y / self.dx - 0.5
        idz = z / self.dx - 0.5

        i0 = np.floor(idx).astype(int)
        j0 = np.floor(idy).astype(int)
        k0 = np.floor(idz).astype(int)

        # Check if the point is out of bounds
        if (i0 - 1 < 0 or i0 + 2 > self.grid_size or
            j0 - 1 < 0 or j0 + 2 > self.grid_size or
            k0 - 1 < 0 or k0 + 2 > self.grid_size):
            return 0

        di = idx - i0
        dj = idy - j0
        dk = idz - k0

        # Compute TSC weights
        wx = np.array([
            0.5 * (1.5 - di)**2 * (di <= 1.5),
            0.75 - (di - 1)**2,
            0.5 * (di - 0.5)**2 * (di >= 0.5)
        ])
        wy = np.array([
            0.5 * (1.5 - dj)**2 * (dj <= 1.5),
            0.75 - (dj - 1)**2,
            0.5 * (dj - 0.5)**2 * (dj >= 0.5)
        ])
        wz = np.array([
            0.5 * (1.5 - dk)**2 * (dk <= 1.5),
            0.75 - (dk - 1)**2,
            0.5 * (dk - 0.5)**2 * (dk >= 0.5)
        ])

        # Ensure weights are valid for all points
        wx = np.clip(wx, 0, 1)
        wy = np.clip(wy, 0, 1)
        wz = np.clip(wz, 0, 1)

        # Slice the grid and compute weighted sum
        dphi_dy_slice = self.dphi_dy[i0-1:i0+2, j0-1:j0+2, k0-1:k0+2]
        return np.sum(dphi_dy_slice * wx[:, None, None] * wy[None, :, None] * wz[None, None, :])
    
    def dphidz_TSC(self, x, y, z):
        """
        Triangular Shaped Cloud (TSC) interpolation for the gradient of phi in the x-direction.
        :param x: x-coordinates of the points.
        :param y: y-coordinates of the points.
        :param z: z-coordinates of the points.
        :return: Interpolated dphi/dx values at the given positions.
        """
        # Convert coordinates to grid indices
        idx = x / self.dx - 0.5
        idy = y / self.dx - 0.5
        idz = z / self.dx - 0.5

        i0 = np.floor(idx).astype(int)
        j0 = np.floor(idy).astype(int)
        k0 = np.floor(idz).astype(int)

        # Check if the point is out of bounds
        if (i0 - 1 < 0 or i0 + 2 > self.grid_size or
            j0 - 1 < 0 or j0 + 2 > self.grid_size or
            k0 - 1 < 0 or k0 + 2 > self.grid_size):
            return 0

        di = idx - i0
        dj = idy - j0
        dk = idz - k0

        # Compute TSC weights
        wx = np.array([
            0.5 * (1.5 - di)**2 * (di <= 1.5),
            0.75 - (di - 1)**2,
            0.5 * (di - 0.5)**2 * (di >= 0.5)
        ])
        wy = np.array([
            0.5 * (1.5 - dj)**2 * (dj <= 1.5),
            0.75 - (dj - 1)**2,
            0.5 * (dj - 0.5)**2 * (dj >= 0.5)
        ])
        wz = np.array([
            0.5 * (1.5 - dk)**2 * (dk <= 1.5),
            0.75 - (dk - 1)**2,
            0.5 * (dk - 0.5)**2 * (dk >= 0.5)
        ])

        # Ensure weights are valid for all points
        wx = np.clip(wx, 0, 1)
        wy = np.clip(wy, 0, 1)
        wz = np.clip(wz, 0, 1)

        # Slice the grid and compute weighted sum
        dphi_dz_slice = self.dphi_dz[i0-1:i0+2, j0-1:j0+2, k0-1:k0+2]
        return np.sum(dphi_dz_slice * wx[:, None, None] * wy[None, :, None] * wz[None, None, :])


    def dphidx_CIC_loop(self, x, y, z):
        """
        Interpolation Cloud-In-Cell (CIC) for the gradient of phi.
        Returns the value of dphi/dx at the position (x, y, z).
        """
        idx = x * self.grid_size - 0.5
        idy = y * self.grid_size - 0.5
        idz = z * self.grid_size - 0.5

        i0 = int(np.floor(idx))
        j0 = int(np.floor(idy))
        k0 = int(np.floor(idz))

        di = idx - i0
        dj = idy - j0
        dk = idz - k0

        def index(ind):
            return ind % self.grid_size

        dphi_dx_interp = 0.0
        for dx_ in [0, 1]:
            for dy_ in [0, 1]:
                for dz_ in [0, 1]:
                    wx = (1 - di) if dx_ == 0 else di
                    wy = (1 - dj) if dy_ == 0 else dj
                    wz = (1 - dk) if dz_ == 0 else dk

                    i = index(i0 + dx_)
                    j = index(j0 + dy_)
                    k = index(k0 + dz_)

                    if self.is_sparse:
                        if (i, j, k) in zip(*self.points_in_cone):
                            dphi_dx_interp += self.dphi_dx[i, j, k] * wx * wy * wz
                    else:
                        dphi_dx_interp += self.dphi_dx[i, j, k] * wx * wy * wz

        return dphi_dx_interp

    def dphidy_CIC_loop(self, x, y, z):
        """
        Interpolation Cloud-In-Cell (CIC) for the gradient of phi.
        Returns the value of dphi/dy at the position (x, y, z).
        """
        idx = x * self.grid_size - 0.5
        idy = y * self.grid_size - 0.5
        idz = z * self.grid_size - 0.5

        i0 = int(np.floor(idx))
        j0 = int(np.floor(idy))
        k0 = int(np.floor(idz))

        di = idx - i0
        dj = idy - j0
        dk = idz - k0

        def index(ind):
            return ind % self.grid_size

        dphi_dy_interp = 0.0
        for dx_ in [0, 1]:
            for dy_ in [0, 1]:
                for dz_ in [0, 1]:
                    wx = (1 - di) if dx_ == 0 else di
                    wy = (1 - dj) if dy_ == 0 else dj
                    wz = (1 - dk) if dz_ == 0 else dk

                    i = index(i0 + dx_)
                    j = index(j0 + dy_)
                    k = index(k0 + dz_)

                    if self.is_sparse:
                        if (i, j, k) in zip(*self.points_in_cone):
                            dphi_dy_interp += self.dphi_dy[i, j, k] * wx * wy * wz
                    else:
                        dphi_dy_interp += self.dphi_dy[i, j, k] * wx * wy * wz

        return dphi_dy_interp
    
    def dphidz_CIC_loop(self, x, y, z):
        """
        Interpolation Cloud-In-Cell (CIC) for the gradient of phi.
        Returns the value of dphi/dz at the position (x, y, z).
        """
        idx = x * self.grid_size - 0.5
        idy = y * self.grid_size - 0.5
        idz = z * self.grid_size - 0.5

        i0 = int(np.floor(idx))
        j0 = int(np.floor(idy))
        k0 = int(np.floor(idz))

        di = idx - i0
        dj = idy - j0
        dk = idz - k0

        def index(ind):
            return ind % self.grid_size

        dphi_dz_interp = 0.0
        for dx_ in [0, 1]:
            for dy_ in [0, 1]:
                for dz_ in [0, 1]:
                    wx = (1 - di) if dx_ == 0 else di
                    wy = (1 - dj) if dy_ == 0 else dj
                    wz = (1 - dk) if dz_ == 0 else dk

                    i = index(i0 + dx_)
                    j = index(j0 + dy_)
                    k = index(k0 + dz_)

                    if self.is_sparse:
                        if (i, j, k) in zip(*self.points_in_cone):
                            dphi_dz_interp += self.dphi_dz[i, j, k] * wx * wy * wz
                    else:
                        dphi_dz_interp += self.dphi_dz[i, j, k] * wx * wy * wz

        return dphi_dz_interp
    
    def density_CIC(self, x, y, z):
        """
        Interpolation Cloud-In-Cell (CIC) for retrieving density values at arbitrary positions.
        :param x: x-coordinates of the points.
        :param y: y-coordinates of the points.
        :param z: z-coordinates of the points.
        :return: Interpolated density values at the given positions.
        """
        # Convert coordinates to grid indices
        idx = x * self.grid_size - 0.5
        idy = y * self.grid_size - 0.5
        idz = z * self.grid_size - 0.5

        i0 = np.floor(idx).astype(int)
        j0 = np.floor(idy).astype(int)
        k0 = np.floor(idz).astype(int)

        di = idx - i0
        dj = idy - j0
        dk = idz - k0

        # Ensure indices are within grid bounds
        i0 = np.clip(i0, 0, self.grid_size - 2)
        j0 = np.clip(j0, 0, self.grid_size - 2)
        k0 = np.clip(k0, 0, self.grid_size - 2)

        # Perform CIC interpolation
        density_interp = (
            (1 - di) * (1 - dj) * (1 - dk) * self.rho[i0, j0, k0] +
            di * (1 - dj) * (1 - dk) * self.rho[i0 + 1, j0, k0] +
            (1 - di) * dj * (1 - dk) * self.rho[i0, j0 + 1, k0] +
            (1 - di) * (1 - dj) * dk * self.rho[i0, j0, k0 + 1] +
            di * dj * (1 - dk) * self.rho[i0 + 1, j0 + 1, k0] +
            di * (1 - dj) * dk * self.rho[i0 + 1, j0, k0 + 1] +
            (1 - di) * dj * dk * self.rho[i0, j0 + 1, k0 + 1] +
            di * dj * dk * self.rho[i0 + 1, j0 + 1, k0 + 1]
        )

        return density_interp
    
    def get_slice(self, axis='z', quantity = "phi", index=None, value=None):
        """
        Retourne une tranche 2D de la grille.
        
        :param axis: 'x', 'y' ou 'z' indiquant la direction normale à la tranche.
        :param index: indice entier de la tranche (prioritaire si fourni).
        :param value: valeur dans [0,1] à convertir en indice si index n'est pas fourni.
        """
        if index is None:
            if value is None:
                raise ValueError("Fournir un index ou une valeur pour extraire la tranche.")
            index = int(np.floor(value * self.grid_size)) % self.grid_size

        if quantity == "phi":
            quantity = self.phi
        elif quantity == "density":
            quantity = self.rho
        elif quantity == "a":
            quantity = self.a
        elif quantity == "dphidx":
            quantity = self.dphi_dx
        elif quantity == "dphidy":
            quantity = self.dphi_dy
        elif quantity == "dphidz":
            quantity = self.dphi_dz
        else:
            raise ValueError("Quantité inconnue. Choisir 'phi', 'density', 'dphidx' ou un autre gradient.")    
        
        if axis.lower() == 'x':
            return quantity[index, :, :]
        elif axis.lower() == 'y':
            return quantity[:, index, :]
        elif axis.lower() == 'z':
            return quantity[:, :, index]
        else:
            raise ValueError("L'axe doit être 'x', 'y' ou 'z'.")
        
        
    def get_slice_normal(self, normal_vector=None, point_on_plane=None, quantity="phi", resolution=100):
        """
        Retourne une tranche 2D de la grille selon un plan arbitraire défini par un vecteur normal et un point.
        
        :param normal_vector: Vecteur normal au plan (par exemple, [1, 1, 1] pour une diagonale xyz).
        :param point_on_plane: Un point appartenant au plan (par exemple, [0.5, 0.5, 0.5] en coordonnées normalisées).
        :param quantity: La quantité à extraire ('phi', 'density', etc.).
        :param resolution: Résolution de la slice (nombre de points dans chaque direction de la grille 2D).
        :return: Une grille 2D contenant les valeurs interpolées de la quantité demandée.
        """
        if normal_vector is None or point_on_plane is None:
            raise ValueError("Vous devez fournir un vecteur normal et un point sur le plan.")

        # Normaliser le vecteur normal
        normal_vector = np.array(normal_vector, dtype=float)
        normal_vector /= np.linalg.norm(normal_vector)

        # Récupérer la quantité demandée
        if quantity == "phi":
            data = self.phi_CIC
        elif quantity == "density":
            data = self.density_CIC
        elif quantity == "dphidx":
            data = self.dphidx_CIC
        elif quantity == "dphidy":
            data = self.dphidy_CIC
        elif quantity == "dphidz":
            data = self.dphidz_CIC
        else:
            raise ValueError("Quantité inconnue. Choisir 'phi', 'density', 'dphidx', 'dphidy', ou 'dphidz'.")

        # Générer une grille 2D dans le plan
        u = np.array([1, 0, 0]) if abs(normal_vector[0]) < 0.9 else np.array([0, 1, 0])
        v = np.cross(normal_vector, u)
        u = np.cross(v, normal_vector)
        u /= np.linalg.norm(u)
        v /= np.linalg.norm(v)

        # Créer une grille 2D dans le plan
        grid_u = np.linspace(-0.5, 0.5, resolution) * self.physical_size
        grid_v = np.linspace(-0.5, 0.5, resolution) * self.physical_size
        uu, vv = np.meshgrid(grid_u, grid_v)
        plane_points = (
            point_on_plane[0] + uu * u[0] + vv * v[0],
            point_on_plane[1] + uu * u[1] + vv * v[1],
            point_on_plane[2] + uu * u[2] + vv * v[2],
        )

        # Interpoler les valeurs dans le plan
        slice_values = data(plane_points[0], plane_points[1], plane_points[2])

        return slice_values

    def poisson_solver(self):
        """
        Solves the Poisson equation for the grid's density distribution using FFT.
        :return: 3D array of the gravitational potential throughout the grid
        """
        
        nx,ny,nz = self.rho.shape
        dx = self.dx
        dy = dz = dx 
        
        kx = fft.fftfreq(nx,dx) * 2 * np.pi
        ky = fft.fftfreq(ny,dy) * 2 * np.pi
        kz = fft.fftfreq(nz,dz) * 2 * np.pi
        kx,ky,kz = np.meshgrid(kx,ky,kz,indexing="ij")
        
        k_squared = kx**2 + ky**2 + kz**2
        k_squared[0,0,0] = 1
        
        rho_k = fft.fftn(self.rho)
        
        phi_k = - 4*np.pi * cst.G_cosmo * rho_k / k_squared
        
        phi = np.real(fft.ifftn(phi_k))
        
        return phi
            
    def poisson_solver_multigrid(self):
        """
        Solves the Poisson equation using a multigrid solver.
        :return: 3D array of the gravitational potential throughout the grid.
        """
        nx, ny, nz = self.rho.shape
        dx = self.dx
        dx2 = dx**2

        n = nx * ny * nz

        main_diag = -6 * np.ones(n)
        x_diag = np.ones(n - 1)
        y_diag = np.ones(n - nx)
        z_diag = np.ones(n - nx * ny)

        for i in range(1, nx):
            x_diag[i * nx - 1] = 0

        diagonals = [main_diag, x_diag, x_diag, y_diag, y_diag, z_diag, z_diag]
        offsets = [0, -1, 1, -nx, nx, -nx * ny, nx * ny]

        laplacian = diags(diagonals, offsets, shape=(n, n))

        rho_flat = -4 * np.pi * cst.G_cosmo * self.rho.flatten() * dx2

    
        ml = ruge_stuben_solver(laplacian)
        phi_flat = ml.solve(rho_flat, tol=1e-6)

        phi = phi_flat.reshape((nx, ny, nz))

        return -phi

    def compute_gradients_4th(self):
        """
        Compute the spatial derivatives of the potential (phi) on the grid using a fourth-order accurate method.
        Ensures that the dimensions of the derivatives match the dimensions of phi.
        Returns the gradients dphi/dx, dphi/dy, dphi/dz as 3D arrays.
        """
        if self.is_sparse:
            phi = self.phi.todense()
        else:
            phi = self.phi
            
        # Initialize arrays for the derivatives
        dphi_dx = np.zeros_like(phi)
        dphi_dy = np.zeros_like(phi)
        dphi_dz = np.zeros_like(phi)

        # Fourth-order central difference for interior points
        dphi_dx[2:-2, :, :] = (-phi[4:, :, :] + 8 * phi[3:-1, :, :] - 8 * phi[1:-3, :, :] + phi[:-4, :, :]) / (12 * self.dx)
        dphi_dy[:, 2:-2, :] = (-phi[:, 4:, :] + 8 * phi[:, 3:-1, :] - 8 * phi[:, 1:-3, :] + phi[:, :-4, :]) / (12 * self.dx)
        dphi_dz[:, :, 2:-2] = (-phi[:, :, 4:] + 8 * phi[:, :, 3:-1] - 8 * phi[:, :, 1:-3] + phi[:, :, :-4]) / (12 * self.dx)

        # Fourth-order one-sided difference for boundary points
        # Forward difference at the lower boundary
        dphi_dx[0, :, :] = (-25 * phi[0, :, :] + 48 * phi[1, :, :] - 36 * phi[2, :, :] + 16 * phi[3, :, :] - 3 * phi[4, :, :]) / (12 * self.dx)
        dphi_dy[:, 0, :] = (-25 * phi[:, 0, :] + 48 * phi[:, 1, :] - 36 * phi[:, 2, :] + 16 * phi[:, 3, :] - 3 * phi[:, 4, :]) / (12 * self.dx)
        dphi_dz[:, :, 0] = (-25 * phi[:, :, 0] + 48 * phi[:, :, 1] - 36 * phi[:, :, 2] + 16 * phi[:, :, 3] - 3 * phi[:, :, 4]) / (12 * self.dx)

        # Backward difference at the upper boundary
        dphi_dx[-1, :, :] = (25 * phi[-1, :, :] - 48 * phi[-2, :, :] + 36 * phi[-3, :, :] - 16 * phi[-4, :, :] + 3 * phi[-5, :, :]) / (12 * self.dx)
        dphi_dy[:, -1, :] = (25 * phi[:, -1, :] - 48 * phi[:, -2, :] + 36 * phi[:, -3, :] - 16 * phi[:, -4, :] + 3 * phi[:, -5, :]) / (12 * self.dx)
        dphi_dz[:, :, -1] = (25 * phi[:, :, -1] - 48 * phi[:, :, -2] + 36 * phi[:, :, -3] - 16 * phi[:, :, -4] + 3 * phi[:, :, -5]) / (12 * self.dx)

        if self.is_sparse:
            # Convert the dense arrays back to sparse format
            dphi_dx = sp.COO.from_numpy(dphi_dx)
            dphi_dy = sp.COO.from_numpy(dphi_dy)
            dphi_dz = sp.COO.from_numpy(dphi_dz)
            
        self.dphi_dx = dphi_dx
        self.dphi_dy = dphi_dy
        self.dphi_dz = dphi_dz
    
    def compute_gradients(self):
        """
        Compute the spatial derivatives of the potential (phi) on the grid using a second-order accurate method.
        Ensures that the dimensions of the derivatives match the dimensions of phi.
        Returns the gradients dphi/dx, dphi/dy, dphi/dz as 3D arrays.
        """
        if self.is_sparse:
            phi = self.phi.todense()
        else:
            phi = self.phi
            
        # Initialize arrays for the derivatives
        dphi_dx = np.zeros_like(phi)
        dphi_dy = np.zeros_like(phi)
        dphi_dz = np.zeros_like(phi)

        # Second-order central difference for interior points
        dphi_dx[1:-1, :, :] = (phi[2:, :, :] - phi[:-2, :, :]) / (2 * self.dx)
        dphi_dy[:, 1:-1, :] = (phi[:, 2:, :] - phi[:, :-2, :]) / (2 * self.dx)
        dphi_dz[:, :, 1:-1] = (phi[:, :, 2:] - phi[:, :, :-2]) / (2 * self.dx)

        # Second-order one-sided difference for boundary points
        # Forward difference at the lower boundary
        dphi_dx[0, :, :] = (-3 * phi[0, :, :] + 4 * phi[1, :, :] - phi[2, :, :]) / (2 * self.dx)
        dphi_dy[:, 0, :] = (-3 * phi[:, 0, :] + 4 * phi[:, 1, :] - phi[:, 2, :]) / (2 * self.dx)
        dphi_dz[:, :, 0] = (-3 * phi[:, :, 0] + 4 * phi[:, :, 1] - phi[:, :, 2]) / (2 * self.dx)

        # Backward difference at the upper boundary
        dphi_dx[-1, :, :] = (3 * phi[-1, :, :] - 4 * phi[-2, :, :] + phi[-3, :, :]) / (2 * self.dx)
        dphi_dy[:, -1, :] = (3 * phi[:, -1, :] - 4 * phi[:, -2, :] + phi[:, -3, :]) / (2 * self.dx)
        dphi_dz[:, :, -1] = (3 * phi[:, :, -1] - 4 * phi[:, :, -2] + phi[:, :, -3]) / (2 * self.dx)
        
        if self.is_sparse:
            # Convert the dense arrays back to sparse format
            dphi_dx = sp.COO.from_numpy(dphi_dx)
            dphi_dy = sp.COO.from_numpy(dphi_dy)
            dphi_dz = sp.COO.from_numpy(dphi_dz)
            
        self.dphi_dx = dphi_dx
        self.dphi_dy = dphi_dy
        self.dphi_dz = dphi_dz
               
    def compute_gradients_nth_order(self, n):
        """
        Compute the spatial derivatives of the potential (phi) on the grid using an n-th order accurate method.
        Ensures that the dimensions of the derivatives match the dimensions of phi.
        :param n: Order of accuracy (must be an even integer, e.g., 2, 4, 6, etc.).
        """
        if n % 2 != 0 or n < 2:
            raise ValueError("Order of accuracy 'n' must be an even integer (e.g., 2, 4, 6).")

        if self.is_sparse:
            phi = self.phi.todense()
        else:
            phi = self.phi

        # Initialize arrays for the derivatives
        dphi_dx = np.zeros_like(phi)
        dphi_dy = np.zeros_like(phi)
        dphi_dz = np.zeros_like(phi)

        # Generate finite difference coefficients for the n-th order scheme
        def finite_difference_coefficients(order):
            """
            Generate finite difference coefficients for the n-th order central difference scheme.
            :param order: Order of accuracy (must be even).
            :return: Coefficients and corresponding offsets.
            """
            from sympy import symbols, Eq, solve

            h = symbols('h')
            offsets = list(range(-order // 2, order // 2 + 1))
            equations = []

            # Create equations for the Taylor expansion
            for k in range(order + 1):
                equation = sum(offset**k * symbols(f'c{offset}') for offset in offsets)
                if k == 1:  # First derivative
                    equations.append(Eq(equation, 1 if k == 1 else 0))
                else:  # Higher-order terms
                    equations.append(Eq(equation, 0))

            # Solve for the coefficients
            coefficients = solve(equations, [symbols(f'c{offset}') for offset in offsets])
            return [coefficients[symbols(f'c{offset}')] for offset in offsets], offsets

        # Get coefficients and offsets
        coefficients, offsets = finite_difference_coefficients(n)

        # Apply central difference for interior points
        for offset, coeff in zip(offsets, coefficients):
            dphi_dx[abs(offset):-abs(offset) or None, :, :] += coeff * phi[offset:, :, :]
            dphi_dy[:, abs(offset):-abs(offset) or None, :] += coeff * phi[:, offset:, :]
            dphi_dz[:, :, abs(offset):-abs(offset) or None] += coeff * phi[:, :, offset:]

        # Scale by the grid spacing
        dphi_dx /= self.dx
        dphi_dy /= self.dx
        dphi_dz /= self.dx

        # Handle boundary points using one-sided differences
        # Forward difference at the lower boundary
        for i in range(n // 2):
            dphi_dx[i, :, :] = sum(
                coeff * phi[min(i + offset, self.grid_size - 1), :, :]
                for coeff, offset in zip(coefficients, offsets)
            ) / self.dx
            dphi_dy[:, i, :] = sum(
                coeff * phi[:, min(i + offset, self.grid_size - 1), :]
                for coeff, offset in zip(coefficients, offsets)
            ) / self.dx
            dphi_dz[:, :, i] = sum(
                coeff * phi[:, :, min(i + offset, self.grid_size - 1)]
                for coeff, offset in zip(coefficients, offsets)
            ) / self.dx

        # Backward difference at the upper boundary
        for i in range(self.grid_size - n // 2, self.grid_size):
            dphi_dx[i, :, :] = sum(
                coeff * phi[max(i + offset, 0), :, :]
                for coeff, offset in zip(coefficients, offsets)
            ) / self.dx
            dphi_dy[:, i, :] = sum(
                coeff * phi[:, max(i + offset, 0), :]
                for coeff, offset in zip(coefficients, offsets)
            ) / self.dx
            dphi_dz[:, :, i] = sum(
                coeff * phi[:, :, max(i + offset, 0)]
                for coeff, offset in zip(coefficients, offsets)
            ) / self.dx

        if self.is_sparse:
            # Convert the dense arrays back to sparse format
            dphi_dx = sp.COO.from_numpy(dphi_dx)
            dphi_dy = sp.COO.from_numpy(dphi_dy)
            dphi_dz = sp.COO.from_numpy(dphi_dz)

        self.dphi_dx = dphi_dx
        self.dphi_dy = dphi_dy
        self.dphi_dz = dphi_dz

    def save(self, filename):
        """
        Save the grid to a .npz file.
        Handles both dense and sparse arrays.
        :param filename: Output file name.
        """
        if self.is_sparse:
            # Save sparse arrays by storing their components
            np.savez(
                filename,
                phi_data=self.phi.data,
                phi_coords=self.phi.coords,
                phi_shape=self.phi.shape,
                rho_data=self.rho.data,
                rho_coords=self.rho.coords,
                rho_shape=self.rho.shape,
                a=self.a,
                a_p=self.a_p,
                dphi_dx_data=self.dphi_dx.data,
                dphi_dx_coords=self.dphi_dx.coords,
                dphi_dx_shape=self.dphi_dx.shape,
                dphi_dy_data=self.dphi_dy.data,
                dphi_dy_coords=self.dphi_dy.coords,
                dphi_dy_shape=self.dphi_dy.shape,
                dphi_dz_data=self.dphi_dz.data,
                dphi_dz_coords=self.dphi_dz.coords,
                dphi_dz_shape=self.dphi_dz.shape,
                observer_position = self.observer_position, 
                observing_angle = self.observing_angle, 
                aperture_angle = self.aperture_angle,
                points_in_cone=self.points_in_cone,
                cone_mask=self.cone_mask,
                grid_size=self.grid_size,
                is_sparse=self.is_sparse,
            )
        else:
            # Save dense arrays directly
            np.savez(
                filename,
                phi=self.phi,
                rho=self.rho,
                a=self.a,
                a_p=self.a_p,
                dphi_dx=self.dphi_dx,
                dphi_dy=self.dphi_dy,
                dphi_dz=self.dphi_dz,
                points_in_cone=self.points_in_cone,
                cone_mask=self.cone_mask,
                grid_size=self.grid_size,
                is_sparse=self.is_sparse,
            )

   
    @classmethod
    def load_from_file(cls, filename):
        """
        Loads all data from a .npz file and reconstructs the Grid3D object.
        :param filename: Input file name.
        :return: Reconstructed Grid3D object.
        """
        data = np.load(filename, allow_pickle=True)
        grid_size = data['grid_size'].item()
        is_sparse = data['is_sparse'].item()
        

        # Create a new Grid3D object

        if is_sparse:
            # Reconstruct sparse arrays
            grid = cls(grid_size, cone=(data['observer_position'], data['observing_angle'], data['aperture_angle']))
            grid.phi = sp.COO(data['phi_coords'], data['phi_data'], shape=data['phi_shape'])
            grid.rho = sp.COO(data['rho_coords'], data['rho_data'], shape=data['rho_shape'])
            grid.a = data['a']
            grid.a_p = data['a_p'] 
            grid.dphi_dx = sp.COO(data['dphi_dx_coords'], data['dphi_dx_data'], shape=data['dphi_dx_shape'])
            grid.dphi_dy = sp.COO(data['dphi_dy_coords'], data['dphi_dy_data'], shape=data['dphi_dy_shape'])
            grid.dphi_dz = sp.COO(data['dphi_dz_coords'], data['dphi_dz_data'], shape=data['dphi_dz_shape'])

            # Load additional metadata
            grid.observer_position = data['observer_position']
            grid.observing_angle = data['observing_angle']
            grid.aperture_angle = data['aperture_angle']
            grid.points_in_cone = data['points_in_cone']
            grid.cone_mask = data['cone_mask']
            grid.is_sparse = True
            
            
        else:
            grid = cls(grid_size)
            # Reconstruct dense arrays
            grid.phi = data['phi']
            grid.rho = data['rho']
            grid.a = data['a']
            grid.a_p = data['a_p']
            grid.dphi_dx = data['dphi_dx']
            grid.dphi_dy = data['dphi_dy']
            grid.dphi_dz = data['dphi_dz']
            
            grid.is_sparse = False

        return grid
    
def load_grid(filepath, N, dtype=np.float32):
    """
    Charge un fichier .dat contenant une grille 3D de potentiel ou densité.
    
    Params:
    - filepath: chemin vers le fichier .dat
    - N: taille de la grille (N x N x N)
    - dtype: type des données (souvent float32)
    
    Returns:
    - phi: tableau 3D de shape (N, N, N)
    """
    data = np.fromfile(filepath, dtype=dtype)
    assert data.size == N**3, f"Fichier {filepath} invalide pour une grille {N}^3"
    return data.reshape((N, N, N))


def H_z(z, H0, Omega_m, Omega_r=0, Omega_L=None):
    """
    Hubble parameter H(z) en s^-1
    """
    if Omega_L is None:
        Omega_L = 1.0 - Omega_m - Omega_r
    H0_SI = (H0 * u.km / u.s / u.Mpc).to(1 / u.s).value  # H0 en s^-1
    Hz = H0_SI * np.sqrt(Omega_r * (1 + z)**4 + Omega_m * (1 + z)**3 + Omega_L)
    return Hz

def conformal_time(z, H0=70, Omega_m=0.3, Omega_r=0.0, Omega_L=None):
    """
    Calcule le temps conforme η(z) = ∫_z^∞ c dz'/H(z')
    Résultat en secondes.
    """
    c = 299792458 * u.m / u.s  # vitesse de la lumière en m/s
    integrand = lambda zp: c.value / H_z(zp, H0, Omega_m, Omega_r, Omega_L)
    z_max = 1e5  # approximation du Big Bang
    eta_sec, _ = quad(integrand, z, z_max, limit=1000)
    return eta_sec * u.m  # temps conforme en metres

def conformal_time_in_Gyr(z, **kwargs):
    c = 299792458 * u.m / u.s  # vitesse de la lumière en m/s
    c = c.to(u.Mpc / u.Gyr)  # conversion en Mpc/Gyr
    return (conformal_time(z, **kwargs).to(u.Mpc) / c).to(u.Gyr)  # temps conforme en Gyr

def build_grid4d_from_snapshots(snapshot_redshifts, grid_dir, N, boxsize):
    
    ### RayGal cosmology parameters ###
    h = 0.72
    Omega_m = 0.25733
    Omega_b = 0.043557099
    Omega_r = 0.000080763
    Omega_k = 0.0
    Omega_l = 0.742589237
    
    # 1. Convertir z → η
    eta_vals = []
    grid3d_list = []

    # 2. Charger les grilles
    for fname, z in sorted(snapshot_redshifts.items(), key=lambda x: x[1]):
        eta = conformal_time_in_Gyr(z, H0=100 * h, Omega_m=Omega_m, Omega_r=Omega_r, Omega_L=Omega_l).value
        eta_vals.append(eta)

        path = f"{grid_dir}/{fname.split('/')[-1]}"  # ou simplement fname si le chemin est complet
        phi = load_grid(path, N)

        grid = Grid3D(grid_size = N,physical_size= 2625) #Physical size in Mpc/h
        grid.set_phi(phi)
        grid.compute_gradients()
        grid3d_list.append(grid)

    return Grid4D(eta_vals, grid3d_list)