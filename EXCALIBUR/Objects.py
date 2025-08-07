import numpy as np
import matplotlib.pyplot as plt
from Constants import * 

class spherical_mass:
    def __init__(self, mass, radius, concentration=None, center=np.array([0.5, 0.5, 0.5]), density_type='uniform'):
        """
        Initialise une masse sphérique uniforme ou NFW.
        """
        self.G = G_cosmo
        self.mass = mass
        self.radius = radius
        self.center = center
        self.x0, self.y0, self.z0 = self.center
        self.density_type = density_type

        if density_type == 'nfw':
            if concentration is None:
                raise ValueError("Il faut fournir une concentration pour un profil NFW.")
            self.concentration = concentration
            self.Rs = self.radius / self.concentration
            self.rho0 = self.compute_rho0_nfw()

    def scale_center(self, center):
        """
        Updates the center of the spherical mass, scaling it to the grid's physical size.
        """
        self.center = np.array(center)
        self.x0, self.y0, self.z0 = self.center
        
    def compute_rho0_nfw(self):
        c = self.concentration
        Rs = self.Rs
        factor = np.log(1 + c) - c / (1 + c)
        rho0 = self.mass / (4 * np.pi * Rs**3 * factor)
        return rho0

    def contains(self, x, y, z):
        distance_squared = (x - self.x0)**2 + (y - self.y0)**2 + (z - self.z0)**2
        return distance_squared <= self.radius**2

    def density(self, x, y, z):
        if self.density_type == 'uniform':
            return self.uniform_density(x, y, z)
        elif self.density_type == 'nfw':
            return self.nfw_density(x, y, z)
        else:
            raise ValueError("Type de densité inconnu : {}".format(self.density_type))

    def uniform_density(self, x, y, z):
        distance_squared = (x - self.x0)**2 + (y - self.y0)**2 + (z - self.z0)**2
        rho_uniforme = self.mass / (4/3 * np.pi * self.radius**3)
        return np.where(distance_squared <= self.radius**2, rho_uniforme, 0.0)

    def nfw_density(self, x, y, z):
        r = np.sqrt((x - self.x0)**2 + (y - self.y0)**2 + (z - self.z0)**2)
        r = np.where(r == 0, 1e-10, r)
        return self.rho0 / ((r / self.Rs) * (1 + r / self.Rs)**2)

    def potential(self, x, y, z):
        r = np.sqrt((x - self.x0)**2 + (y - self.y0)**2 + (z - self.z0)**2)
        r = np.where(r == 0, 1e-10, r)

        if self.density_type == 'uniform':
            potential = np.empty_like(r)
            inside = r < self.radius
            potential[inside] = -self.G * self.mass * (3 * self.radius**2 - r[inside]**2) / (2 * self.radius**3)
            potential[~inside] = -self.G * self.mass / r[~inside]
            return potential

        elif self.density_type == 'nfw':
            xrel = r / self.Rs
            factor = np.log(1 + xrel) / xrel
            return -4 * np.pi * self.G * self.rho0 * self.Rs**2 * factor

    def mass_enclosed(self, x, y, z):
        """
        Calcule la masse contenue jusqu'à r(x, y, z).
        """
        r = np.sqrt((x - self.x0)**2 + (y - self.y0)**2 + (z - self.z0)**2)

        if self.density_type == 'uniform':
            mass_r = np.empty_like(r)
            inside = r <= self.radius
            mass_r[inside] = self.mass * (r[inside] / self.radius)**3
            mass_r[~inside] = self.mass
            return mass_r

        elif self.density_type == 'nfw':
            xrel = r / self.Rs
            factor = np.log(1 + xrel) - xrel / (1 + xrel)
            return 4 * np.pi * self.rho0 * self.Rs**3 * factor

    def plot_profiles(self, rmin=1e-3, rmax=None, log=True, N=500):
        """
        Trace les profils radiaux de densité et de potentiel.
        """
        if rmax is None:
            rmax = 2 * self.radius  # par défaut, on va jusqu’à 2 * r200

        r = np.logspace(np.log10(rmin), np.log10(rmax), N) if log else np.linspace(rmin, rmax, N)

        x = r + self.x0  # on sature autour de l’axe x
        y = np.full_like(r, self.y0)
        z = np.full_like(r, self.z0)

        rho = self.density(x, y, z)
        phi = self.potential(x, y, z)

        plt.figure(figsize=(10, 4.5))

        plt.subplot(1, 2, 1)
        plt.plot(r, rho)
        plt.xscale('log' if log else 'linear')
        plt.yscale('log')
        plt.xlabel("r")
        plt.ylabel("Densité ρ(r)")
        plt.title(f"Profil de densité ({self.density_type})")

        plt.subplot(1, 2, 2)
        plt.plot(r, phi)
        plt.xscale('log' if log else 'linear')
        plt.xlabel("r")
        plt.ylabel("Potentiel Φ(r)")
        plt.title(f"Potentiel gravitationnel ({self.density_type})")

        plt.tight_layout()
        plt.show()


class ellipsoidal_mass:
    def __init__(self, mass, semi_major_axis, semi_minor_axis, center=(0.5, 0.5, 0.5), density_type='uniform'):
        """
        Initialise une ellipsoïde de masse avec des axes semi-majeurs et semi-mineurs donnés.
        :param mass: Masse de l'ellipsoïde.
        :param semi_major_axis: Axe semi-majeur de l'ellipsoïde.
        :param semi_minor_axis: Axe semi-mineur de l'ellipsoïde.
        """
        self.G = 6.67430e-11 #m^3 kg^-1 s^-2
        #convert G to Mpc^3 Msun^-1 Gyr^-2
        self.G = G_cosmo
        self.mass = mass
        self.semi_major_axis = semi_major_axis
        self.semi_minor_axis = semi_minor_axis
        self.center = np.array(center)  # Centre de l'ellipsoïde
        self.x0 = center[0]  # Coordonnée x du centre
        self.y0 = center[1]  # Coordonnée y du centre
        self.z0 = center[2]  # Coordonnée z du centre
        self.density_type = density_type  # Type de densité ('uniform' ou 'test')
        
    def contains(self, x, y, z):
        """
        Vérifie si le point (x, y, z) est à l'intérieur de l'ellipsoïde.
        :return: True si le point est à l'intérieur, False sinon.
        """
        distance_squared = ((x - self.x0) / self.semi_major_axis)**2 + ((y - self.y0) / self.semi_minor_axis)**2 + ((z - self.z0) / self.semi_minor_axis)**2
        return distance_squared <= 1
    
    def density(self, x, y, z):
        """
        Calcule la densité à un point donné (x, y, z).
        :return: Densité à ce point.
        """
        if self.density_type == 'uniform':
            return self.uniform_density(x, y, z)
        elif self.density_type == 'test':
            return self.test_density(x, y, z)
        else:
            raise ValueError("Unknown density type")
        
    def uniform_density(self, x, y, z):
        """
        Calcule la densité à un point donné (x, y, z).
        :return: Densité à ce point.
        """
        distance_squared = ((x - self.x0) / self.semi_major_axis)**2 + ((y - self.y0) / self.semi_minor_axis)**2 + ((z - self.z0) / self.semi_minor_axis)**2
        return np.where(distance_squared <= 1, self.mass / (4/3 * np.pi * self.semi_major_axis * self.semi_minor_axis**2), 0.0)
    
