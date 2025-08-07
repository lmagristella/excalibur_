import numpy as np
from numba import jit,njit
import astropy.cosmology as apcy
from .Constants import * 

## Chosen unit system
# length unit: Mpc
# time unit: Gyr
# mass unit: solar mass


class PhotonStep:
    def __init__(self, lam, t, x, y, z, vt, vx, vy, vz, a, rho, phi, dphidt, dphidx, dphidy, dphidz, v, redshift):
        ### Integration data, lam: lambda, (t,x,y,z) the space-time 4-vector, (vt,vx,vy,vz) the velocity 4-vector
        self.lam = lam
        self.t = t
        self.x = x
        self.y = y
        self.z = z
        self.vt = vt
        self.vx = vx
        self.vy = vy
        self.vz = vz
        ### Local values for the given photon step, a: scale factor at photon step, rho: local density at photon spacetime position, 
        # phi: local gravitational potential at photon spacetime position, (dphidt,dphidx,dphidy,dphidz) local 4-gradient for the gravitational potential
        # v: local speed field value, redshift: self explanatory, photon redshift at given cosmological step. 
        self.a = a
        self.rho = rho
        self.phi = phi
        self.dphidt = dphidt
        self.dphidx = dphidx
        self.dphidy = dphidy
        self.dphidz = dphidz
        self.v = v
        self.redshift = redshift 

    def position(self):
        return np.array([self.x, self.y, self.z])

    def velocity(self):
        return np.array([self.vx, self.vy, self.vz])

    def state_vector(self):
        return np.array([self.t, self.x, self.y, self.z, self.vt, self.vx, self.vy, self.vz])

class PhotonTrajectory:
    def __init__(self):
        self.steps = []

    def add_step(self, step: PhotonStep):
        self.steps.append(step)

    def last_step(self):
        return self.steps[-1] if self.steps else None

    def get_all_states(self):
        return np.array([step.state_vector() for step in self.steps])


class GeodesicIntegrator:
    def __init__(self, grid, f_rhs):
        self.grid = grid
        self.f_rhs = f_rhs  # Ex: f_curved_spacetime

    def compute_quantities(self, state_vector):
        eta = state_vector[0]
        pos = state_vector[1:4]
        a = self.grid.interpolate_scalar(eta, pos, field_name="a")
        a_p = self.grid.interpolate_scalar(eta, pos, field_name="a_p")
        phi = self.grid.interpolate_scalar(eta, pos, field_name="phi")
        dphidx, dphidy, dphidz = self.grid.interpolate_gradient(eta, pos, field_name="phi")
        dphideta = self.grid.dphi_deta(eta, pos, delta_eta = None)
        return a, a_p, phi, dphideta, dphidx, dphidy, dphidz

    def get_rhs(self, t, state_vector, lam):
        a, a_p, phi, dphideta, dphidx, dphidy, dphidz = self.compute_quantities(state_vector)
        quantities = (a_p, a, phi, dphideta, dphidx, dphidy, dphidz)
        return self.f_rhs(t, state_vector, quantities, lam)

    def rk4_step(f, y, t, dlambda, quantities):
        
        k1 = f(t, y, quantities, dlambda)
        k2 = f(t + dlambda / 2, y + dlambda / 2 * k1, quantities, dlambda)
        k3 = f(t + dlambda / 2, y + dlambda / 2 * k2, quantities, dlambda)
        k4 = f(t + dlambda, y + dlambda * k3, quantities, dlambda)
        
        y_new = y + dlambda / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return y_new

    def integrate(self, initial_state, dlambda, eta0, eta1):
        eta = eta0
        state_vector = initial_state
        trajectory = PhotonTrajectory()
        while eta > eta1:
            state_vector[0] = eta
            trajectory.add_step(PhotonStep(*state_vector, *self.compute_quantities(state_vector)))
            

    def f_ds2_0(t, y, quantities, dlambda):
        """
        Compute the derivatives for the system of equations.
        :param t: Current time (not used in this case).
        :param y: Current state vector [eta, x, y, z, deta/dlambda, dx/dlambda, dy/dlambda, dz/dlambda].
        :param quantities: Additional quantities needed for the computation [c, a_p, a, phi, dphidx, dphidy, dphidz].
        :param dlambda: Time step (not used in this case).
        :return: Derivatives of the state vector.
        :rtype: np.ndarray
        """
        a_p, a, phi, dphidx, dphidy, dphidz = quantities
        dphidt = 0
        
        dydlambda = np.zeros_like(y)
        dphidlambda = (dphidt*y[4] + dphidx*y[5] + dphidy*y[6] + dphidz*y[7])
        
        dydlambda[0] = y[4]
        dydlambda[1] = y[5]
        dydlambda[2] = y[6]
        dydlambda[3] = y[7]
        dydlambda[4] = -2*a_p/a * y[4] * y[4] - 2/c_cosmo**2 * y[4] * (dphidx*y[5] + dphidy*y[6] + dphidz*y[7])
        dydlambda[5] = -2*a_p/a * y[4] * y[5] + 2/c_cosmo**2 * y[5] * dphidlambda - 2 * dphidx * y[4]**2
        dydlambda[6] = -2*a_p/a * y[4] * y[6] + 2/c_cosmo**2 * y[6] * dphidlambda - 2 * dphidy * y[4]**2
        dydlambda[7] = -2*a_p/a * y[4] * y[7] + 2/c_cosmo**2 * y[7] * dphidlambda - 2 * dphidz * y[4]**2
        
        return dydlambda

    #@njit
    def f_curved_spacetime(t, y0, quantities, dlambda):
        """
        Compute the derivative of the state vector y, for a photon moving in a curved perturbed FLRW spacetime
        :param t: Current time.
        :param y: Current state vector [eta, x, y, z, deta/dlambda, dx/dlambda, dy/dlambda, dz/dlambda].
        :param quantities: Physical quantities needed for the computation [c, a_p, a, phi, dphidx, dphidy, dphidz].
        :param dlambda: Time step (not used in this case).
        :return: Derivatives of the state vector.
        :rtype: np.ndarray
        """
        a_p, a, phi, dphidx, dphidy, dphidz = quantities
        
        t,x,y,z,dtdl,dxdl,dydl,dzdl = y0
        r_squared = x**2 + y**2 + z**2
        v_squared = dxdl**2 + dydl**2 + dzdl**2
        
        k = 0
        
        dphidt = 0
        dphidlambda = dphidx*dxdl + dphidy*dydl + dphidz*dzdl

        psi = phi
        dpsidt = dphidt
        dpsidx, dpsidy, dpsidz = (dphidx, dphidy, dphidz)

        dydlambda = np.zeros_like(y0)
        
        dydlambda[0] = dtdl
        dydlambda[1] = dxdl
        dydlambda[2] = dydl
        dydlambda[3] = dzdl
        dydlambda[4] = -1/(c_cosmo**4 * (k*r_squared + 4)**2)*(16 * a * a_p * v_squared * (c_cosmo**2 - 2*phi - 2*psi) - 16*a**2 * v_squared * dpsidt + c_cosmo**2 * dtdl * (k*r_squared + 4)**2 * (dtdl*dphidt + 2 * dphidlambda) )
        dydlambda[5] = -((k*r_squared/4 + 1)*dtdl/a)**2 * dphidx - 2*a_p/a * dtdl * dxdl - 1/c_cosmo**2 * (-2*dxdl*(dtdl*dpsidt + dydl*dpsidy + dzdl*dpsidz) + (-dxdl**2 + dydl**2 + dzdl**2) * (dpsidx + 2*k*x/(k*r_squared + 4)))
        dydlambda[6] = -((k*r_squared/4 + 1)*dtdl/a)**2 * dphidy - 2*a_p/a * dtdl * dydl - 1/c_cosmo**2 * (-2*dydl*(dtdl*dpsidt + dxdl*dpsidy + dzdl*dpsidz) + ( dxdl**2 - dydl**2 + dzdl**2) * (dpsidy + 2*k*y/(k*r_squared + 4)))
        dydlambda[7] = -((k*r_squared/4 + 1)*dtdl/a)**2 * dphidz - 2*a_p/a * dtdl * dzdl - 1/c_cosmo**2 * (-2*dzdl*(dtdl*dpsidt + dydl*dpsidy + dxdl*dpsidz) + ( dxdl**2 + dydl**2 - dzdl**2) * (dpsidz + 2*k*z/(k*r_squared + 4)))
        
        return dydlambda
        
    def f_flat_spacetime_conformaltime(lam, y0, quantities, dlambda):
        """
        Compute the derivative of the state vector y, for a photon moving in a flat perturbed FLRW spacetime, in conformal coordinates.
        :param lam: Current conformal time.
        :param y0: Current state vector [eta, x, y, z, deta/dlambda, dx/dlambda, dy/dlambda, dz/dlambda].
        :param quantities: Physical quantities needed for the computation [a_prime, a, phi, dphidx, dphidy, dphidz, dphideta].
        :param dlambda: Time step (not used in this case).
        :return: Derivatives of the state vector.
        :rtype: np.ndarray
        """
        a_prime, a, phi, dphidx, dphidy, dphidz, dphideta = quantities
        
        eta,x,y,z,detadl,dxdl,dydl,dzdl = y0
        #r_squared = x**2 + y**2 + z**2
        v_squared = dxdl**2 + dydl**2 + dzdl**2
        
        #k = 0
        
        dphidlambda = dphidx*dxdl + dphidy*dydl + dphidz*dzdl

        psi = phi
        dpsideta, dpsidx, dpsidy, dpsidz = (dphideta, dphidx, dphidy, dphidz)
        
        
        dydlambda = np.zeros_like(y0)
        
        dydlambda[0] = detadl
        dydlambda[1] = dxdl
        dydlambda[2] = dydl
        dydlambda[3] = dzdl
        dydlambda[4] = -(a_prime/a + dphideta/c_cosmo**2) * detadl**2 - 2/c_cosmo**2 * detadl * dphidlambda - (a_prime/a/c_cosmo**2 - 2*a_prime/a/c_cosmo**4 * (phi + psi) - dpsideta/c_cosmo**4) * v_squared
        dydlambda[5] = - dphidx * detadl ** 2 - 2 * (a_prime/a - dpsideta/c_cosmo**2) * detadl * dxdl + 2/c_cosmo**2 * dxdl * (dpsidy * dydl + dpsidz * dzdl) + dpsidx/c_cosmo**2 * (2*dxdl**2 - v_squared)
        dydlambda[6] = - dphidy * detadl ** 2 - 2 * (a_prime/a - dpsideta/c_cosmo**2) * detadl * dydl + 2/c_cosmo**2 * dydl * (dpsidx * dydl + dpsidz * dzdl) + dpsidy/c_cosmo**2 * (2*dydl**2 - v_squared)
        dydlambda[7] = - dphidz * detadl ** 2 - 2 * (a_prime/a - dpsideta/c_cosmo**2) * detadl * dzdl + 2/c_cosmo**2 * dzdl * (dpsidy * dydl + dpsidx * dzdl) + dpsidy/c_cosmo**2 * (2*dzdl**2 - v_squared)
        return dydlambda

def integrate_system(y0, f, integrator, dlambda, t0, t1, grid, sphere_grid_ratio=1.0):
    t = t0
    y = y0
    results = []
    obs_pos = y[1:4]
    R = sphere_grid_ratio*np.linalg.norm(np.array([1, 1, 1]) * grid.physical_size)
    
    if integrator == "rk4":
        integrator_func = rk4_step
    else:
        raise ValueError("Unknown integrator: {}".format(integrator))
    
    while t > t1: 
        k = 0 # flat spacetime
        # y[4] = -1 # Constant time speed component in a static Universe, see below for general form
        
        y[4] = - grid.a/(c_cosmo*(1 + k*(y[1]**2 + y[2]**2 + y[3]**2 )/4))  * np.sqrt(y[5]**2 + y[6]**2 + y[7]**2) # Normalizing time speed component for photons
    
        results.append(y)
        
        a_p =  grid.a_p
        a =  grid.a
        physical_coordinates = y[1:4]
        
        if np.linalg.norm(physical_coordinates - obs_pos) > R:
            print("Photon left the sphere at time:", t)

            # Perform linear interpolation to find the exact crossing point
            y_prev = results[-2]  # Previous state
            t_prev = y_prev[0]
            pos_prev = y_prev[1:4]

            # Compute the interpolation factor
            direction = physical_coordinates - pos_prev
            norm_prev = np.linalg.norm(pos_prev - obs_pos)
            norm_curr = np.linalg.norm(physical_coordinates - obs_pos)
            alpha = (R - norm_prev) / (norm_curr - norm_prev)

            # Interpolate the position and time
            y_interp = y_prev.copy()
            y_interp[1:4] = pos_prev + alpha * direction
            y_interp[0] = t_prev + alpha * (t - t_prev)

            # Replace the last state with the interpolated state
            results[-1] = y_interp
            break
        
        phi = grid.get_phi(*physical_coordinates)
        dphidx, dphidy, dphidz = grid.grad_phi(*physical_coordinates, method="CIC")
        
        quantities = (a_p, a, phi, dphidx, dphidy, dphidz)
        
        y = integrator_func(f, y, t, dlambda, quantities)
        t += dlambda
        y[0] = t
        
        grid.update_grid_cosmology(dlambda)
        grid.scale_grid_to_cosmology()
    
    #grid.a = 1.0
    #grid.a_p = 0
    return np.array(results)

    

def generate_speed_in_cone(num_samples, c, cone_orientation, aperture_angle):
    """
    Generate random speed components within a cone.
    
    :param num_samples: Number of random speed vectors to generate.
    :param c: Speed of light (or maximum speed).
    :param cone_orientation: Tuple (theta, phi) defining the cone's orientation in radians.
    :param aperture_angle: Opening angle of the cone in radians.
    :return: Array of shape (num_samples, 3) containing the speed components (vx, vy, vz).
    """
    # Unpack cone orientation
    phi_cone, theta_cone = cone_orientation

    # Step 1: Generate random directions within the cone
    theta = theta = np.arccos(1 - np.random.uniform(0, 1, num_samples) * (1 - np.cos(aperture_angle)))
    phi = np.random.uniform(0, 2 * np.pi, num_samples)  # Azimuthal angle

    # Convert spherical coordinates to Cartesian coordinates (cone aligned with z-axis)
    vx = np.sin(theta) * np.cos(phi)
    vy = np.sin(theta) * np.sin(phi)
    vz = np.cos(theta)

    # Step 2: Rotate the cone to align with the desired orientation
    # Rotation matrix to align z-axis with (theta_cone, phi_cone)
    sin_theta_cone = np.sin(theta_cone)
    cos_theta_cone = np.cos(theta_cone)
    sin_phi_cone = np.sin(phi_cone)
    cos_phi_cone = np.cos(phi_cone)

    rotation_matrix = np.array([
        [cos_theta_cone * cos_phi_cone, -sin_phi_cone, sin_theta_cone * cos_phi_cone],
        [cos_theta_cone * sin_phi_cone, cos_phi_cone, sin_theta_cone * sin_phi_cone],
        [-sin_theta_cone, 0, cos_theta_cone]
    ])

    # Apply the rotation
    speeds = np.vstack((vx, vy, vz))  # Shape (3, num_samples)
    rotated_speeds = rotation_matrix @ speeds  # Shape (3, num_samples)

    # Step 3: Scale the vectors to satisfy vx^2 + vy^2 + vz^2 = c^2
    rotated_speeds = rotated_speeds.T  # Shape (num_samples, 3)
    norms = np.linalg.norm(rotated_speeds, axis=1)  # Compute the norm of each vector
    scaled_speeds = (rotated_speeds.T * (c / norms)).T  # Scale each vector to have magnitude c

    return scaled_speeds

