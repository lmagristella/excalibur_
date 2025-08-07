import os
import pickle
import re
import numpy as np
import matplotlib.pyplot as plt
from EXCALIBUR.Constants import c_cosmo
from scipy.optimize import curve_fit

def power_law(x, a, b):
    return a * x**b

def extract_mass_from_filename(fname):
    """
    Extracts the mass from the filename in the formats:
    - '16msun' for 10**16 Msun
    - '5-16msun' for 5 * 10**16 Msun
    """
    match = re.search(r'(\d+)(?:-(\d+))?msun', fname)
    if match:
        if match.group(2):  # Format: '5-16msun'
            base = int(match.group(1))
            exponent = int(match.group(2))
            return base * (10 ** exponent)
        else:  # Format: '16msun'
            exponent = int(match.group(1))
            return 10 ** exponent
    return None

def compute_max_delay(filename, c_cosmo):
    with open(filename, "rb") as f:
        photons = pickle.load(f)
    delays = []
    R = 1.0 * np.linalg.norm([1, 1, 1]) * 1000  # Mpc
    for traj in photons:
        traj = np.array(traj)
        seg = np.sqrt(np.sum(np.diff(traj[:,1:4], axis=0)**2, axis=1))
        total = np.sum(seg)
        delay = (total-R) / c_cosmo #Gyr
        delays.append(delay)  
    max_delay = np.max(delays) * 1e9 * 365.25  # Convert to days
    return max_delay

def main():
    data_folder = "raygal_trajectories/"  
    results = []

    for file in os.listdir(data_folder):
        if file.endswith(".pkl") and "raygal" in file:
            mass = extract_mass_from_filename(file)
            print(mass)
            if mass:
                max_delay = compute_max_delay(os.path.join(data_folder, file), c_cosmo)
                print(f"Max delay for {mass:00e}: {max_delay} Gyr")
                results.append((mass, max_delay))

    results = sorted(results)
    masses, delays = zip(*results)

    # Filter data for masses above 4 * 10**12
    filtered_masses = np.array(masses)[np.array(masses) > 4 * 10**12]
    filtered_delays = np.array(delays)[np.array(masses) > 4 * 10**12]

    # Perform the fit in log-log space
    log_masses = np.log10(filtered_masses)
    log_delays = np.log10(filtered_delays)

    # Fit a linear model to the log-log data
    def linear_model(x, a, b):
        return a + b * x

    popt, pcov = curve_fit(linear_model, log_masses, log_delays, maxfev=10000)
    log_a, b = popt  # Extract fitted parameters
    a = 10**log_a    # Convert log(a) back to a

    # Plot the data and the power-law fit
    plt.plot(masses, delays, marker='o', label="Data")
    #plt.plot(filtered_masses,power_law(filtered_masses, a, b),label=f"Fit: y = {a:.2e} * x^{b:.2f}",linestyle="--",color="red")
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel("Lens Mass (Msun)")
    plt.ylabel("Max photon delay (days)")
    plt.title("Max delay vs lens mass ")
    plt.legend()
    plt.grid()
    plt.show()
    
        
if __name__ == "__main__":
    main()
