import os
import pickle
import re
import numpy as np
import matplotlib.pyplot as plt
from EXCALIBUR.Constants import c_cosmo
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import curve_fit

def power_law(x, a, b):
    return a * x**b

def extract_observer_position(fname):
    match = re.search(r'_x([-\d.]+)_y([-\d.]+)_z([-\d.]+)', fname)
    if match:
        x = float(match.group(1))
        y = float(match.group(2))
        z = float(match.group(3))
        return x, y, z
    return None

def compute_max_delay(filename, c_cosmo):
    with open(filename, "rb") as f:
        photons = pickle.load(f)
    delays = []
    R = 1.0 * np.linalg.norm([1, 1, 1]) * 1000  # Mpc
    R = 1000 #Mpc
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

    positions = []
    delays = []

    for file in os.listdir(data_folder):
        if file.endswith(".pkl") and "raygal" in file:
            pos = extract_observer_position(file)
            if pos:
                max_delay = compute_max_delay(os.path.join(data_folder, file), c_cosmo)
                positions.append(pos)
                delays.append(max_delay)

    positions = np.array(positions)
    delays = np.array(delays)

    # Statistiques
    mean_delay = np.mean(delays)
    std_delay = np.std(delays)

    print(f"Moyenne des retards : {mean_delay:.3f} jours")
    print(f"Écart-type (variance cosmique estimée) : {std_delay:.3f} jours")

    # Optionnel : affichage 3D
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(positions[:,0], positions[:,1], positions[:,2], c=delays, cmap='viridis')
    plt.colorbar(sc, label='Max delay (jours)')
    ax.set_title("Retards selon la position de l'observateur")
    plt.show()    
        
if __name__ == "__main__":
    main()
