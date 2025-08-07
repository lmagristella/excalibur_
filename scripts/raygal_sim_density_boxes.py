import numpy as np
import os
from glob import glob
from tqdm import tqdm  # progress bar

# === Paramètres ===
snapshot_dirs = [
    "rhogrid_00008", "rhogrid_00010", "rhogrid_00013", "rhogrid_00019", "rhogrid_00027",
    "rhogrid_00032", "rhogrid_00035", "rhogrid_00041", "rhogrid_00047", "rhogrid_00052"
]
base_path = "raygal_sim"         # dossier contenant les rhogrid_XXXXX
output_dir = os.path.join(base_path, "density")  # dossier de sortie
os.makedirs(output_dir, exist_ok=True)

# === Lecture et reconstruction ===
for snapshot in snapshot_dirs:
    snapshot_path = os.path.join(base_path, snapshot)
    slice_files = sorted(glob(os.path.join(snapshot_path, "rhogrid_*.dat")))

    slices = []
    for file in tqdm(slice_files, desc=f"Traitement {snapshot}"):
        with open(file, "rb") as f:
            _ = np.fromfile(f, dtype=np.int32, count=3)  # skip header
            data = np.fromfile(f, dtype=np.float32)

            if len(data) < 512 * 512:
                print(f"⚠️ Fichier {file} tronqué (taille {len(data)}), ignoré.")
                continue

            slice_2d = data[:512 * 512].reshape((512, 512), order='F')  # Fortran-order
            slices.append(slice_2d[:, :, np.newaxis])  # ajouter une dimension Z

    if len(slices) != 512:
        print(f"❌ Snapshot {snapshot} incomplet : {len(slices)} slices trouvées.")
        continue

    cube = np.concatenate(slices, axis=2)  # shape (512, 512, 512)

    # Sauvegarde en binaire brut
    output_path = os.path.join(output_dir, f"density_{snapshot}.dat")
    cube.astype(np.float32).T.tofile(output_path)  # .T pour Fortran-order stockage

    print(f"✅ Cube {snapshot} sauvegardé : {output_path} — shape {cube.shape}")
