from EXCALIBUR.Constants import *
from EXCALIBUR.Integrator_New import *
from EXCALIBUR.Grid import *
from density_units import SNAPSHOT_REDSHIFTS
import numpy as np

print(SNAPSHOT_REDSHIFTS)

temp_snapshots = dict(sorted(SNAPSHOT_REDSHIFTS.items(), key=lambda item: item[1])[:2])
print(temp_snapshots)
grid4D = build_grid4d_from_snapshots(temp_snapshots, "raygal_sim/density", 512, 1000)

print(grid4D.eta_vals)