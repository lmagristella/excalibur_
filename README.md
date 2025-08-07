# EXCALIBUR

**EXCALIBUR** (EXact CAlculation of LIght Bending Using Relativity) is a toolkit developed in C++ (with a Python prototype) to simulate the deflection of null geodesics in an inhomogeneous universe. Its primary goal is to study gravitational lensing effects and estimate the mass and shape of cosmic structures such as galaxy clusters.

## Objectives

- Simulate photon trajectories in a perturbed spacetime defined by an arbitrary mass distribution.
- Analyze the deformation of light bundles and extract gravitational lensing statistics.
- Invert lensing statistics to reconstruct halo properties (mass, ellipticity, orientation, etc.).
- Ultimately integrate machine learning tools to perform inference directly on observational data.

## Scientific Context

This project aims and hopes to contribute to cosmology by improving our understanding of the dark sector of the universe through weak and strong gravitational lensing. By tracing null geodesics through realistic mass fields, EXCALIBUR connects halo properties to observable image distortions.

## Features

- Integration of null geodesics in arbitrary 3D (4D in the works) mass distributions.
- Support for time-dependent scale factors and gravitational potentials.
- Computation of the deformation matrix (Jacobi matrix) of light bundles.
- Support for various mass profiles: NFW, ellipsoidal, and custom-defined.
- Generation of lensing maps: convergence, shear (and maybe flexion at some point in time).
- Data export and 2D/3D visualization tools.

## Dependencies

### Python

- Python 3.10+
- `numpy`, `matplotlib`, `scipy`, `sparse` (if you make use of sparse arrays)

### C++ (yet to come)

## Installation

Clone the repository and run the code:

```bash
git clone https://github.com/your-username/EXCALIBUR.git
```

And to run a given python file:
```
cd python_prototype
python3 run_example.py

```


## Scripts

If you delve into the /scripts/ folder a bit, you will notice a ton of different python files, some of them are interesting, some are not (at least not for you!). I will sort and annotate them at some point, as well as take away the uninteresting ones.
  
## Future Work:
- Full perturbed FLRW metric support, in terms of redshift analysis at least.
- Support for full-sky light cone simulations and galaxy catalogs.
- Parallelization and GPU support (?) for high-resolution simulations.

## Author
Developed by Laurent MAGRI-STELLA as part of a research internship in numerical cosmology and relativity.
