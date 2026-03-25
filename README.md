# PMBM (Poisson Multi-Bernoulli Mixture) Filter

This repository implements a **Poisson Multi-Bernoulli Mixture (PMBM)** filter for Multi-Target Tracking. The PMBM algorithm is an advanced multi-object tracking method that elegantly tracks an unknown and time-varying number of targets. It models undetected targets using a Poisson point process (PPP) and detected targets using a Multi-Bernoulli Mixture (MBM).

This project includes a complete simulation environment to generate moving targets, simulate sensor measurements (including clutter), and estimate the states of the objects over time.

## Important Requirement: `fastmurty`

To use this tracking filter, **you must include the `fastmurty` library in this directory**. The PMBM filter requires Murty's algorithm to efficiently find the $k$-best data association hypotheses during the measurement update step.

The codebase specifically expects to import `mhtda`, `allocateWorkvarsforDA`, `sparsifyByRow`, and `sparse` from `fastmurty.mhtdaClink`. Ensure the `fastmurty` package or compiled binaries are placed correctly in the project root.

## Dependencies

In addition to `fastmurty`, the following Python packages are required:

* `numpy` - Core matrix/array operations.
* `scipy` - For spatial distances (`mahalanobis`) and statistical distributions (`multivariate_normal`).
* `matplotlib` - For plotting simulation results and tracking performance.
* `celluloid` - Used in the `Simulator` to create animations and videos of the tracking process.

You can install the standard dependencies via pip:

```bash
pip install numpy scipy matplotlib celluloid
```

## Repository Structure

The repository is organized into distinct components separating the core filtering logic, statistical representations, dynamics models, and the simulation environment:

### Core Filter Components
* **`PMBM.py`**: The central PMBM filter implementation. Handles the prediction, update, pruning, and state extraction steps for both the Poisson and Multi-Bernoulli Mixture components.
* **`GlobalHypothesis.py` / `SingleTargetHypothesis.py`**: Classes to maintain and manage the multiple data association hypotheses generated during the filter's update step.
* **`BernoulliComponent.py`**: Represents the state of a single potentially existing target, keeping track of its existence probability and spatial distribution.

### Mathematical & Statistical Constructs
* **`Gaussian.py` / `GaussianMixture.py`**: Used extensively to represent the probability densities of target states. Handles multi-component mixtures, merging, and pruning.
* **`helpers.py`**: Utility functions, including Bhattacharyya distance calculations for merging Gaussian components.

### Dynamics & Sensor Modeling
* **`StateSpaceModel.py` / `StateSpaceModelLinear.py`**: Base classes defining the target dynamics (transition matrix, process noise, observation matrix, measurement noise).
* **`CVM.py`**: A specific implementation of a Constant Velocity Model.
* **`Radar.py`**: Models a sensor field. Given the true states of objects, it generates detected measurements alongside Poisson-distributed clutter.

### Simulation
* **`Simulator.py`**: Orchestrates the environment. It initializes the scene, steps through time, requests measurements from the `Radar`, feeds them into the `PMBM` filter, and handles plotting/animating the results.

## Usage

To run a simulation, you typically set up a dynamic model, configure the simulator, and step through the simulation tracking loop.

Example:

```python
import numpy as np
from Simulator import Simulator
from CVM import CVM
from GaussianMixture import GaussianMixture

# 1. Define the Constant Velocity Model (q: process noise, r: measurement noise)
model = CVM(q=0.05, r=0.5)

# 2. Define the birth intensity (Poisson components where new targets appear)
birth_intensity = GaussianMixture(
    mean=[np.array([50, 50, 0, 0])], 
    covariance=[np.diag([1, 1, 5, 5])], 
    weight=[0.1]
)

# 3. Initialize the Simulator with the required parameters
simulator = Simulator(
    size=(100, 100),                          # Radar view boundaries
    clutter_intensity_per_unit=0.00005,       # Clutter density
    model=model,                              # Target dynamics 
    birth_intensity=birth_intensity,          # Creation pattern
    survival_probability=1.0,                 # P_S
    detection_probability=0.99                # P_D
)

# 4. Simulate for a specified number of steps (e.g., 50 time steps)
# This handles the internal radar scans, running the PMBM filter, and an animation
simulator.simulate(50)
```
