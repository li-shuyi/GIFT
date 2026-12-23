# GIFT: Generative Information-based Forecast Targeting

GIFT selects atmospheric observation sites by maximizing the expected information gain about the initial atmospheric state. A diffusion model guided by an ensemble forecast represents uncertainty in that state without assuming a Gaussian distribution. GIFT optimizes all sites jointly in a single reverse diffusion pass, without running additional forecasts or an adjoint model during site selection.

This repository implements observation-site optimization and atmospheric state reconstruction for one tropical cyclone case. It does not include model training, baseline targeting methods, or downstream forecast experiments.

## Associated manuscript

**Generative Bayesian experimental design for targeted observations: application to tropical cyclone prediction**

## Example: Tropical Cyclone Kajiki, 23 August 2025, 00 UTC

### Observation-site optimization

GIFT selects eight wind-profile locations within 500 km of the storm center estimated from the IFS ensemble. The design uses simulated profiles with independent unit Gaussian noise in standardized units. ERA5 winds enter the workflow only after site selection.

![Initial sites and trajectories to the eight optimized sites over the IFS ensemble mean sea level pressure field](results/design.png)

### Atmospheric state reconstruction

At the selected sites, the example samples eight noiseless wind profiles from ERA5. These profiles and the 50-member IFS background ensemble guide the reconstruction.

![Standardized mean sea level pressure for ERA5, the IFS and GIFT ensemble means, and three GIFT members](results/samples.png)

## Data and model availability

The [precomputed results](results/) include the [initial and optimized coordinates](results/sites.csv), optimization trajectory, reconstructed ensemble, and figures. You can inspect these results without the pretrained model or input data. The ensemble archive (`results/results.npz`) is stored with Git LFS.

Running the full example requires two files **not included in this repository**: the pretrained checkpoint and the standardized Kajiki input data. We plan to archive these files and the corresponding source code on Zenodo before manuscript acceptance.

### Inspect the saved trajectory

From the repository root, run the following with NumPy installed:

```python
import numpy as np

trajectory = np.load("results/trajectory.npy")
print("Adam updates:", len(trajectory) - 1)
print("Final sites (row, column):")
print(trajectory[-1])
```

## Repository structure

| Path | Purpose |
| --- | --- |
| [main.py](main.py) | Load inputs, optimize sites, sample observations, and reconstruct the state |
| [gift.py](gift.py) | Estimate the information objective and optimize site coordinates under spatial constraints |
| [diffusion.py](diffusion.py) | Apply the observation operator and integrate the guided reverse diffusion process |
| [model.py](model.py) | Define the time-conditioned U-Net |
| [config.yaml](config.yaml) | Specify input paths, device, random seed, and experiment parameters |
| [requirements.txt](requirements.txt) | List Python dependencies for inference |

## Running the Kajiki example

### Installation

Use Python 3.10 or later and a CUDA-enabled PyTorch installation for the default configuration. From the repository root:

```bash
python -m pip install -r requirements.txt
```

### Required inputs

Place the files at the following paths or update `checkpoint` and `example` in `config.yaml`:

- `weight.pth`: a cosine-schedule, velocity-prediction `UNet_v0` checkpoint with base width 128 and the state dictionary under the key `model`.
- `example/KAJIKI_2025082300.npz`: a NumPy archive with the arrays below.

| Array | Shape | Description |
| --- | --- | --- |
| `background` | (50, 69, 150, 150) | IFS 48-hour ensemble forecasts |
| `truth` | (26, 150, 150) | ERA5 wind components |
| `tc_center` | (2,) | Storm center in the background field |
| `initial_sites` | (8, 2) | Starting coordinates for the eight profiles |

Coordinates are zero-based grid indices in (row, column) order, increasing southward and eastward, respectively. They are not degrees.

The first 26 channels are u and v, each at 1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, and 50 hPa. The background also includes t, q, and z at the same levels, followed by 10u, 10v, 2t, and msl. Input and output fields remain standardized; no separate normalization files are required.

### Configuration

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `seed` | 42 | Diffusion random seed |
| `batch` | 20 | Members per batch; changing this affects guidance normalization |
| `design_steps` | 300 | Adam updates across 480 reverse diffusion steps |
| `learning_rate` | 0.1 | Adam learning rate |
| `radius_km` | 500 | Maximum distance from the storm center in km |
| `min_distance` | 4 | Minimum site separation in grid units |
| `reconstruction_steps` | 1000 | Reverse diffusion steps for reconstruction |
| `background_weight` | 0.2 | Background guidance weight |
| `observation_weight` | 0.5 | Observation guidance weight |

The example starts from saved sites from the UV26 experiment (initialization seed 30). It does not replay the original initialization random number sequence. Exact numerical agreement with the original full experiment has not been verified.

### Execution and outputs

Once both inputs are available, run:

```bash
python main.py
```

New outputs are written to the **repository root** when run as shown. The reference files in `results/` remain unchanged.

- `trajectory.npy` stores the starting sites and all subsequent updates, with shape (301, 8, 2).
- `results.npz` contains `trajectory`, final `sites` (8, 2), `observations` (8, 26), and the `reconstruction` ensemble (50, 69, 150, 150).

## Citation

If you use GIFT, please cite the manuscript listed above and identify the software version used in your analysis: [GIFT V1.0.0](https://github.com/li-shuyi/GIFT).
