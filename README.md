# GIFT

Minimal initial-state observation design and reconstruction for KAJIKI,
2025-08-23 00 UTC. The example uses starting sites from the seed-30 UV26
experiment. The diffusion seed is set separately in config.yaml.
No training, baselines or forecast models.

## Run

From this directory with Python 3.10+ and a CUDA-capable PyTorch installation:

    pip install -r requirements.txt
    python main.py

Supply the cosine velocity UNet_v0 checkpoint (base width 128, key
`model`) as `weight.pth` and the standardized example as
`example/KAJIKI_2025082300.npz`. Both are excluded from Git.
Use config.yaml to set paths and device. Batch size affects guidance norms;
keep 20 for the configured experiment.

## Example and outputs

- background: 50 IFS +48 h members, shape (50, 69, 150, 150).
- truth: ERA5 winds only, shape (26, 150, 150), used after design.
- tc_center and initial_sites: background center and eight starting positions
  from the UV26 run, zero-based (row, column), north to south and west to east.
- Wind order: u then v, each at 1000, 925, 850, 700, 600, 500, 400,
  300, 250, 200, 150, 100, 50 hPa. Remaining channels: t, q, z at the
  same levels, then 10u, 10v, 2t, msl.

The design uses unit Gaussian noise on virtual wind profiles and 300 Adam
updates (480 reverse steps). Reconstruction uses the eight noiseless ERA5
profiles with background guidance for 1000 steps. No normalization files
are needed. All fields remain standardized.

`trajectory.npy`: initial sites and every Adam update (301, 8, 2).
`results.npz`: trajectory, sites (8, 2), observations (8, 26), reconstruction
(50, 69, 150, 150). Site coordinates are grid indices, not degrees.

This extraction starts from saved initial positions rather than replaying
the original initialization RNG stream. Full-run numerical parity has not
been established. Check redistribution terms before sharing sample data.
