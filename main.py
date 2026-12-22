from pathlib import Path

import numpy as np
import torch
import yaml

from diffusion import observe, reconstruct
from gift import optimize
from model import UNet_v0


def main():
    cfg = yaml.safe_load(Path('config.yaml').read_text())
    device = cfg['device']
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = UNet_v0(69, 69, 128)
    model.load_state_dict(torch.load(cfg['checkpoint'], map_location='cpu', weights_only=True)['model'])
    model.to(device).eval().requires_grad_(False)
    with np.load(cfg['example']) as data:
        bg, truth, center, initial = (
            torch.as_tensor(data[k], dtype=torch.float32, device=device)
            for k in ('background', 'truth', 'tc_center', 'initial_sites')
        )
    torch.manual_seed(cfg['seed'])
    path = optimize(model, bg, center, initial, cfg)
    sites = path[-1]
    np.save('trajectory.npy', path.cpu().numpy())
    obs = observe(truth[None], sites)
    result = reconstruct(model, bg, sites, obs, cfg)
    np.savez('results.npz', trajectory=path.cpu().numpy(), sites=sites.cpu().numpy(), observations=obs[0].cpu().numpy(),
             reconstruction=result.cpu().numpy())


if __name__ == '__main__':
    main()
