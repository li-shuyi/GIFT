"""GIFT: single-pass initial-state design for eight wind profiles."""
import torch
from diffusion import advance, mask_for, observe, predict, schedule


def objective(y, contrast):
    # Unit observation noise in standardized space. Stop the SNIS weights.
    logp = torch.distributions.Normal(contrast[None], 1.).log_prob(y[:, None]).sum((-1, -2))
    with torch.no_grad():
        logits = logp - logp.mean(0)
        lo, hi = torch.zeros_like(logits[:, :1]), torch.ones_like(logits[:, :1])
        for _ in range(24):
            beta = (lo + hi) / 2
            ess = (beta * logits).softmax(1).square().sum(1, keepdim=True).reciprocal()
            ok = ess >= 0.2 * len(contrast)
            lo, hi = torch.where(ok, beta, lo), torch.where(ok, hi, beta)
        weights = (torch.where(hi == 1, hi, lo) * logits).softmax(1)
    return -(weights * logp).sum(1).mean()


@torch.no_grad()
def project(points, center, cfg):
    # Use the same cell-centered metric as the KAJIKI design grid.
    dy = 37.25 / 150
    lat = 45.25 - (center[0] + 0.5)*dy
    km = torch.stack([lat.new_tensor(1.), lat.deg2rad().cos()]) * (111.195*dy)
    i, j = torch.triu_indices(len(points), len(points), 1, device=points.device)
    for _ in range(41):
        offset = points - center
        radius = (offset*km).norm(dim=1, keepdim=True).clamp_min(1e-12)
        points.copy_(center + offset*((cfg['radius_km']-0.001)/radius).clamp_max(1))
        delta = points[j] - points[i]
        distance = delta.norm(dim=1, keepdim=True)
        overlap = (cfg['min_distance'] + 1e-4 - distance).relu()
        if not overlap.any():
            break
        shift = 0.5 * overlap * delta / distance.clamp_min(1e-8)
        points.index_add_(0, i, -shift)
        points.index_add_(0, j, shift)


def optimize(model, bg, center, initial, cfg):
    sites = initial.clone().requires_grad_()
    path = [initial]
    adam = torch.optim.Adam([sites], lr=cfg['learning_rate'])
    ref, alt = torch.randn_like(bg), torch.randn_like(bg)
    multipliers = 0.
    for step in schedule(cfg['design_steps'], bg.device, design=True):
        _, end, _, update = step
        with torch.no_grad():
            advance(model, ref, bg, step, cfg)
            clean = torch.cat([predict(model, x, end)[0][:, :26] for x in ref.split(cfg['batch'])])
            profiles = observe(clean, sites)
            noise = torch.randn_like(profiles)
            mask = mask_for(bg, sites, cfg['seed'] + 1701)
            advance(model, alt, bg, step, cfg, mask, sites.detach(), profiles + noise)
            if not update:
                continue
            other = torch.cat([predict(model, x, end)[0][:, :26] for x in alt.split(cfg['batch'])])

        eig = objective(observe(clean, sites) + noise, observe(other, sites))
        violation = (cfg['min_distance'] - torch.pdist(sites) + 1e-6).relu()
        loss = -eig + (multipliers*violation + 5*violation.square()).sum()
        adam.zero_grad()
        loss.backward()
        adam.step()
        with torch.no_grad():
            multipliers += 10 * (cfg['min_distance'] - torch.pdist(sites) + 1e-6).relu()
            project(sites, center, cfg)
            path.append(sites.clone())
    return torch.stack(path)
