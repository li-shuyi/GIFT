"""Cosine velocity diffusion with batch-normalized guidance."""
import math
import torch


def observe(state, sites):
    """Bilinear wind profiles at continuous (row, column) positions."""
    wind = state[:, :26]
    y, x = sites.T
    i, j = y.long(), x.long()
    dy, dx = y - i, x - j
    return ((1-dy)*(1-dx)*wind[:, :, i, j] + dy*(1-dx)*wind[:, :, i+1, j]
            + (1-dy)*dx*wind[:, :, i, j+1] + dy*dx*wind[:, :, i+1, j+1]).transpose(1, 2)


def schedule(n, device, design=False):
    times = torch.linspace(0.9999, 0.0001, n+1, device=device)
    for i, (t, end) in enumerate(zip(times, times[1:])):
        if i % 50 == 0:
            print(f"{'Design' if design else 'Reconstruction'}: {i}/{n}", flush=True)
        if design and i * 5 < 3 * n:
            mid = (t + end) / 2
            yield t, mid, 0.5, False
            yield mid, end, 0.5, True
        else:
            yield t, end, 1., True


def mask_for(background, sites, seed=None):
    h, w = background.shape[-2:]
    gen = None if seed is None else torch.Generator(device=background.device).manual_seed(seed)
    ids = torch.randperm(h*w, device=background.device, generator=gen)
    mask = background.new_zeros(h*w, dtype=torch.bool)
    mask[ids[:int(0.99*h*w)]] = True
    mask = mask.view(h, w)
    for i in (sites[:, 0].floor(), sites[:, 0].ceil()):
        for j in (sites[:, 1].floor(), sites[:, 1].ceil()):
            mask[i.long(), j.long()] = False
    return mask


B = math.atan(math.exp(-10))
A = math.atan(math.exp(10)) - B


def predict(model, x, t):
    tan = (A*t+B).tan()
    signal = 1 / (1 + (2*tan.log()).exp())
    alpha, sigma = signal.sqrt(), (1-signal).sqrt()
    v = model(x, t.expand(len(x)))
    return alpha*x - sigma*v, -(x + alpha*v/sigma), -A*tan


def normalized(energy, weight):
    return weight * energy / energy.detach().sqrt().clamp_min(torch.finfo(energy.dtype).tiny)


@torch.no_grad()
def advance(model, particles, background, step, cfg, mask=None, sites=None, targets=None):
    t, end, scale, _ = step
    dt = end - t
    for x, bg in zip(particles.split(cfg['batch']), background.split(cfg['batch'])):
        with torch.enable_grad():
            z = x.detach().requires_grad_()
            clean, score, drift = predict(model, z, t)
            residual = clean - bg
            if mask is not None:
                residual = residual[:, :, mask]
            loss = normalized(residual.square().sum(), cfg['background_weight'])
            if targets is not None:
                error = observe(clean, sites) - targets.mean(0)
                energy = (error.square() + targets.var(0, unbiased=False)).sum()
                loss = loss + normalized(energy, cfg['observation_weight'])
            correction = torch.autograd.grad(loss, z)[0]
        g = (-2*drift).sqrt()
        x.add_((drift*x - g.square()*score)*dt + g*(-dt).sqrt()*torch.randn_like(x))
        x.sub_(scale*correction)


def reconstruct(model, background, sites, observations, cfg):
    torch.manual_seed(cfg['seed'])
    state = torch.randn_like(background)
    mask = mask_for(background, sites)
    for step in schedule(cfg['reconstruction_steps'], state.device):
        advance(model, state, background, step, cfg, mask, sites, observations)
    return state
