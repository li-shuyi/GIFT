import math
import torch
from torch import nn
import torch.nn.functional as F
from functools import partial



def Upsample(dim_in, dim_out, scale=2):
    return nn.Sequential(
        nn.Upsample(scale_factor=scale, mode='bilinear', align_corners=True),
        nn.Conv2d(dim_in, dim_out, 3, padding=1),
    )


def Downsample(dim_in, dim_out, scale=2):
    return nn.Sequential(
        nn.MaxPool2d(scale),
        nn.Conv2d(dim_in, dim_out, 1),
    )


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :] * 1000.
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class Block(nn.Module):
    def __init__(self, dim_in, dim_out, groups=8, dropout=0.0):
        super().__init__()
        self.proj = nn.Conv2d(dim_in, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)

        if scale_shift is not None:
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        x = self.act(x)
        x = self.dropout(x)
        return x


class ResnetBlock(nn.Module):
    def __init__(self, dim_in, dim_out, *, time_emb_dim=None, groups=8, dropout=0.0):
        super().__init__()
        self.mlp_t = (
            nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, dim_out * 2)) if time_emb_dim is not None else None)
        self.block1 = Block(dim_in, dim_out, groups=groups, dropout=dropout)
        self.block2 = Block(dim_out, dim_out, groups=groups, dropout=dropout)
        self.res_conv = nn.Conv2d(dim_in, dim_out, 1) if dim_in != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):
        scale_shift_t = None
        if self.mlp_t is not None and time_emb is not None:
            time_emb = self.mlp_t(time_emb)
            time_emb = time_emb[:, :, None, None]
            scale_shift_t = time_emb.chunk(2, dim=1)

        h = self.block1(x, scale_shift=scale_shift_t)
        h = self.block2(h)
        return h + self.res_conv(x)


class UNet_v0(nn.Module):
    def __init__(self, dim_in, dim_out, c, c_mults=(1, 2, 2, 4), resnet_block_groups=4, dropout=0.1):
        super().__init__()
        self.init_conv = nn.Conv2d(dim_in, c, 1, padding=0)

        dims = [c * x for x in c_mults]
        in_out = list(zip(dims[:-1], dims[1:]))
        block_klass = partial(ResnetBlock, groups=resnet_block_groups, dropout=dropout)

        time_dim = c * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(c),
            nn.Linear(c, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, (d_in, d_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            self.downs.append(
                nn.ModuleList(
                    [
                        block_klass(d_in, d_in, time_emb_dim=time_dim),
                        block_klass(d_in, d_in, time_emb_dim=time_dim),
                        Downsample(d_in, d_out)
                        if not is_last
                        else nn.Conv2d(d_in, d_out, 3, padding=1),
                    ]
                )
            )

        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)

        for ind, (d_in, d_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)

            self.ups.append(
                nn.ModuleList(
                    [
                        block_klass(d_out + d_in, d_out, time_emb_dim=time_dim),
                        block_klass(d_out + d_in, d_out, time_emb_dim=time_dim),
                        Upsample(d_out, d_in)
                        if not is_last
                        else nn.Conv2d(d_out, d_in, 3, padding=1),
                    ]
                )
            )

        self.final_res_block = block_klass(c * 2, c, time_emb_dim=time_dim)
        self.final_conv = nn.Conv2d(c, dim_out, 1)

    def forward(self, x, time):
        x = self.init_conv(x)
        r = x
        t = self.time_mlp(time)
        h = []
        for block1, block2, downsample in self.downs:
            x = block1(x, t)
            h.append(x)
            x = block2(x, t)
            h.append(x)
            x = downsample(x)

        x = self.mid_block1(x, t)
        x = self.mid_block2(x, t)

        for block1, block2, upsample in self.ups:


            x = torch.cat((F.interpolate(x, size=h[-1].shape[2:], mode='bilinear', align_corners=True), h.pop()), dim=1)
            x = block1(x, t)
            x = torch.cat((x, h.pop()), dim=1)
            x = block2(x, t)
            x = upsample(x)

        x = torch.cat((x, r), dim=1)

        x = self.final_res_block(x, t)
        return self.final_conv(x)
