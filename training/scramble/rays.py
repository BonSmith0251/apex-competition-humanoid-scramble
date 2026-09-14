"""Analytic, batched replication of the referee's mj_ray observations for the empty room.

Every static surface is an axis-aligned box plus the z=0 floor plane, so the referee's rays reduce
to closed-form tests vectorised over (env, ray, box):
  _ray_down(x, y, from above)   -> top of the highest box whose footprint holds (x, y), else 0
  _ray_up(x, y, z0)             -> distance to the lowest box bottom above z0, clipped to SCAN_CLIP
  _ray_forward(origin, +yaw)    -> slab-test distance to the nearest box face, clipped to range
"""

from __future__ import annotations

import torch

from . import contract as C


class RoomRays:
    def __init__(self, device: str = "cuda"):
        b = torch.tensor(C.static_boxes(), dtype=torch.float32, device=device)  # (S, 6)
        self.c = b[:, :3]
        self.h = b[:, 3:]
        self.lo = self.c - self.h
        self.hi = self.c + self.h

    def _inside_xy(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """x, y (...,) -> (..., S) footprint containment (inclusive, as mj_ray hits edges)."""
        return ((x[..., None] >= self.lo[:, 0]) & (x[..., None] <= self.hi[:, 0])
                & (y[..., None] >= self.lo[:, 1]) & (y[..., None] <= self.hi[:, 1]))

    def ground_z(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        top = torch.where(self._inside_xy(x, y), self.hi[:, 2], torch.zeros_like(self.hi[:, 2]))
        return top.amax(-1).clamp(min=0.0)

    def up_dist(self, x: torch.Tensor, y: torch.Tensor, z0: torch.Tensor) -> torch.Tensor:
        d = self.lo[:, 2] - z0[..., None]
        ok = self._inside_xy(x, y) & (d >= 0)
        d = torch.where(ok, d, torch.full_like(d, C.SCAN_CLIP))
        return d.amin(-1).clamp(max=C.SCAN_CLIP)

    def forward_dist(self, o: torch.Tensor, dirxy: torch.Tensor, max_range: float) -> torch.Tensor:
        """o (..., 3) origins, dirxy (..., 2) unit horizontal direction -> clipped distance (...).

        Standard slab test. The floor plane is parallel to a horizontal ray and never hit."""
        eps = 1e-9
        big = 1e9
        tmin = torch.full(o.shape[:-1] + (self.c.shape[0],), -big, device=o.device)
        tmax = torch.full_like(tmin, big)
        for k in range(2):
            dk = dirxy[..., k:k + 1]
            ok = o[..., k:k + 1]
            par = dk.abs() < eps
            inv = 1.0 / torch.where(par, torch.full_like(dk, eps), dk)
            t1 = (self.lo[:, k] - ok) * inv
            t2 = (self.hi[:, k] - ok) * inv
            lo_t, hi_t = torch.minimum(t1, t2), torch.maximum(t1, t2)
            inside = (ok >= self.lo[:, k]) & (ok <= self.hi[:, k])
            lo_t = torch.where(par, torch.where(inside, -big, big), lo_t)
            hi_t = torch.where(par, torch.where(inside, big, -big), hi_t)
            tmin = torch.maximum(tmin, lo_t)
            tmax = torch.minimum(tmax, hi_t)
        oz = o[..., 2:3]
        zin = (oz >= self.lo[:, 2]) & (oz <= self.hi[:, 2])
        hit = zin & (tmax >= tmin) & (tmax >= 0)
        t = torch.where(tmin >= 0, tmin, tmax)   # origin inside a box: exit distance
        t = torch.where(hit, t, torch.full_like(t, big))
        return t.amin(-1).clamp(max=max_range)
