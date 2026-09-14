"""Batched rays against live oriented box geoms, including boxes displaced by contact."""
import mujoco
import torch
import warp as wp

from . import contract as C


class BoxRays:
    def __init__(self, env):
        self.env = env
        ids = [i for i in range(env.mjm.ngeom)
               if env.mjm.geom_group[i] == C.WORLD_GROUP
               and env.mjm.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX]
        self.ids = torch.tensor(ids, device=env.device)
        self.half = torch.as_tensor(env.mjm.geom_size[ids], dtype=torch.float32, device=env.device)
        self.positions = wp.to_torch(env.d.geom_xpos)
        self.rotations = wp.to_torch(env.d.geom_xmat)

    def cast(self, origin, direction, limit):
        """Origins/directions [world, ray, 3]; finite distance capped to limit."""
        center = self.positions[:, self.ids]
        rotation = self.rotations[:, self.ids]
        delta = origin[:, :, None] - center[:, None]
        local_o = torch.einsum("nrbi,nbij->nrbj", delta, rotation)
        local_d = torch.einsum("nri,nbij->nrbj", direction, rotation)
        parallel = local_d.abs() < 1e-8
        inv = 1 / torch.where(parallel, torch.ones_like(local_d), local_d)
        t1, t2 = (-self.half - local_o) * inv, (self.half - local_o) * inv
        inside = local_o.abs() <= self.half
        lo = torch.minimum(t1, t2)
        hi = torch.maximum(t1, t2)
        lo = torch.where(parallel, torch.where(inside, -1e9, 1e9), lo)
        hi = torch.where(parallel, torch.where(inside, 1e9, -1e9), hi)
        entry, leave = lo.amax(-1), hi.amin(-1)
        hit = (leave >= entry) & (leave >= 0)
        distance = torch.where(entry >= 0, entry, leave)
        nearest = torch.where(hit, distance, limit).amin(-1)
        # The referee also includes the horizontal plane at z=0.
        dz = direction[..., 2]
        plane = -origin[..., 2] / torch.where(dz.abs() > 1e-8, dz, torch.ones_like(dz))
        plane = torch.where((dz.abs() > 1e-8) & (plane >= 0), plane, limit)
        return torch.minimum(nearest, plane).clamp(0, limit)

    def ground_z(self, x, y):
        scalar = x.ndim == 1
        if scalar:
            x, y = x[:, None], y[:, None]
        z = (self.env.qpos[:, 2:3] + C.RAY_FROM_ABOVE).expand_as(x)
        origin = torch.stack((x, y, z), -1)
        direction = torch.zeros_like(origin)
        direction[..., 2] = -1
        result = z - self.cast(origin, direction, 100.0)
        return result[:, 0] if scalar else result

    def up_dist(self, x, y, z0):
        origin = torch.stack((x, y, z0), -1)
        direction = torch.zeros_like(origin)
        direction[..., 2] = 1
        return self.cast(origin, direction, C.SCAN_CLIP)

    def forward_dist(self, origin, direction_xy, max_range):
        direction = torch.cat((direction_xy, torch.zeros_like(direction_xy[..., :1])), -1)
        return self.cast(origin, direction, max_range)
