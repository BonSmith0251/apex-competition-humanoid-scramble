"""Export an rsl_rl ActorCriticRecurrent checkpoint to the Box Scramble ONNX contract.

  inputs : obs[batch,136] f32, state_in[batch,256] f32
  outputs: action[batch,22] f32, state_out[batch,256] f32

The observation normalizer is baked into the graph (training normalizes; the referee sends raw).

  python export_onnx.py logs/sprint_v1/model_2000.pt -o ../out/sprint_v1_2000.onnx
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np
import torch
import torch.nn as nn

from rsl_rl.networks.mlp import MLP
from training.scramble import contract as C


class CompetitionPolicy(nn.Module):
    def __init__(self, actor_hidden=(256, 128)):
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(1, C.OBS_DIM))
        self.register_buffer("obs_scale", torch.ones(1, C.OBS_DIM))
        self.rnn = nn.GRU(input_size=C.OBS_DIM, hidden_size=C.STATE_DIM, num_layers=1)
        self.actor = MLP(C.STATE_DIM, C.ACT_DIM, list(actor_hidden), "elu")

    def load_normalizer(self, state: dict) -> bool:
        mean = state.get("actor_obs_normalizer._mean")
        std = state.get("actor_obs_normalizer._std")
        if mean is None or std is None:
            return False
        self.obs_mean.copy_(mean.reshape(1, -1))
        self.obs_scale.copy_(1.0 / (std.reshape(1, -1) + 1e-2))   # EmpiricalNormalization eps
        return True

    def forward(self, obs: torch.Tensor, state_in: torch.Tensor):
        x = (obs - self.obs_mean) * self.obs_scale
        out, h = self.rnn(x.unsqueeze(0), state_in.unsqueeze(0).contiguous())
        return self.actor(out.squeeze(0)), h.squeeze(0)


def export(checkpoint: str, out: str, actor_hidden=(256, 128)) -> pathlib.Path:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    rnn_sd = {k.removeprefix("memory_a.rnn."): v for k, v in state.items()
              if k.startswith("memory_a.rnn.")}
    actor_sd = {k.removeprefix("actor."): v for k, v in state.items()
                if k.startswith("actor.") and "normalizer" not in k}
    assert rnn_sd and actor_sd, f"unexpected checkpoint keys: {list(state)[:10]}"
    model = CompetitionPolicy(tuple(actor_hidden))
    model.rnn.load_state_dict(rnn_sd)
    model.actor.load_state_dict(actor_sd)
    assert model.load_normalizer(state), "checkpoint has no actor observation normalizer"
    model.eval()

    path = pathlib.Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (torch.zeros(1, C.OBS_DIM), torch.zeros(1, C.STATE_DIM)), str(path),
                      input_names=["obs", "state_in"], output_names=["action", "state_out"],
                      dynamic_axes={n: {0: "batch"} for n in ("obs", "state_in", "action", "state_out")},
                      opset_version=17, dynamo=False)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    s = np.zeros((3, C.STATE_DIM), np.float32)
    ts = torch.from_numpy(s.copy())
    for step in range(64):
        o = rng.normal(size=(3, C.OBS_DIM)).astype(np.float32)
        if step % 17 == 0:
            s[0] = 0
            ts[0] = 0
        a, s = sess.run(["action", "state_out"], {"obs": o, "state_in": s})
        with torch.no_grad():
            ta, ts = model(torch.from_numpy(o), ts)
        assert a.shape == (3, C.ACT_DIM) and s.shape == (3, C.STATE_DIM)
        assert np.isfinite(a).all() and np.isfinite(s).all()
        assert np.allclose(a, ta.numpy(), atol=1e-4) and np.allclose(s, ts.numpy(), atol=1e-4)
    size = path.stat().st_size / 1e6
    assert size <= 15.0, f"model too large: {size:.1f} MB"
    print(f"OK: {path} ({size:.2f} MB), onnx==torch, obs[{C.OBS_DIM}]->action[{C.ACT_DIM}]")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("-o", "--out", default="policy.onnx")
    a = ap.parse_args()
    export(a.checkpoint, a.out)
