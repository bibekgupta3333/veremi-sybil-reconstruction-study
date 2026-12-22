"""Paired fixed-budget controls. Run from a staged directory on one Vertex GPU."""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from autoencoders.autoencoder_st_t32.model import SupervisedAutoencoder, masked_mse, window_errors

STEPS = 4096
BATCH = 512
KINDS = ["benign", "gridsybil", "datareplay", "dosrandom", "dosdisruptive"]


class Study:
    """Execute one paired seed and retain raw scores for independent analysis."""

    def __init__(self, seed):
        self.seed = seed
        self.outputs = {}
        self.log = {}
        self.start = time.monotonic()

    def cohort(self, data, prefix="", cap=None):
        width = 64 if cap else 32
        self.data = {}
        self.width = width
        for name in data.files:
            if not name.startswith(prefix) or name.endswith(("_n", "_links")) or name.startswith("bank"):
                continue
            x, n = data[name], data[name + "_n"]
            start = np.cumsum(n) - n
            if cap:
                start = start[data[name + "_links"]]
                n = np.diff(np.r_[start, len(x)]).clip(max=cap)
            key = name[len(prefix):]
            values = torch.as_tensor(x, device="cuda")
            index = torch.as_tensor(start, device="cuda")[:, None]
            col = torch.arange(width, device="cuda")
            mask = col < torch.as_tensor(n, device="cuda")[:, None]
            self.data[key] = values[(index + col).masked_fill(~mask, 0)] * mask[..., None], mask

    def train(self, name, regime):
        torch.manual_seed(self.seed)
        gen = torch.Generator(device="cuda").manual_seed(self.seed)
        cfg = SimpleNamespace(seq_len=self.width, n_features=13, latent_dim=16, head_hidden=32, head_dropout=0.2)
        net = SupervisedAutoencoder(cfg).cuda()
        sup = regime == "supervised"
        opt = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=1e-5, fused=True)
        x, mask = self.data["train_benign"]
        nb = len(x)
        if regime != "clean":
            pos, pmask = self.data["train_gridsybil"]
            x, mask = torch.cat([x, pos]), torch.cat([mask, pmask])
            weight = x.new_tensor(nb / len(pos))
        history = []
        running = x.new_zeros(())
        for i in range(1, STEPS + 1):
            indices = torch.randint(len(x), (BATCH,), generator=gen, device="cuda")
            a, m = x[indices], mask[indices]
            opt.zero_grad(set_to_none=True)
            recon, z = net.autoencoder(a, m)
            loss = masked_mse(recon, a, m)
            if sup:
                loss = loss + F.binary_cross_entropy_with_logits(net.head(z), (indices >= nb).float(),
                                                                  pos_weight=weight)
            loss.backward()
            opt.step()
            running += loss.detach()
            if i % 512 == 0:
                history.append(running.item() / 512)
                running.zero_()
        assert np.isfinite(history).all()
        torch.save(net.state_dict(), name + ".pt")
        self.log[name] = dict(history=history, settings=vars(cfg), regime=regime, train=len(x), benign=nb)
        net.eval()
        with torch.no_grad():
            for key, (a, m) in self.data.items():
                if key.startswith("train"):
                    continue
                errors, logits = [], []
                for b, bm in zip(a.split(2048), m.split(2048)):
                    r, _, l = net(b, bm)
                    errors.append(window_errors(r, b, bm)[0])
                    logits.append(l)
                self.outputs[name + "/mse/" + key] = torch.cat(errors).cpu().numpy()
                if sup:
                    self.outputs[name + "/logit/" + key] = torch.cat(logits).cpu().numpy()
        print(name, history[-1], round(time.monotonic() - self.start), flush=True)

    @torch.no_grad()
    def projection(self, rows):
        matrix = np.random.default_rng(self.seed).standard_normal((448, 128)).astype("f") / np.float32(128**0.5)
        np.save("projection.npy", matrix)
        w = torch.as_tensor(matrix, device="cuda")

        def embed(x, m):
            return F.normalize(torch.cat([x, m[..., None].float()], -1).flatten(1) @ w)

        x, m = self.data["train_benign"]
        bank = embed(x[rows], m[rows])
        for key, (a, mask) in self.data.items():
            if key.startswith("train"):
                continue
            z = embed(a, mask)
            scores = torch.cat([1 - (chunk @ bank.T).topk(5).values.double().mean(1)
                                for chunk in z.split(512)]).cpu().numpy()
            cross = z[:4].cpu().double().numpy() @ bank.cpu().double().numpy().T
            np.testing.assert_allclose(scores[:4], 1 - np.partition(cross, -5)[:, -5:].mean(1), atol=2e-6)
            self.outputs["gaussian/cosine5/" + key] = scores
        print("Gaussian checked", flush=True)

    def run(self):
        with np.load("paired.npz") as data:
            self.cohort(data)
            for regime in ("clean", "mixed", "supervised"):
                self.train("common_" + regime, regime)
            self.projection(data[f"bank{self.seed}"])
            for cap in (5, 10, 20, 32, 48, 64):
                self.cohort(data, cap=cap)
                self.train(f"prefix{cap}", "clean")
        with np.load("replay.npz") as data:
            for mode in ("oracle", "observable"):
                self.cohort(data, mode + "_")
                for regime in ("mixed", "supervised"):
                    self.train(mode + "_" + regime, regime)
        assert all(np.isfinite(a).all() for a in self.outputs.values())
        np.savez("scores.npz", **self.outputs)
        env = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                   cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), cudnn=torch.backends.cudnn.version())
        metadata = dict(seed=self.seed, steps=STEPS, batch=BATCH, env=env, models=self.log,
                        elapsed=time.monotonic() - self.start, peak=torch.cuda.max_memory_allocated())
        Path("run.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    Study(int(sys.argv[1])).run()
