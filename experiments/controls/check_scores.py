"""Recreate a sample of each GPU score on CPU using downloaded weights."""
import json
from types import SimpleNamespace

import numpy as np
import torch

from prepare import WORK, load
from autoencoders.autoencoder_st_t32.model import SupervisedAutoencoder


def sample(data, name, cap):
    """Recover the first 16 observations by sequential slicing."""
    rows = data[name]
    sizes = data[name + "_n"]
    if cap:
        sizes = np.add.reduceat(sizes, data[name + "_links"])
    x = np.zeros((16, 64 if cap else 32, 13), dtype=np.float32)
    mask = np.arange(x.shape[1]) < np.minimum(sizes[:16, None], cap or 32)
    offset = 0
    for i, n in enumerate(sizes[:16]):
        x[i, mask[i]] = rows[offset:offset + mask[i].sum()]
        offset += n
    return torch.from_numpy(x), torch.from_numpy(mask)


@torch.no_grad()
def check():
    torch.set_num_threads(2)
    with np.load(WORK / "paired.npz") as full, np.load(WORK / "replay.npz") as replay:
        sets = {"common": sample(full, "test_gridsybil", None)}
        for cap in [5, 10, 20, 32, 48, 64]:
            sets[f"prefix{cap}"] = sample(full, "test_gridsybil", cap)
        for mode in ["oracle", "observable"]:
            sets[mode] = sample(replay, mode + "_test_gridsybil", None)
        for seed in range(3):
            root = WORK / f"seed{seed}"
            run = json.loads((root / "run.json").read_text())
            with np.load(root / "scores.npz") as scores:
                for name, fit in run["models"].items():
                    model = SupervisedAutoencoder(SimpleNamespace(**fit["settings"]))
                    model.load_state_dict(torch.load(root / (name + ".pt"), map_location="cpu", weights_only=True))
                    x, m = sets[name.split("_")[0]]
                    recon, _, logits = model.eval()(x, m)
                    mse = ((recon - x).square().mean(2) * m).sum(1) / m.sum(1)
                    for kind, output in [("mse", mse), ("logit", logits)]:
                        if kind == "mse" or fit["regime"] == "supervised":
                            np.testing.assert_allclose(output.numpy(), scores[f"{name}/{kind}/test_gridsybil"][:16],
                                                       rtol=0.0001, atol=0.00005)
                w = np.load(root / "projection.npy")
                def encode(x, m):
                    flat = np.concatenate([x * m[:, :, None], m[:, :, None]], axis=2).reshape(len(x), -1)
                    z = flat @ w
                    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
                q = encode(*(t.numpy() for t in sets["common"]))
                rows = full[f"bank{seed}"]
                bank = encode(load("train_benign", "x")[rows], load("train_benign", "mask")[rows].astype(bool))
                pred = 1 - np.partition(q @ bank.T, -5)[:, -5:].mean(1)
                np.testing.assert_allclose(pred, scores["gaussian/cosine5/test_gridsybil"][:16], atol=2e-6)
            print("CPU score samples verified", seed)


if __name__ == "__main__":
    check()
