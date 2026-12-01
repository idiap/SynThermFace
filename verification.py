# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: LicenseRef-bmvc2026-synthermface
#
# SPDX-FileContributor: Anjith George <anjith.george@idiap.ch>

"""Optional in-training monitoring on insightface-style ``.bin`` pair files (e.g. lfw.bin).

This is a dependency-free port of insightface's ``verification.test``: images are flip-averaged
and accuracy is the 10-fold best-threshold accuracy. It is only used for logging and plays
no role in checkpoint selection; the paper uses the final checkpoint.
"""

import io
import logging
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_bin(path, image_size=112):
    with open(path, "rb") as f:
        try:
            bins, issame = pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            bins, issame = pickle.load(f, encoding="bytes")
    imgs = []
    for b in bins:
        im = Image.open(io.BytesIO(b)).convert("RGB")
        if im.size != (image_size, image_size):
            im = im.resize((image_size, image_size), Image.BILINEAR)
        imgs.append(np.asarray(im))
    data = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float()
    return data, np.asarray(issame, dtype=bool)


@torch.no_grad()
def _embed(model, data, device, bs=128):
    out = []
    for i in range(0, len(data), bs):
        x = ((data[i:i + bs] / 255.0) - 0.5) / 0.5
        x = x.to(device)
        out.append((model(x) + model(torch.flip(x, dims=[3]))).float().cpu())
    e = torch.cat(out)
    return torch.nn.functional.normalize(e, dim=1).numpy()


def _kfold_accuracy(dist, issame, nfolds=10):
    thresholds = np.arange(0, 4, 0.01)
    folds = np.array_split(np.arange(len(dist)), nfolds)
    accs = []
    for k in range(nfolds):
        test = folds[k]
        train = np.concatenate([folds[j] for j in range(nfolds) if j != k])
        acc = lambda th, idx: np.mean((dist[idx] < th) == issame[idx])  # noqa: E731
        best = thresholds[np.argmax([acc(t, train) for t in thresholds])]
        accs.append(acc(best, test))
    return float(np.mean(accs)), float(np.std(accs))


class BinVerifier:
    def __init__(self, rec_prefix, targets=("lfw",), image_size=112):
        self.sets = {}
        for name in targets:
            p = Path(rec_prefix) / f"{name}.bin"
            if p.exists():
                self.sets[name] = load_bin(p, image_size)
            else:
                logging.warning("Verification set not found, skipping: %s", p)

    def __call__(self, model, device):
        res = {}
        for name, (data, issame) in self.sets.items():
            e = _embed(model, data, device)
            dist = np.sum((e[0::2] - e[1::2]) ** 2, 1)
            res[name] = _kfold_accuracy(dist, issame)
        return res
