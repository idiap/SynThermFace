# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: LicenseRef-bmvc2026-synthermface
#
# SPDX-FileContributor: Anjith George <anjith.george@idiap.ch>

"""PACT: Preservation-Aware Cross-Spectral Tuning of EdgeFace on visible/thermal pairs (Sec. 3.2).

    L_PACT = lambda_NCE * L_NCE + lambda_preserve * L_preserve      (Eq. 11)

* ``L_NCE``: symmetric, identity-aware, multi-positive cross-modal InfoNCE (Eq. 6-9).
* ``L_preserve``: ``1 - cos`` between the visible embeddings of the trained model and of a
  frozen copy of the pretrained EdgeFace (Eq. 10).

Training data layout (written by ``generate_thermal.py``)::

    thermal_root/<subject_id>/<name>_thermal.jpg
    visible_root/<subject_id>/<name>.jpg

The first ``--num_subjects`` subject IDs (numeric order) in ``thermal_root`` are used.
The reported model is the backbone after the last epoch (``<run>/final.pt``). No checkpoint
is selected on evaluation data.
"""

import argparse
import copy
import json
import logging
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _sid_key(s: str):
    return (0, int(s)) if s.isdigit() else (1, s)


class ThermalVisiblePairedDataset(Dataset):
    def __init__(self, thermal_root, visible_root, transform=None, num_subjects=None, thermal_suffix="_thermal"):
        thermal_root, visible_root = Path(thermal_root), Path(visible_root)
        self.transform = transform

        sids = sorted((p.name for p in thermal_root.iterdir() if p.is_dir()), key=_sid_key)
        if num_subjects is not None:
            if not 0 < num_subjects <= len(sids):
                raise ValueError(f"num_subjects={num_subjects}, but {len(sids)} subjects in {thermal_root}")
            sids = sids[:num_subjects]
        selected = set(sids)

        thermal = sorted(thermal_root.glob(f"*/*{thermal_suffix}.png")) or \
            sorted(thermal_root.glob(f"*/*{thermal_suffix}.jpg"))

        self.samples, missing = [], []
        for t in thermal:
            sid = t.parent.name
            if sid not in selected:
                continue
            v = visible_root / sid / (t.stem[: -len(thermal_suffix)] + t.suffix)
            if not v.exists():
                missing.append((t, v))
                continue
            self.samples.append((t, v, int(sid) if sid.isdigit() else sid))

        if missing:
            head = "\n".join(f"{t} -> {v}" for t, v in missing[:20])
            raise FileNotFoundError(f"{len(missing)} thermal images without visible pair:\n{head}")
        if not self.samples:
            raise RuntimeError(f"No pairs found in {thermal_root} / {visible_root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        t, v, sid = self.samples[idx]
        ti, vi = Image.open(t).convert("RGB"), Image.open(v).convert("RGB")
        if self.transform is not None:
            ti, vi = self.transform(ti), self.transform(vi)
        return ti, vi, sid


# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #
def cross_modal_nce_loss(emb_t, emb_v, subject_ids, temperature=0.07):
    """Symmetric multi-positive InfoNCE. Every opposite-modality sample of the same subject is a positive."""
    logits = emb_t @ emb_v.T / temperature  # s_ij: thermal i vs visible j
    pos = subject_ids[:, None].eq(subject_ids[None, :])
    neg_inf = torch.finfo(logits.dtype).min

    def directional(scores, mask):
        return -(torch.logsumexp(scores.masked_fill(~mask, neg_inf), 1) - torch.logsumexp(scores, 1)).mean()

    return 0.5 * (directional(logits, pos) + directional(logits.T, pos.T))


def visible_preservation_loss(emb_v_student, emb_v_teacher):
    return 1.0 - F.cosine_similarity(emb_v_student, emb_v_teacher, dim=1).mean()


def cosine_pair_loss(emb_t, emb_v):
    """Optional single-positive pair term; weight 0 in the paper."""
    return 1.0 - F.cosine_similarity(emb_t, emb_v, dim=1).mean()


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--thermal_root", required=True)
    p.add_argument("--visible_root", required=True)
    p.add_argument("--num_subjects", type=int, default=None)
    p.add_argument("--output_dir", default="runs/pact")
    p.add_argument("--run_name", default=None, help="Default: loss weights + timestamp")

    p.add_argument("--model_repo", default="otroshi/edgeface")
    p.add_argument("--model_name", default="edgeface_base")
    p.add_argument("--image_size", type=int, default=112)

    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--nce_weight", type=float, default=1.0)
    p.add_argument("--preserve_weight", type=float, default=1.0)
    p.add_argument("--pair_weight", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--freeze_mode", choices=["none", "bn_eval"], default="bn_eval",
                   help="bn_eval keeps BatchNorm layers in eval mode during training")
    p.add_argument("--no_amp", dest="amp", action="store_false")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--rec_prefix", default=None,
                   help="Optional dir with insightface .bin pair files (e.g. lfw.bin) for per-epoch monitoring")
    p.add_argument("--val_targets", default="lfw")
    p.add_argument("--resume", default=None, help="latest.pt to resume from")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def default_run_name(args):
    f = lambda v: f"{v:g}".replace(".", "p")  # noqa: E731
    subj = "all" if args.num_subjects is None else args.num_subjects
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"nce_{f(args.nce_weight)}__preserve_{f(args.preserve_weight)}__pair_{f(args.pair_weight)}__subjects_{subj}__{ts}"


def embed(model, x):
    out = model(x)
    if isinstance(out, (tuple, list)):
        out = out[0]
    return F.normalize(out, dim=1)


def train_mode(model, freeze_mode):
    model.train()
    if freeze_mode == "bn_eval":
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()


def cosine_with_warmup(optimizer, total_steps):
    warmup = min(1000, max(1, total_steps // 20))

    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1.0 + np.cos(np.pi * (step - warmup) / max(1, total_steps - warmup)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def encode_ids(sid, device):
    if torch.is_tensor(sid):
        return sid.to(device=device, dtype=torch.long)
    lut = {}
    return torch.tensor([lut.setdefault(str(s), len(lut)) for s in sid], dtype=torch.long, device=device)


def main():
    args = parse_args()
    out_dir = os.path.join(args.output_dir, args.run_name or default_run_name(args))
    os.makedirs(out_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(out_dir, "train.log"))])
    with open(os.path.join(out_dir, "args.json"), "w") as fh:
        json.dump(vars(args), fh, indent=2)
    logging.info("Args: %s", vars(args))
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tfm = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    ds = ThermalVisiblePairedDataset(args.thermal_root, args.visible_root, transform=tfm, num_subjects=args.num_subjects)
    logging.info("Dataset: %d pairs, %d subjects", len(ds), len({s for *_, s in ds.samples}))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        pin_memory=True, drop_last=True)

    model = torch.hub.load(args.model_repo, args.model_name, source="github", pretrained=True, trust_repo=True).to(device)
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    sched = cosine_with_warmup(opt, args.epochs * len(loader))
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    verifier = None
    if args.rec_prefix:
        from verification import BinVerifier
        verifier = BinVerifier(args.rec_prefix, args.val_targets.split(","), args.image_size)

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(os.path.join(out_dir, "tensorboard"))
    except ImportError:
        pass

    start_epoch, step = 0, 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, step = ck["epoch"] + 1, ck["step"]
        logging.info("Resumed from %s (epoch %d)", args.resume, start_epoch)

    def validate(tag):
        if verifier and verifier.sets:
            model.eval()
            res = verifier(model, device)
            logging.info("[%s] verification: %s", tag, {k: f"{m:.5f}+-{s:.5f}" for k, (m, s) in res.items()})
            if writer:
                for k, (m, _) in res.items():
                    writer.add_scalar(f"val/{k}", m, step)

    if start_epoch == 0:
        validate("baseline")

    for epoch in range(start_epoch, args.epochs):
        train_mode(model, args.freeze_mode)
        for bi, (xt, xv, sid) in enumerate(loader):
            xt, xv = xt.to(device, non_blocking=True), xv.to(device, non_blocking=True)
            ids = encode_ids(sid, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=args.amp):
                zt, zv = embed(model, xt), embed(model, xv)
                with torch.no_grad():
                    zv_teacher = embed(teacher, xv)
                l_nce = cross_modal_nce_loss(zt, zv, ids, args.temperature)
                l_pre = visible_preservation_loss(zv, zv_teacher)
                l_pair = cosine_pair_loss(zt, zv)
                loss = args.nce_weight * l_nce + args.preserve_weight * l_pre + args.pair_weight * l_pair
            scaler.scale(loss).backward()
            if args.grad_clip and args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1

            if step % 20 == 0:
                lr = opt.param_groups[0]["lr"]
                logging.info("epoch=%d/%d step=%d batch=%d/%d loss=%.5f nce=%.5f preserve=%.5f pair=%.5f lr=%.2e",
                             epoch + 1, args.epochs, step, bi + 1, len(loader),
                             loss.item(), l_nce.item(), l_pre.item(), l_pair.item(), lr)
                if writer:
                    for k, v in dict(loss=loss, nce=l_nce, preserve=l_pre, pair=l_pair).items():
                        writer.add_scalar(f"train/{k}", v.item(), step)
                    writer.add_scalar("train/lr", lr, step)

        validate(f"epoch {epoch + 1}")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "step": step, "args": vars(args)},
                   os.path.join(out_dir, "latest.pt"))

    torch.save(model.state_dict(), os.path.join(out_dir, "final.pt"))
    logging.info("Done. Backbone weights: %s", os.path.join(out_dir, "final.pt"))


if __name__ == "__main__":
    main()
