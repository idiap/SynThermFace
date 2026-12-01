# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: LicenseRef-bmvc2026-synthermface
#
# SPDX-FileContributor: Anjith George <anjith.george@idiap.ch>

"""Identity-preservation loss for Qwen-Image-Edit LoRA training (Sec. 3.1, Eq. 3-4).

``id_aware_forward`` replaces the ``forward`` of DiffSynth's ``QwenImageTrainingModule``.
It runs the DiT once per step and returns

    L = L_flow + lambda_id * L_id

* ``L_flow`` is DiffSynth's flow-matching SFT loss, computed inline so the velocity
  prediction can be reused.
* ``L_id = 1 - cos(f(I_hat_T), f(I_T))``, where ``f`` is a frozen EdgeFace-Base model.
  ``I_hat_T`` is the clean thermal image recovered from the noisy latent and the predicted
  velocity, then decoded by the VAE.
* The identity term is applied only at low-noise steps (sigma < ``id_sigma_max``), where
  ``I_hat_T`` is meaningful.

Training uses batch size 1, the DiffSynth default.
"""

import torch
import torch.nn.functional as F


class FaceIDLoss(torch.nn.Module):
    """Returns ``1 - cos`` between the FR embeddings of the predicted and reference images.

    Both inputs are in [-1, 1] and shaped (N, 3, H, W).
    """

    def __init__(self, fr_model, image_size=112, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
        super().__init__()
        self.fr = fr_model.eval()
        for p in self.fr.parameters():
            p.requires_grad_(False)
        self.image_size = image_size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def _embed(self, img_m1_1):
        x = F.interpolate(img_m1_1.float(), size=(self.image_size, self.image_size),
                          mode="bilinear", align_corners=False)
        x = (x * 0.5 + 0.5 - self.mean) / self.std
        with torch.autocast("cuda", enabled=False):
            emb = self.fr(x)
        if isinstance(emb, (tuple, list)):
            emb = emb[0]
        return F.normalize(emb.float(), dim=-1)

    def forward(self, pred_img, ref_img):
        e_pred = self._embed(pred_img)
        with torch.no_grad():
            e_ref = self._embed(ref_img)
        return (1.0 - (e_pred * e_ref).sum(dim=-1)).mean()


def build_edgeface(device, name="edgeface_base"):
    model = torch.hub.load("otroshi/edgeface", name, source="github", pretrained=True, trust_repo=True)
    return model.to(device).eval()


def _lazy_id_setup(self):
    if getattr(self, "_id_ready", False):
        return
    cfg = getattr(self, "id_cfg", {})
    dev = self.pipe.device
    self._id_loss = FaceIDLoss(build_edgeface(dev, cfg.get("fr_model", "edgeface_base"))).to(dev)
    self._id_weight = float(cfg.get("id_weight", 0.1))
    self._id_smax = float(cfg.get("id_sigma_max", 0.5))
    self._id_res = int(cfg.get("id_res", 256))
    self._id_every = int(cfg.get("id_every", 1))
    self._id_step = 0
    self._id_ready = True


def id_aware_forward(self, data, inputs=None):
    _lazy_id_setup(self)
    pipe = self.pipe
    sched = pipe.scheduler
    self._id_step += 1

    # --- pipeline inputs (edit path): target = thermal, condition = visible ---
    w, h = data["image"].size
    inputs_posi = {"prompt": data["prompt"]}
    inputs_nega = {"negative_prompt": ""}
    inputs_shared = {
        "input_image": data["image"],        # -> input_latents = VAE(thermal target)
        "edit_image": data["edit_image"],    # -> edit latents  = VAE(visible condition)
        "height": h, "width": w,
        "cfg_scale": 1,
        "zero_cond_t": True,                 # required for Qwen-Image-Edit-2511
        "use_gradient_checkpointing": True,
        "tiled": False, "tile_size": 128, "tile_stride": 64,
        "edit_image_auto_resize": True,
    }
    for unit in pipe.units:
        inputs_shared, inputs_posi, inputs_nega = pipe.unit_runner(
            unit, pipe, inputs_shared, inputs_posi, inputs_nega)

    x0 = inputs_shared["input_latents"]
    noise = inputs_shared["noise"]

    # --- timestep (index kept on CPU, where the scheduler tables live) ---
    idx = torch.randint(0, len(sched.timesteps), (1,))
    timestep = sched.timesteps[idx].to(x0.device)
    sigmas = getattr(sched, "sigmas", None)
    sigma = sigmas[idx].to(x0.device) if sigmas is not None else timestep.float() / 1000.0
    noisy = sched.add_noise(x0, noise, timestep)

    # --- single DiT forward -> velocity ---
    models = {n: getattr(pipe, n) for n in pipe.in_iteration_models}
    v_pred = pipe.model_fn(**models, **inputs_shared, **inputs_posi, latents=noisy, timestep=timestep)

    # --- flow-matching loss (mirrors DiffSynth FlowMatchSFTLoss) ---
    if hasattr(sched, "training_target"):
        target = sched.training_target(x0, noise, timestep)
        weight = sched.training_weight(timestep)
    else:
        target, weight = noise - x0, 1.0
    flow_loss = (weight * (v_pred.float() - target.float()) ** 2).mean()

    # --- identity loss at low noise ---
    id_loss = x0.new_zeros(())
    if self._id_weight > 0 and self._id_step % self._id_every == 0 and float(sigma) < self._id_smax:
        # Rectified flow: x_t = (1-s) x0 + s n, v = n - x0  =>  x0_hat = x_t - s * v
        x0_hat = noisy - sigma.view(-1, 1, 1, 1) * v_pred
        vae_dtype = next(pipe.vae.parameters()).dtype
        pred_px = pipe.vae.decode(x0_hat.to(dtype=vae_dtype), device=pipe.device, tiled=False).float()
        r = self._id_res
        pred_px = F.interpolate(pred_px, size=(r, r), mode="bilinear", align_corners=False).clamp(-1, 1)
        with torch.no_grad():
            gt_px = pipe.preprocess_image(data["image"]).to(pred_px.device)
            gt_px = F.interpolate(gt_px, size=(r, r), mode="bilinear", align_corners=False).clamp(-1, 1)
        id_loss = self._id_loss(pred_px, gt_px)

    loss = flow_loss + self._id_weight * id_loss

    if self._id_step % 50 == 0:
        print(f"[id_loss] step={self._id_step} sigma={float(sigma):.3f} "
              f"flow={float(flow_loss):.4f} id={float(id_loss):.4f}", flush=True)
    return loss
