# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: LicenseRef-bmvc2026-synthermface
#
# SPDX-FileContributor: Anjith George <anjith.george@idiap.ch>

"""Generate synthetic thermal counterparts for a visible face dataset (stage 2).

Input layout (Digi2Real, CASIA-WebFace, ...), with 112x112 aligned crops:

    <source-root>/<subject_id>/<image>.jpg

Output layout, which ``train_pact.py`` reads directly:

    <output-root>/<subject_id>/<image>_thermal.jpg

Which visible images get translated
-----------------------------------
* ``--manifest FILE``: one ``<subject_id>/<image>.jpg`` per line. To reproduce the paper's
  Digi2Real-Synthetic-Thermal set, use ``assets/digi2real_1000ids.txt``.
* Otherwise, the first ``--num_subjects`` subject IDs are taken in numeric order. For each
  subject, ``--images_per_subject`` files are drawn with replacement. The draw uses an RNG
  seeded by md5(seed, subject_id), so it is the same on every run; duplicate draws are skipped.

Images that already exist are skipped, so a job can be restarted after a timeout.
Use ``--shard i/n`` to split the work across ``n`` GPUs or jobs.
"""

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np

from prompts import translation_prompt

IMG_EXTS = (".jpg", ".jpeg", ".png")


def _sid_key(s):
    return (0, int(s)) if s.isdigit() else (1, s)


def subject_rng(seed, subject_id):
    h = hashlib.md5(f"{seed}_{subject_id}".encode()).hexdigest()
    return np.random.default_rng(int(h, 16) % (2 ** 32))


def select_sources(args):
    src = Path(args.source_root)
    if args.manifest:
        rels = [l.strip() for l in Path(args.manifest).read_text().splitlines() if l.strip()]
        return [src / r for r in rels]

    sids = sorted((p.name for p in src.iterdir() if p.is_dir()), key=_sid_key)
    if args.num_subjects:
        sids = sids[: args.num_subjects]
    out = []
    for sid in sids:
        files = sorted(f for f in (src / sid).iterdir() if f.suffix.lower() in IMG_EXTS)
        if not files:
            continue
        pick = subject_rng(args.seed, sid).choice(len(files), size=args.images_per_subject, replace=True)
        out.extend(files[i] for i in dict.fromkeys(pick.tolist()))  # dedupe, keep order
    return out


def dest_for(src_file: Path, args) -> Path:
    rel = src_file.relative_to(args.source_root)
    return Path(args.output_root) / rel.parent / f"{rel.stem}_thermal.jpg"


def load_pipeline(lora_path, device="cuda"):
    import torch
    from diffsynth.pipelines.qwen_image import QwenImagePipeline, ModelConfig

    pipe = QwenImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[
            ModelConfig(model_id="Qwen/Qwen-Image-Edit-2511", origin_file_pattern="transformer/diffusion_pytorch_model*.safetensors"),
            ModelConfig(model_id="Qwen/Qwen-Image", origin_file_pattern="text_encoder/model*.safetensors"),
            ModelConfig(model_id="Qwen/Qwen-Image", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
        ],
        tokenizer_config=None,
        processor_config=ModelConfig(model_id="Qwen/Qwen-Image-Edit", origin_file_pattern="processor/"),
    )
    pipe.load_lora(pipe.dit, lora_path)
    return pipe


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lora", required=True, help="Generator LoRA, e.g. <output_path>/epoch-20.safetensors")
    ap.add_argument("--source_root", required=True, help="Visible dataset root (<sid>/<img>.jpg)")
    ap.add_argument("--output_root", required=True)
    ap.add_argument("--manifest", default=None, help="Explicit list of <sid>/<img> to translate")
    ap.add_argument("--num_subjects", type=int, default=1000)
    ap.add_argument("--images_per_subject", type=int, default=20)
    ap.add_argument("--seed", type=int, default=123, help="Sampling seed and diffusion seed")
    ap.add_argument("--steps", type=int, default=20, help="Denoising steps")
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--modality", default="THERMAL")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th image starting at i")
    args = ap.parse_args()

    sources = select_sources(args)
    i, n = map(int, args.shard.split("/"))
    sources = sources[i::n]
    todo = [(s, dest_for(s, args)) for s in sources]
    todo = [(s, d) for s, d in todo if not d.exists()]
    print(f"{len(sources)} images in shard {args.shard}; {len(todo)} remaining")
    if not todo:
        return

    from PIL import Image

    pipe = load_pipeline(args.lora)
    prompt = translation_prompt(args.modality)
    for k, (s, d) in enumerate(todo, 1):
        t0 = time.time()
        img = pipe(
            prompt,
            edit_image=[Image.open(s).convert("RGB")],
            seed=args.seed,
            num_inference_steps=args.steps,
            height=args.size,
            width=args.size,
            zero_cond_t=True,
        )
        img = img if isinstance(img, Image.Image) else img.images[0]
        d.parent.mkdir(parents=True, exist_ok=True)
        tmp = d.with_name(d.stem + ".tmp.jpg")
        img.save(tmp)
        os.replace(tmp, d)  # atomic: no half-written files on restart
        print(f"[{k}/{len(todo)}] {s} -> {d} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
