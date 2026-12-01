# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: LicenseRef-bmvc2026-synthermface
#
# SPDX-FileContributor: Anjith George <anjith.george@idiap.ch>

"""Export paired MCXFace VIS/<MODALITY> training images and build the DiffSynth metadata JSON.

Stage 0 of SynThermFace: the generator LoRA is trained only on the *training* split
(``norm/train_world.csv``) of the MCXFace ``VIS-THERMAL-split1`` protocol. Identities
in the dev split are never seen by the generator.

Inputs
------
* ``--protocol_csv``: ``<protocol>/norm/train_world.csv`` (columns PATH, REFERENCE_ID, MODALITY, ...).
* ``--h5_root``: root of the MCXFace images, pre-aligned and cropped to 112x112 and stored as
  ``<PATH>.h5`` with a single dataset ``array`` of shape (C, H, W).

Outputs
-------
* ``<output_dir>/<PATH>.png`` for each training image.
* ``<output_dir>/pairs_vis_<modality>.json``: one entry per spatially registered pair::

      {"image": "<thermal png>", "edit_image": "<visible png>", "prompt": "..."}

  The paths are relative to ``<output_dir>``, which is passed to DiffSynth as ``--dataset_base_path``.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image

from prompts import translation_prompt


def h5_to_pil(path: Path) -> Image.Image:
    with h5py.File(path, "r") as f:
        arr = f["array"][:]
    if arr.ndim == 3 and arr.shape[0] in (1, 3):  # CHW -> HWC
        arr = arr.transpose(1, 2, 0)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[:, :, 0]
    # Same conversion as used for the paper (plain cast, no rescaling).
    return Image.fromarray(arr.astype(np.uint8))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol_csv", required=True, help="MCXFace VIS-THERMAL-split1/norm/train_world.csv")
    ap.add_argument("--h5_root", required=True, help="Root of preprocessed 112x112 MCXFace .h5 files")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--modality", default="THERMAL", help="Target modality (THERMAL in the paper)")
    args = ap.parse_args()

    out = Path(args.output_dir)
    df = pd.read_csv(args.protocol_csv)
    df = df[df["MODALITY"].isin(["VIS", args.modality])]

    for rel in df["PATH"]:
        dst = out / f"{rel}.png"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        h5_to_pil(Path(args.h5_root) / f"{rel}.h5").save(dst)

    # VIS and target files of the same capture differ only in the modality folder.
    prompt = translation_prompt(args.modality)
    payload, missing = [], 0
    for rel in df.loc[df["MODALITY"] == "VIS", "PATH"]:
        tgt = rel.replace("/VIS/", f"/{args.modality}/")
        if (out / f"{tgt}.png").exists():
            payload.append({"image": f"{tgt}.png", "edit_image": f"{rel}.png", "prompt": prompt})
        else:
            missing += 1

    json_path = out / f"pairs_vis_{args.modality.lower()}.json"
    json_path.write_text(json.dumps(payload, indent=2))
    print(f"{len(payload)} pairs written to {json_path} ({missing} VIS images without a {args.modality} pair)")


if __name__ == "__main__":
    main()
