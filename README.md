# SynThermFace: Amplifying Limited Paired Data for Visible–Thermal Face Recognition via Synthetic Data Generation
This repository contains source code to reproduce the following paper:
```bibtex
@article{george2026synthermface,
  title={SynThermFace: Amplifying Limited Paired Data for Visible-Thermal Face Recognition via Synthetic Data Generation},
  author={George, Anjith and Unal, Adam and Marcel, S{\'e}bastien},
  journal={arXiv preprint arXiv:2609.10303},
  year={2026}
}
```
![](assets/synthermface_arch.png)

Project page: https://www.idiap.ch/paper/synthermface/

SynThermFace uses a small set of real visible–thermal pairs to train a visible-to-thermal generator. The generator then turns a large visible face dataset into paired visible / synthetic-thermal data. These pairs are used to adapt a pretrained visible face recognition model (EdgeFace) into a cross-spectral model with **PACT** (Preservation-Aware Cross-Spectral Tuning). Generation happens only during training: at test time, recognition is a single forward pass of the adapted EdgeFace.

## Download SynThermFace Dataset
The generated visible–synthetic thermal datasets can be downloaded directly from the [dataset page](https://www.idiap.ch/en/dataset/synthermface). With the downloaded data you can skip Steps 1–3 and go straight to [Step 4](#step-4-train-the-cross-spectral-model-with-pact).

## Overview
This repository covers the **Digi2Real-Synthetic-Thermal** setting of the paper (fully synthetic visible source):

1. Export the MCXFace VIS–THERMAL training pairs.
2. Fine-tune Qwen-Image-Edit-2511 with LoRA and an identity-preservation loss (visible → thermal).
3. Generate synthetic thermal counterparts for Digi2Real identities.
4. Adapt EdgeFace with PACT on the generated pairs.

## Installation
```sh
conda create -n SynThermFace python=3.10
conda activate SynThermFace

# Install requirements
pip install -r requirements.txt
```
We use [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) to fine-tune and run Qwen-Image-Edit-2511. It is not bundled with this repository. Clone and install it separately; the code was tested at commit `04da82c`:
```sh
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
git checkout 04da82c
pip install -e .
cd ..
```
The base models (`Qwen/Qwen-Image-Edit-2511`, `Qwen/Qwen-Image`, `Qwen/Qwen-Image-Edit`) are downloaded automatically by DiffSynth on first use. Set `DIFFSYNTH_MODEL_BASE_PATH` to choose where they are stored:
```sh
export DIFFSYNTH_MODEL_BASE_PATH=<path_to_model_cache>
```
EdgeFace-Base is loaded from torch.hub (`otroshi/edgeface`).

## Data
* **MCXFace**: after obtaining the MCXFace dataset, follow the preprocessing steps in [bob.paper.ijcb2025_xedgeface](https://gitlab.idiap.ch/bob/bob.paper.ijcb2025_xedgeface).
* **Digi2Real**: download it from the [Digi2Real project page](https://www.idiap.ch/en/scientific-research/data/digi2real). Expected layout: `<digi2real_path>/<subject_id>/<image>.jpg`, as listed in `assets/digi2real_1000ids.txt`.

## Step 1: Export MCXFace training pairs
```
python export_mcxface_pairs.py \
    --protocol_csv <mcxface_protocols>/VIS-THERMAL-split1/norm/train_world.csv \
    --h5_root      <mcxface_preprocessed_112> \
    --output_dir   <work>/mcxface_pairs
```
This writes 460 VIS/THERMAL pairs and `<work>/mcxface_pairs/pairs_vis_thermal.json`.

## Step 2: Train the visible-to-thermal generator
Single H100 (80 GB) in the paper.
```
accelerate launch train_generator.py \
  --dataset_base_path     <work>/mcxface_pairs \
  --dataset_metadata_path <work>/mcxface_pairs/pairs_vis_thermal.json \
  --data_file_keys "image,edit_image" \
  --extra_inputs "edit_image" \
  --max_pixels 12544 \
  --dataset_repeat 5 \
  --model_id_with_origin_paths "Qwen/Qwen-Image-Edit-2511:transformer/diffusion_pytorch_model*.safetensors,Qwen/Qwen-Image:text_encoder/model*.safetensors,Qwen/Qwen-Image:vae/diffusion_pytorch_model.safetensors" \
  --learning_rate 1e-4 \
  --num_epochs 25 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path <work>/generator_lora \
  --lora_base_model "dit" \
  --lora_target_modules "to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj,to_out.0,to_add_out,img_mlp.net.2,img_mod.1,txt_mlp.net.2,txt_mod.1" \
  --lora_rank 32 \
  --use_gradient_checkpointing \
  --dataset_num_workers 6 \
  --find_unused_parameters \
  --zero_cond_t \
  --id_weight 0.1 --id_sigma_max 0.5
```
The LoRA is saved after every epoch as `<work>/generator_lora/epoch-<k>.safetensors`. The paper's datasets were generated with `epoch-20.safetensors`.

## Step 3: Generate Digi2Real-Synthetic-Thermal
```
python generate_thermal.py \
    --lora        <work>/generator_lora/epoch-20.safetensors \
    --source_root <digi2real_path> \
    --output_root <work>/digi2real_thermal \
    --manifest    assets/digi2real_1000ids.txt
```
Each image takes about 10 s on an H100, so the 12,930 images need about 36 GPU-hours. Images that already exist are skipped, so a job can be resubmitted after a timeout. To split the work, run N jobs with `--shard i/N`, for i = 0…N−1.

Without `--manifest`, the script takes the first `--num_subjects` identities and samples `--images_per_subject` images per identity with a seeded RNG. Use this to build sets of other sizes.

## Step 4: Train the cross-spectral model with PACT
Single RTX 3090 in the paper (about 30 min).
```
python train_pact.py \
    --thermal_root <work>/digi2real_thermal \
    --visible_root <digi2real_path> \
    --num_subjects 1000 \
    --batch_size 128 --epochs 20 --lr 1e-5 --weight_decay 5e-4 \
    --temperature 0.07 --nce_weight 1.0 --preserve_weight 1.0 \
    --output_dir <work>/pact --run_name digi2real
```
The adapted EdgeFace backbone is saved as `<work>/pact/digi2real/final.pt` (a plain `state_dict`). Load it with:
```python
import torch
model = torch.hub.load("otroshi/edgeface", "edgeface_base", source="github", pretrained=True)
model.load_state_dict(torch.load("<work>/pact/digi2real/final.pt"))
```
Optional: pass `--rec_prefix <dir_with_bin_files> --val_targets lfw` to log verification accuracy after every epoch. Set `--nce_weight` / `--preserve_weight` to reproduce the loss-weight ablation (Table 2), and `--num_subjects` for the identity-scaling ablation (Table 3).

## Evaluation
Models are evaluated on the dev group of the MCXFace `VIS-THERMAL-split1` protocol: visible enrolment (`for_models.csv`) against thermal probes (`for_probes.csv`), reporting AUC, EER, VR@FAR and Rank-1 (Table 1). The cross-database results use the Tufts Face Database VIS–Thermal protocol from DVG-Face (Table 4).

## Contact
For questions or to report issues related to this repository, please contact anjith.george@idiap.ch.

## License
The code in this repository is released for non-commercial research and educational use only. See [LICENSES/LicenseRef-bmvc2026-synthermface.txt](LICENSES/LicenseRef-bmvc2026-synthermface.txt). `train_generator.py` is derived from DiffSynth-Studio and is distributed under the Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)). The licences of Qwen-Image, EdgeFace, MCXFace and Digi2Real apply to their respective models and data.
