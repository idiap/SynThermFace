# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute <contact@idiap.ch>
# SPDX-FileCopyrightText: Copyright © ModelScope / DiffSynth-Studio contributors
#
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileContributor: Anjith George <anjith.george@idiap.ch>

"""LoRA fine-tuning of Qwen-Image-Edit-2511 for visible-to-thermal translation, with identity loss.

Adapted from DiffSynth-Studio ``examples/qwen_image/model_training/train.py``
(https://github.com/modelscope/DiffSynth-Studio, Apache-2.0; tested at commit 04da82c).
Two things differ from the upstream script:
  * ``QwenImageTrainingModule.forward`` is replaced by
    ``id_loss.id_aware_forward``, which adds the identity loss (Eq. 4).
  * New CLI options: ``--id_weight``, ``--id_sigma_max``, ``--id_res``, ``--id_every``.

Launch with ``accelerate launch train_generator.py ...`` (full command in README.md). Set ``DIFFSYNTH_MODEL_BASE_PATH`` to choose where
DiffSynth downloads the base Qwen weights.
"""

import os
import argparse

import accelerate
import torch  # noqa: F401  (imported before diffsynth, as upstream)
from diffsynth.core import UnifiedDataset
from diffsynth.pipelines.qwen_image import QwenImagePipeline, ModelConfig
from diffsynth.diffusion import *  # noqa: F401,F403
from diffsynth.core.data.operators import *  # noqa: F401,F403

from id_loss import id_aware_forward

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class QwenImageTrainingModule(DiffusionTrainingModule):  # noqa: F405
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None, processor_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        resume_from_checkpoint=None, remove_prefix_in_ckpt=None,
        device="cpu",
        task="sft",
        zero_cond_t=False,
    ):
        super().__init__()
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, device=device)
        tokenizer_config = ModelConfig(model_id="Qwen/Qwen-Image", origin_file_pattern="tokenizer/") if tokenizer_path is None else ModelConfig(tokenizer_path)
        processor_config = ModelConfig(model_id="Qwen/Qwen-Image-Edit", origin_file_pattern="processor/") if processor_path is None else ModelConfig(processor_path)
        self.pipe = QwenImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config, processor_config=processor_config)
        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)
        self.resume_from_checkpoint(resume_from_checkpoint, remove_prefix_in_ckpt)

        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task,
        )

        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.zero_cond_t = zero_cond_t

    # SynThermFace: flow-matching + identity loss in one DiT pass.
    forward = id_aware_forward


def qwen_image_parser():
    parser = argparse.ArgumentParser(description="SynThermFace generator LoRA training (Qwen-Image-Edit-2511).")
    parser = add_general_config(parser)  # noqa: F405
    parser = add_image_size_config(parser)  # noqa: F405
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--processor_path", type=str, default=None)
    parser.add_argument("--zero_cond_t", default=False, action="store_true",
                        help="Special flag of Qwen-Image-Edit-2511; must be enabled for this model.")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true")
    # identity loss
    parser.add_argument("--id_weight", type=float, default=0.1, help="lambda_id in Eq. 4 (0 disables the identity loss).")
    parser.add_argument("--id_sigma_max", type=float, default=0.5, help="Apply L_id only when sigma < this value.")
    parser.add_argument("--id_res", type=int, default=256, help="Resolution of decoded images before the FR model.")
    parser.add_argument("--id_every", type=int, default=1, help="Apply L_id every N steps.")
    parser.add_argument("--id_fr_model", type=str, default="edgeface_base", help="EdgeFace torch.hub variant.")
    return parser


def main():
    args = qwen_image_parser().parse_args()
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=UnifiedDataset.default_image_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
        ),
        special_operator_map={
            "image": RouteByType(operator_map=[  # noqa: F405
                (str, ToAbsolutePath(args.dataset_base_path) >> LoadImage() >> ImageCropAndResize(args.height, args.width, args.max_pixels, 16, 16)),  # noqa: F405
                (list, SequencialProcess(ToAbsolutePath(args.dataset_base_path) >> LoadImage(convert_RGB=False, convert_RGBA=True) >> ImageCropAndResize(args.height, args.width, args.max_pixels, 16, 16))),  # noqa: F405
            ]),
        },
    )
    model = QwenImageTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        processor_path=args.processor_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        resume_from_checkpoint=args.resume_from_checkpoint,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        task=args.task,
        device="cpu" if (args.initialize_model_on_cpu or args.enable_model_cpu_offload) else accelerator.device,
        zero_cond_t=args.zero_cond_t,
    )
    model.id_cfg = dict(id_weight=args.id_weight, id_sigma_max=args.id_sigma_max,
                        id_res=args.id_res, id_every=args.id_every, fr_model=args.id_fr_model)
    model_logger = ModelLogger(args.output_path, remove_prefix_in_ckpt=args.remove_prefix_in_ckpt)  # noqa: F405
    launch_training_task(accelerator, dataset, model, model_logger, args=args)  # noqa: F405


if __name__ == "__main__":
    main()
