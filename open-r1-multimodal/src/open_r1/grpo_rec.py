#!/usr/bin/env python3
# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import math
import os
import random
import re
from dataclasses import dataclass, field

import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset

# ----------------------- Fix the flash attention bug in the current version of transformers -----------------------
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLVisionFlashAttention2,
    apply_rotary_pos_emb_flashatt,
    flash_attn_varlen_func,
)
from transformers.utils import logging
from trl import GRPOConfig, ModelConfig, ScriptArguments, TrlParser, get_peft_config

from open_r1.grounding import QUESTION_TEMPLATE, completion_text, extract_box, iou
from open_r1.medclip_reward import medclip_reward
from open_r1.trainer import Qwen2VLGRPOTrainer

logger = logging.get_logger(__name__)


def custom_forward(
    self,
    hidden_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    rotary_pos_emb: torch.Tensor | None = None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    seq_length = hidden_states.shape[0]
    q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    if position_embeddings is None:
        logger.warning_once(
            "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
            "through `rotary_pos_emb` (2D tensor of RoPE theta values), to using externally computed "
            "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.54 `rotary_pos_emb` will be "
            "removed and `position_embeddings` will be mandatory."
        )
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        cos = emb.cos().float()
        sin = emb.sin().float()
    else:
        cos, sin = position_embeddings
        # Add this
        cos = cos.to(torch.float)
        sin = sin.to(torch.float)
    q, k = apply_rotary_pos_emb_flashatt(q.unsqueeze(0), k.unsqueeze(0), cos, sin)
    q = q.squeeze(0)
    k = k.squeeze(0)

    max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
    attn_output = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen).reshape(
        seq_length, -1
    )
    attn_output = self.proj(attn_output)
    return attn_output


Qwen2_5_VLVisionFlashAttention2.forward = custom_forward


# ----------------------- Main Script -----------------------
@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format', 'medclip'.
    """

    reward_funcs: list[str] = field(
        default_factory=lambda: ["accuracy", "format", "medclip"],
        metadata={"help": "List of reward functions. Possible values: 'accuracy', 'format', 'medclip'"},
    )
    max_pixels: int | None = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for the image"},
    )
    min_pixels: int | None = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image"},
    )
    image_root: str | None = field(
        default=".",
        metadata={"help": "Parent of the dataset folders in the image paths"},
    )


class LazySupervisedDataset(Dataset):
    def __init__(self, data_path: str, script_args: GRPOScriptArguments):
        self.script_args = script_args
        self.list_data_dict = []
        if data_path.endswith((".yaml", ".yml")):
            with open(data_path, encoding="utf-8") as file:
                datasets = yaml.safe_load(file)["datasets"]
        else:
            datasets = [{"json_path": data_path}]

        for data in datasets:
            json_path = data["json_path"]
            with open(json_path, encoding="utf-8") as file:
                if json_path.endswith(".jsonl"):
                    rows = [json.loads(line) for line in file if line.strip()]
                elif json_path.endswith(".json"):
                    rows = json.load(file)
                else:
                    raise ValueError(f"Unsupported file type: {json_path}")

            strategy = data.get("sampling_strategy", "all")
            if strategy != "all":
                name, count = strategy.split(":")
                n = math.ceil(int(count[:-1]) * len(rows) / 100) if count.endswith("%") else int(count)
                if name == "random":
                    random.shuffle(rows)
                elif name not in ("first", "end"):
                    raise ValueError(f"Unknown sampling strategy: {name}")
                rows = rows[-n:] if name == "end" and n else rows[:n]
            print(f"Loaded {len(rows)} samples from {json_path}")
            self.list_data_dict.extend(rows)

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i):
        example = self.list_data_dict[i]
        # Never silently substitute another patient's image when a file is missing.
        with Image.open(os.path.join(self.script_args.image_root, example["image"])) as opened:
            image = opened.convert("RGB")
        question = example["problem"]
        return {
            "image": image,
            "problem": question,
            "phrase": example.get("phrase") or question,
            "solution": example["solution"],
            "prompt": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": QUESTION_TEMPLATE.format(Question=question)},
                    ],
                }
            ],
        }


def iou_reward(completions, solution, **kwargs):
    return [float(iou(extract_box(c), target) > 0.5) for c, target in zip(completions, solution, strict=True)]


def format_reward(completions, **kwargs):
    pattern = r"<think>.*?</think>\s*<answer>.*?\{.*?\[.*?\].*?\}.*?</answer>"
    return [
        float(bool(re.fullmatch(pattern, completion_text(c), re.DOTALL)) and extract_box(c) is not None)
        for c in completions
    ]


reward_funcs_registry = {
    "accuracy": iou_reward,
    "format": format_reward,
    "medclip": medclip_reward,
}


def main(script_args, training_args, model_args):
    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]
    print("reward_funcs:", reward_funcs)

    # Load the dataset
    dataset = LazySupervisedDataset(script_args.dataset_name, script_args)

    trainer_cls = Qwen2VLGRPOTrainer
    # Initialize the GRPO trainer
    trainer = trainer_cls(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=None,
        peft_config=get_peft_config(model_args),
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
        torch_dtype=model_args.torch_dtype,
    )

    # Train and push the model to the Hub
    trainer.train()
    # trainer.train(resume_from_checkpoint=True)

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
