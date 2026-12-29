#!/usr/bin/env python3
"""Evaluate Qwen2.5-VL on a MedGround-R1 split without saving patient-level logs."""

import argparse
import json
from pathlib import Path

from open_r1.grounding import QUESTION_TEMPLATE, extract_box, iou

SPLITS = {"MS_CXR": "cxr_test.json", "ChestX-ray8": "test.json", "M3D-RefSeg": "test.json"}


def evaluate(rows, predict):
    overlap = correct = 0
    for i, row in enumerate(rows):
        box = extract_box(predict(row))
        if i == 0:
            print("First predicted box:", box)
        score = iou(box, row["solution"])
        overlap += score
        correct += score > 0.5
    return {"count": len(rows), "miou": 100 * overlap / len(rows), "accuracy": 100 * correct / len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SPLITS)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--checkpoint", help="Local checkpoint folder. Defaults to the corresponding HF experiment.")
    parser.add_argument("--limit", type=int, help="Run only the first N examples.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    annotations = args.data_root / args.dataset / SPLITS[args.dataset]
    if not annotations.is_file():
        parser.error(f"Missing {annotations}. Follow the dataset preparation steps in README.md.")
    rows = json.loads(annotations.read_text(encoding="utf-8"))[: args.limit]
    if not rows:
        parser.error(f"No examples in {annotations}")

    import torch
    from huggingface_hub import snapshot_download
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if not torch.cuda.is_available():
        parser.error("Evaluation requires a CUDA GPU.")
    checkpoint = args.checkpoint
    if not checkpoint:
        root = snapshot_download("huihuixu/mgr1-ckpts", allow_patterns=[f"{args.dataset}/*"])
        checkpoint = Path(root) / args.dataset

    processor = AutoProcessor.from_pretrained(checkpoint)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa"
    ).eval()

    @torch.inference_mode()
    def predict(row):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(args.data_root / row["image"])},
                    {"type": "text", "text": QUESTION_TEMPLATE.format(Question=row["problem"])},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = processor(text=[text], images=images, videos=videos, return_tensors="pt").to(model.device)
        generated = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        answer = generated[:, inputs.input_ids.shape[1] :]
        return processor.batch_decode(answer, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    metrics = evaluate(rows, predict)
    print(
        f"{args.dataset} ({metrics['count']} examples)  mIoU {metrics['miou']:.2f}%  "
        f"Acc@IoU>0.5 {metrics['accuracy']:.2f}%"
    )


if __name__ == "__main__":
    main()
