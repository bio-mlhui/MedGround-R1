"""Frozen MedCLIP-ViT region/phrase similarity for MedGround-R1, §2.3.

Weight layout, preprocessing and text pooling follow RyanWangZf/MedCLIP.
Use the Transformers backbones directly so that loading works with Qwen's
Transformers version, without MedCLIP's legacy CLIPFeatureExtractor or .cuda().
"""

import os
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.transforms.functional import to_tensor

from open_r1.grounding import extract_box


def _weights():
    path = os.environ.get("MEDCLIP_WEIGHTS")
    if path:
        return torch.load(path, map_location="cpu", weights_only=True)

    from filelock import FileLock

    # The official single-file archive extracts to pytorch_model.bin. Only
    # one torchrun worker may write it at a time on a shared filesystem.
    cache = Path(torch.hub.get_dir()) / "checkpoints" / "medclip-vit"
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache / "download.lock")):
        path = cache / "pytorch_model.bin"
        if path.is_file():
            return torch.load(path, map_location="cpu", weights_only=True)
        return torch.hub.load_state_dict_from_url(
            "https://storage.googleapis.com/pytrial/medclip-vit-pretrained.zip",
            model_dir=str(cache),
            file_name="medclip-vit-414b3ac515431c06018400ab2d83ee7307e314020cd4f6babbfdea4a58515725.zip",
            check_hash=True,
            map_location="cpu",
            weights_only=True,
        )


def _pixels(image):
    # MedCLIP pads to a black square before resizing and normalizing.
    size = max(224, *image.size)
    square = Image.new("L", (size, size))
    square.paste(image.convert("L"), ((size - image.width) // 2, (size - image.height) // 2))
    pixels = to_tensor(square.resize((224, 224), Image.Resampling.BICUBIC))
    return (pixels - 0.5862785803043838) / 0.27950088968644304


class _MedCLIPViT(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import BertConfig, BertModel, SwinConfig, SwinModel

        # The checkpoint contains both complete encoders and their projections.
        self.vision_model = nn.ModuleDict(
            {
                "model": SwinModel(SwinConfig()),
                "projection_head": nn.Linear(768, 512, bias=False),
            }
        )
        self.text_model = nn.ModuleDict(
            {
                "model": BertModel(BertConfig(vocab_size=28996)),
                "projection_head": nn.Linear(768, 512, bias=False),
            }
        )
        state = _weights()
        state.pop("logit_scale")  # Cosine similarity is independent of the learned temperature.
        state.pop("text_model.model.embeddings.position_ids", None)  # Now a non-persistent buffer.
        self.load_state_dict(state)

    def forward(self, pixels, tokens):
        visual = self.vision_model.model(pixel_values=pixels.expand(-1, 3, -1, -1))
        images = self.vision_model.projection_head(visual.pooler_output)
        hidden = self.text_model.model(**tokens, output_hidden_states=True).hidden_states
        # Pool layers 1, 2 and the last layer. Exclude padding so other
        # phrases in the batch cannot change the similarity of a given pair.
        features = (hidden[1] + hidden[2] + hidden[-1]) / 3
        mask = tokens["attention_mask"].unsqueeze(-1)
        texts = self.text_model.projection_head((features * mask).sum(1) / mask.sum(1))
        return F.cosine_similarity(images.float(), texts.float(), dim=-1)


@lru_cache(maxsize=1)
def _load_medclip(device):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
    model = _MedCLIPViT().requires_grad_(False).eval().to(device)
    return model, tokenizer


@torch.inference_mode()
def get_clip_score(images, texts):
    """Return one continuous cosine per aligned crop/text pair, in input order."""
    if len(images) != len(texts):
        raise ValueError("MedCLIP needs one referring expression per image.")
    if not images:
        return []
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    model, tokenizer = _load_medclip(device)
    pixels = torch.stack([_pixels(image) for image in images]).to(device)
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
    # GRPO normalizes small score differences within each group. Keep the
    # encoders in full precision even when the policy uses mixed precision.
    with torch.autocast(device_type=device.type, enabled=False):
        return model(pixels, tokens).tolist()


def medclip_reward(completions, image, phrase=None, problem=None, **kwargs):
    """Score only valid predicted ROIs. The trainer repeats each row for its generations."""
    texts = phrase if phrase is not None else problem
    if texts is None:
        raise ValueError("MedCLIP requires a phrase or problem for each completion.")
    if isinstance(image, (str, os.PathLike, Image.Image)):
        image = [image] * len(completions)
    if isinstance(texts, str):
        texts = [texts] * len(completions)

    rewards = [0.0] * len(completions)
    indices, crops, queries = [], [], []
    for i, (completion, source, text) in enumerate(zip(completions, image, texts, strict=True)):
        box = extract_box(completion)
        if box is None or not text:
            continue
        if isinstance(source, (str, os.PathLike)):
            with Image.open(source) as opened:
                source = opened.convert("RGB")
        x1, y1, x2, y2 = box
        x2, y2 = min(x2, source.width), min(y2, source.height)
        if x2 <= x1 or y2 <= y1:
            continue
        indices.append(i)
        crops.append(source.crop((x1, y1, x2, y2)))
        queries.append(text)

    for i, score in zip(indices, get_clip_score(crops, queries), strict=True):
        rewards[i] = score
    return rewards
