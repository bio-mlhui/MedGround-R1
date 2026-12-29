import json
import os

import pytest
import torch
from open_r1 import medclip_reward as clip
from open_r1.grounding import extract_box, iou
from open_r1.grpo_rec import (
    GRPOScriptArguments,
    LazySupervisedDataset,
    format_reward,
    iou_reward,
    reward_funcs_registry,
)
from PIL import Image

from test_rec_r1_med_qwen25 import evaluate


def chat(box):
    return [{"role": "assistant", "content": f'<think>[3,4,5,6]</think><answer>{{"bbox": {box}}}</answer>'}]


def test_region_alignment(monkeypatch, tmp_path):
    image = Image.new("RGB", (20, 10), "black")
    image.paste("white", (10, 0, 20, 10))
    image.save(tmp_path / "example.png")

    def scores(crops, texts):
        assert [crop.size for crop in crops] == [(10, 10), (10, 5)]
        assert [crop.getpixel((0, 0)) for crop in crops] == [(0, 0, 0), (255, 255, 255)]
        assert texts == ["left", "right"]
        return [-0.12, 0.47]

    monkeypatch.setattr(clip, "get_clip_score", scores)
    results = reward_funcs_registry["medclip"](
        completions=[chat("[0,0,10,10]"), "invalid", chat("[ 10, 5, 80, 14 ]")],
        image=[image, image, tmp_path / "example.png"],
        phrase=["left", "ignored", "right"],
        problem=["instruction"] * 3,
        solution=[[0, 0, 1, 1]] * 3,
    )
    assert results == [-0.12, 0.0, 0.47]


def test_invalid_answers_do_not_load_model(monkeypatch):
    monkeypatch.setattr(clip, "_load_medclip", lambda *_: pytest.fail("unexpected weight load"))
    completions = ["<think>[1,2,3,4]</think>", chat("[9,2,2,9]"), chat("[0,1,1,1]"), chat("[44,4,50,5]"), []]
    assert clip.medclip_reward(completions, Image.new("L", (10, 10)), problem="opacity") == [0] * len(completions)
    assert clip.get_clip_score([], []) == []
    with pytest.raises(ValueError):
        clip.get_clip_score([], ["extra"])


def test_rewards_and_eval_use_same_pixels():
    good, half, bad = chat("[0,0,2,1]"), chat("[0,0,1,1]"), chat("[0,0,0,0]")
    assert extract_box(good) == (0, 0, 2, 1)
    assert extract_box({"content": "<answer>[1,2,4,5]</answer>"}) == (1, 2, 4, 5)
    assert iou(extract_box(half), (0, 0, 2, 1)) == 0.5
    targets = [[0, 0, 2, 1]] * 3
    assert iou_reward([good, half, bad], targets) == [1, 0, 0]
    assert format_reward([good, half, bad]) == [1, 1, 0]
    rows = [{"solution": box, "prediction": pred} for box, pred in zip(targets, (good, half, bad))]
    metrics = evaluate(rows, lambda row: row["prediction"])
    assert metrics == pytest.approx({"count": 3, "miou": 50, "accuracy": 100 / 3})


def test_dataset_and_trainer_kwargs(tmp_path, monkeypatch):
    image = Image.new("L", (20, 20))
    image.save(tmp_path / "image.png")
    row = {"image": "image.png", "problem": "Locate x.", "phrase": "x", "solution": [1, 2, 3, 4]}
    data = tmp_path / "train.json"
    data.write_text(json.dumps([row]))
    args = GRPOScriptArguments(dataset_name=str(data), image_root=str(tmp_path))
    assert args.reward_funcs == ["accuracy", "format", "medclip"]
    dataset = LazySupervisedDataset(str(data), args)
    sample = dataset[0]
    assert sample["phrase"] == "x"
    assert row["problem"] in sample["prompt"][0]["content"][1]["text"]
    kwargs = {key: [value] * 2 for key, value in sample.items() if key != "prompt"}
    monkeypatch.setattr(clip, "get_clip_score", lambda images, texts: [0.2, 0.6])
    answers = [chat("[1,2,3,4]"), chat("[5,6,7,8]")]
    assert clip.medclip_reward(answers, **kwargs) == [0.2, 0.6]
    (tmp_path / "image.png").unlink()
    with pytest.raises(FileNotFoundError):
        dataset[0]


@pytest.mark.skipif(not os.environ.get("MEDCLIP_WEIGHTS"), reason="Set MEDCLIP_WEIGHTS for pretrained inference")
def test_pretrained_medclip(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    image = Image.new("L", (400, 200))
    image.paste(255, (200, 0, 400, 200))
    scores = clip.medclip_reward([chat("[0,0,200,200]"), chat("[200,0,400,200]")], image, phrase="Atelectasis")
    assert all(-1 <= score <= 1 for score in scores)
    assert scores[0] != scores[1]
    pair = clip.get_clip_score([image.crop((0, 0, 200, 200)), image], ["Atelectasis", "opacity in the left lung"])
    assert scores[0] == pytest.approx(pair[0], abs=1e-5)
    model, _ = clip._load_medclip(torch.device("cpu"))
    assert not model.training and not any(p.requires_grad for p in model.parameters())
