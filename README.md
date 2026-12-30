## MedGround-R1: Advancing Medical Image Grounding via Spatial-Semantic Rewarded Group Relative Policy Optimization
### [`MICCAI'25 Best Paper Shortlist`](https://arxiv.org/abs/2507.02994) | [`Datasets`](https://huggingface.co/datasets/huihuixu/mgr1-datasets) | [`Checkpoints`](https://huggingface.co/huihuixu/mgr1-ckpts) | [`BibTeX`](#citing)

This is the official implementation of MedGround-R1, which incorporates **[GRPO](open-r1-multimodal/src/open_r1/trainer/grpo_trainer.py#L359)** and **[MedCLIP semantic reward](open-r1-multimodal/src/open_r1/medclip_reward.py#L116)**. The paper reports state-of-the-art results on three medical grounding benchmarks without requiring CoT annotations.

## timeline
- [x] 2026/12/29 Add training and evaluation scripts for all three datasets
- [x] 2026/12/23 Finished an old BIG project
- [x] 2026/10/01 Gap another year, enrolled into HKU
- [x] 2025/10/23 Drop from Shanghai AI Lab
- [x] 2025/10/15 Drop from HKUST
- [x] 2025/09/24 upload the MS-CXR dataset
- [x] 2025/09/01 MICCAI'25 **best paper shortlist** 😊
- [x] 2025/08/10 MICCAI'25 spotlight
- [x] 2025/07/01 camera-ready paper uploaded to arXiv
- [x] 2025/05/10 MICCAI'25 early accept

## Items

1. **Installation for VLM-R1**

   Our repo is based on [VLM-R1](https://github.com/om-ai-lab/VLM-R1). Run the following commands from the repository root with CUDA, PyTorch and torchvision installed.

   ```bash
   python -m pip install transformers==4.49.0 accelerate==1.4.0 qwen-vl-utils==0.0.14 huggingface-hub==0.36.2 pillow
   export PYTHONPATH="$PWD/open-r1-multimodal/src${PYTHONPATH:+:$PYTHONPATH}"
   ```

2. **Installation for MedCLIP**

   Training downloads the [MedCLIP](https://github.com/RyanWangZf/MedCLIP) ViT weights on first use. To use a local copy, set `MEDCLIP_WEIGHTS` to the path of `pytorch_model.bin`.

3. <a name="datasets"></a>**Datasets**

   Run the commands for your chosen dataset from the repository root.

   [ChestX-ray8](https://huggingface.co/datasets/huihuixu/mgr1-datasets/tree/main/ChestX-ray8) | [Checkpoint](https://huggingface.co/huihuixu/mgr1-ckpts/tree/main/ChestX-ray8)

   ```bash
   hf download huihuixu/mgr1-datasets --repo-type dataset --include "ChestX-ray8/*" --local-dir datasets
   ```

   [M3D-RefSeg](https://huggingface.co/datasets/huihuixu/mgr1-datasets/tree/main/M3D-RefSeg) | [Checkpoint](https://huggingface.co/huihuixu/mgr1-ckpts/tree/main/M3D-RefSeg)

   ```bash
   hf download huihuixu/mgr1-datasets --repo-type dataset --include "M3D-RefSeg/*" --local-dir datasets
   ```

   [MS-CXR](https://huggingface.co/datasets/huihuixu/mgr1-datasets/tree/main/MS_CXR) | [Checkpoint](https://huggingface.co/huihuixu/mgr1-ckpts/tree/main/MS_CXR)

   Set `MEDRPG_ROOT` to your authorized MedRPG directory containing `data/` and `ln_data/`. The preparation script creates `datasets/MS_CXR/` and requires that this directory does not already exist.
   ```bash
   script=$(hf download huihuixu/mgr1-datasets MS_CXR/prepare_ms_cxr.py --repo-type dataset --quiet)
   python "$script" --src "$MEDRPG_ROOT" --output-root datasets
   ```

4. **Training**

   The following example uses 4 H100 80 GB GPUs: 
   ```bash
   python -m pip install -e ./open-r1-multimodal
   DATASET=ChestX-ray8 NPROC_PER_NODE=4 bash open-r1-multimodal/run_grpo_rec.sh
   ```

5. **Evaluation**

   Run the command for the dataset you prepared. The evaluation script downloads the corresponding checkpoint automatically.

   ```bash
   python test_rec_r1_med_qwen25.py ChestX-ray8
   python test_rec_r1_med_qwen25.py M3D-RefSeg
   python test_rec_r1_med_qwen25.py MS_CXR
   ```

   To evaluate your own model, append `--checkpoint open-r1-multimodal/output/MedGround-R1-ChestX-ray8` to the ChestX-ray8 command.

6. **Results and checkpoints**


| Backbone | Dataset | mIoU | Acc | ckpt |
| :----: | :----: | :----: | :----: | :----: | 
| Qwen2.5VL-7B | MS-CXR | 79.02 | 83.12 | [Hugging Face](https://huggingface.co/huihuixu/mgr1-ckpts/tree/main/MS_CXR) |
| Qwen2.5VL-7B | ChestX-ray8 | 53.12 | 62.18 | [Hugging Face](https://huggingface.co/huihuixu/mgr1-ckpts/tree/main/ChestX-ray8) |
| Qwen2.5VL-7B | M3D-RefSeg | 60.10 | 74.66 | [Hugging Face](https://huggingface.co/huihuixu/mgr1-ckpts/tree/main/M3D-RefSeg) |

## citing
```
@article{xu2025medground,
  title={Medground-r1: Advancing medical image grounding via spatial-semantic rewarded group relative policy optimization},
  author={Xu, Huihui and Nie, Yuanpeng and Wang, Hualiang and Chen, Ying and Li, Wei and Ning, Junzhi and Liu, Lihao and Wang, Hongqiu and Zhu, Lei and Liu, Jiyao and others},
  journal={arXiv preprint arXiv:2507.02994},
  year={2025}
}
```

## Acknowledgments
- Thanks [VLM-R1](https://github.com/om-ai-lab/VLM-R1) for the GRPO implementation.
- Thanks [MedCLIP](https://github.com/RyanWangZf/MedCLIP) for the MedCLIP implementation.
