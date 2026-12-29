# GLARE-Face: Global-to-Local DINO-Guided Visual Autoregressive Blind Face Restoration

[![arXiv:2612.32835](https://img.shields.io/badge/arXiv-2612.32835-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.32835)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Model-FFD21E)](https://huggingface.co/htfth/GlareFace)

<!--
[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-235789)](AAAI_PAPER_URL)
-->

![GLARE-Face framework figure](assets/GlareFace-framework.png)

Blind Face Restoration (BFR) is inherently ill-posed, requiring effective auxiliary guidance to recover faithful high-frequency details. Although Visual Autoregressive (VAR) models excel at coarse-to-fine image generation, their potential for BFR remains largely unexplored. Directly adapting VAR to BFR faces two critical issues: (1) prediction errors propagate and accumulate across scales, making restoration prone to collapse under severe degradations; and (2) parallel token prediction within each scale overlooks local spatial dependencies, resulting in structural inconsistencies. To address these issues, we propose GLARE-Face, a global-to-local DINO-guided VAR framework with a context-aware masked autoregressive refiner at each scale. Specifically, global DINO features guide coarse-to-fine inter-scale generation, while local DINO features provide context-aware initialization for masked tokens, enabling the refiner to better capture intra-scale spatial dependencies and reduce prediction ambiguity. Extensive experiments on synthetic and real-world datasets verify the effectiveness of our method.

---

## Directory layout

```text
GlareFace/
├── models/
│   ├── var.py                       # VAR backbone and local DINO mask predictor
│   ├── basic_var.py                 # Transformer blocks and attention
│   ├── vqvae.py                     # VQ-VAE tokenizer and decoder
│   ├── basic_vae.py                 # Encoder and decoder blocks
│   └── quant.py                     # Multi-scale vector quantization
├── dinov3/                          # DINOv3 feature extractor
├── dataloader/
│   ├── ffhq_blind_dataset.py        # Face degradation pipeline
│   ├── ffhq_blind_dataset.yml       # Dataset and degradation settings
│   └── testdataset.py               # Test datasets
├── utils/
│   ├── arg_util.py                  # Training and inference options
│   └── mask_utils.py                # Mask sampling and refinement schedule
├── train.py                         # Stage 1 training
├── trainer.py                       # VAR trainer
├── finetune_sampler.py              # Stage 2 training
├── mp_trainer.py                    # Mask predictor trainer
├── test.py                          # Inference
└── cal_metrics.py                   # Evaluation
```

## Data

| Dataset | Directory | Download |
| --- | --- | --- |
| FFHQ | `trainset/HR/` | [FFHQ](https://github.com/nvlabs/ffhq-dataset) |
| CelebA | `valset/HR/`, `testset/celeba_512_test/{LR,HR}/` | [HQ](https://huggingface.co/datasets/htfth/GlareFace/resolve/main/CelebA-HQ.zip), [Mild](https://huggingface.co/datasets/htfth/GlareFace/resolve/main/CelebA-mild.zip), [Moderate](https://huggingface.co/datasets/htfth/GlareFace/resolve/main/CelebA-moderate.zip), [Heavy](https://huggingface.co/datasets/htfth/GlareFace/resolve/main/CelebA-heavy.zip) |
| LFW-Test | `testset/LFW-Test/LR/` | [LFW-Test.zip](https://huggingface.co/datasets/htfth/GlareFace/resolve/main/LFW-Test.zip) |
| Wider-Test | `testset/Wider-Test/LR/` | [Wider-Test.zip](https://huggingface.co/datasets/htfth/GlareFace/resolve/main/Wider-Test.zip) |

## Checkpoints

Place the files in `checkpoints/`.

| File | Description | Download |
| --- | --- | --- |
| `VARSR_C2I.pth` | VAR initialization | [VARSR](https://huggingface.co/qyp2000/VARSR) |
| `VAR_face.pth` | Stage I checkpoint | [Hugging Face](https://huggingface.co/htfth/GlareFace/resolve/main/VAR_face.pth) |
| `GlareFace.pth` | Stage II checkpoint | [Hugging Face](https://huggingface.co/htfth/GlareFace/resolve/main/GlareFace.pth) |
| `vqvae_finetuned.pth` | VQ-VAE finetuned on FFHQ | [Hugging Face](https://huggingface.co/htfth/GlareFace/resolve/main/vqvae_finetuned.pth) |
| `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` | DINOv3 | [DINOv3](https://github.com/facebookresearch/dinov3) |
| `ffhq_stats.npz` | FFHQ reference statistics for FID | [Hugging Face](https://huggingface.co/htfth/GlareFace/resolve/main/ffhq_stats.npz) |

## Environment

```bash
conda create -n glareface python=3.10 -y
conda activate glareface
pip install -r requirements.txt
```

## Quick start

### 1. Training

```bash
# Stage 1 — Fine-tune the VAR backbone for BFR
torchrun --standalone --nproc_per_node=4 train.py \
    --batch_size 6 --ep 50 --tblr 5e-5 \
    --wandb_flag=True --exp_name VAR_face

# Stage 2 — GlareFace mask predictor
torchrun --standalone --nproc_per_node=4 finetune_sampler.py \
    --var_pretrain_path checkpoints/VAR_face.pth \
    --batch_size 12 --ep 50 --tblr 5e-5 --wandb_flag=True --exp_name GlareFace
```

### 2. Inference

```bash
python test.py --input testset/celeba_512_test --var_test_path checkpoints/GlareFace.pth --mask_steps 0 4 4 4 2 2 2 0 0 0
```

### 3. Evaluation

```bash
python cal_metrics.py --pred_dir testset/celeba_512_test/GlareFace \
    --has_gt --gt_dir testset/celeba_512_test/HR
```

## Acknowledgements

We thank the authors of [VAR](https://github.com/FoundationVision/VAR), [VARSR](https://github.com/quyp2000/VARSR), [DINOv3](https://github.com/facebookresearch/dinov3) and [BasicSR](https://github.com/XPixelGroup/BasicSR) for sharing their work.

## Citation

```bibtex
@misc{hu2026glarefaceglobaltolocaldinoguidedvisual,
      title={GLARE-Face: Global-to-Local DINO-Guided Visual Autoregressive Blind Face Restoration},
      author={Tingfeng Hu and Feixiang He and Wenzhe Zhen and Shuiwang Li and Dan Zeng},
      year={2026},
      eprint={2612.32835},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.32835},
}
```
