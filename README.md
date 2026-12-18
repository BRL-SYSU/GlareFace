# GlareFace

<!-- Paper title and badges -->

<!-- Method overview figure -->

<!-- Abstract -->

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
| FFHQ | `trainset/HR/`, `valset/HR/` | [FFHQ](https://github.com/nvlabs/ffhq-dataset) |
| CelebA | `testset/celeba_512_test/{LR,HR}/` | TODO |
| LFW-Test | `testset/lfw-test/LR/` | TODO |
| Wider-Test | `testset/wider-test/LR/` | TODO |

## Checkpoints

Place the files in `checkpoints/`. Inference only requires `GlareFace.pth`.

| File | Description | Download |
| --- | --- | --- |
| `VARSR_C2I.pth` | VAR initialization | [VARSR](https://huggingface.co/qyp2000/VARSR) |
| `VAR_face.pth` | Stage I checkpoint | TODO |
| `GlareFace.pth` | Stage II checkpoint | TODO |
| `vqvae_finetuned.pth` | VQ-VAE finetuned on FFHQ | TODO |
| `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` | DINOv3 | [DINOv3](https://github.com/facebookresearch/dinov3) |
| `ffhq_stats.npz` | FFHQ reference statistics for FID | TODO |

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

<!-- BibTeX -->
