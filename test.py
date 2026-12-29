import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

import dist
from dataloader.testdataset import TestDataset_LR
from models import build_var
from models.var import restore_dinov3
from myutils.wavelet_color_fix import adain_color_fix
from utils import arg_util
from utils.data_sampler import EvalDistributedSampler


def numpy_to_pil(images: np.ndarray):
    """
    Convert a numpy image or a batch of images to a PIL image.
    """
    if images.ndim == 3:
        images = images[None, ...]
    images = (images * 255).round().astype("uint8")
    if images.shape[-1] == 1:
        # special case for grayscale (single channel) images
        pil_images = [Image.fromarray(image.squeeze(), mode="L") for image in images]
    else:
        pil_images = [Image.fromarray(image) for image in images]

    return pil_images


def pt_to_numpy(images: torch.Tensor) -> np.ndarray:
    """
    Convert a PyTorch tensor to a NumPy image.
    """
    images = images.cpu().permute(0, 2, 3, 1).float().numpy()
    return images


def main(args: arg_util.Args):
    vae_ckpt = args.vae_model_path
    var_ckpt = args.var_test_path
    vae, var = build_var(
        V=4096,
        Cvae=32,
        ch=160,
        share_quant_resi=4,
        device=dist.get_device(),
        patch_nums=args.patch_nums,
        num_classes=1 + 1,
        depth=args.depth,
        shared_aln=args.saln,
        attn_l2_norm=args.anorm,
        flash_if_available=args.fuse,
        fused_if_available=args.fuse,
        init_adaln=args.aln,
        init_adaln_gamma=args.alng,
        init_head=args.hd,
        init_std=args.ini,
        train_mode="MaskGIT",
        mask_steps=args.mask_steps,
    )
    model_state = torch.load(var_ckpt, map_location='cpu', weights_only=True, mmap=True)['trainer']
    vae_state = (
        torch.load(vae_ckpt, map_location='cpu', weights_only=True)['vae'] if vae_ckpt else model_state['vae_local']
    )
    vae.load_state_dict(vae_state, strict=True)
    restore_dinov3(model_state['var_wo_ddp'], args.dino_path)
    var.load_state_dict(model_state['var_wo_ddp'], strict=True)
    del vae_state, model_state
    vae.eval()
    var.eval()

    testset_dir = args.input
    if os.path.isdir(os.path.join(testset_dir, 'LR')):
        folders = [testset_dir]
    else:
        folders = [
            os.path.join(testset_dir, name)
            for name in sorted(os.listdir(testset_dir))
            if os.path.isdir(os.path.join(testset_dir, name, 'LR'))
        ]
    if not folders:
        raise ValueError(f'No LR folders found under {testset_dir}')
    if (
        not args.output_name
        or args.output_name in ('.', '..', 'LR', 'HR')
        or os.path.basename(args.output_name) != args.output_name
    ):
        raise ValueError('Choose an output folder name distinct from LR and HR')
    for folder in folders:
        dataset_val = TestDataset_LR(folder, image_size=args.data_load_reso)
        ld_val = DataLoader(
            dataset_val,
            num_workers=0,
            pin_memory=True,
            batch_size=args.batch_size,
            sampler=EvalDistributedSampler(dataset_val, num_replicas=dist.get_world_size(), rank=dist.get_rank()),
            shuffle=False,
            drop_last=False,
        )
        output_name = os.path.join(folder, args.output_name)
        os.makedirs(output_name, exist_ok=True)
        for batch in tqdm(ld_val):
            lr_inp = batch["conditioning_pixel_values"].to(args.device, non_blocking=True)
            label_B = batch["label_B"].to(args.device, non_blocking=True)
            B = lr_inp.shape[0]
            with torch.inference_mode():
                with torch.autocast('cuda', enabled=torch.cuda.is_available(), dtype=torch.float16):
                    recon_B3HW = var.autoregressive_infer_cfg(
                        B=B, cfg=0, top_k=1, top_p=0.75, lr_inp=lr_inp, label_B=label_B
                    )

            images = numpy_to_pil(pt_to_numpy(recon_B3HW))
            for image, path in zip(images, batch['path']):
                validation_image = Image.open(path).convert("RGB").resize((512, 512))
                image = adain_color_fix(image, validation_image)
                image.save(os.path.join(output_name, os.path.basename(path)))


if __name__ == "__main__":
    args = arg_util.init_dist_and_get_args(stage="inference")
    try:
        main(args)
    finally:
        dist.finalize()
