from contextlib import ExitStack
from typing import Tuple
from unittest.mock import patch

import torch.nn as nn

from utils.mask_utils import DEFAULT_MASK_STEPS

from .quant import VectorQuantizer2 as VectorQuantizer2
from .var import VAR_RoPE
from .vqvae import VQVAE


def build_var(
    # Shared args
    device,
    patch_nums=(1, 2, 3, 4, 6, 9, 13, 18, 24, 32),  # 10 steps by default
    # VQVAE args
    V=4096,
    Cvae=32,
    ch=160,
    share_quant_resi=4,
    # VAR args
    num_classes=2,
    depth=24,
    shared_aln=False,
    attn_l2_norm=True,
    flash_if_available=True,
    fused_if_available=True,
    init_adaln=0.5,
    init_adaln_gamma=1e-5,
    init_head=0.02,
    init_std=-1,  # init_std < 0: automated
    train_mode="VAR",
    mask_steps=DEFAULT_MASK_STEPS,
    dino_path=None,
) -> Tuple[VQVAE, VAR_RoPE]:
    heads = depth
    width = depth * 64
    dpr = 0.1 * depth / 24

    # Skip default initialization only while constructing the model.
    with ExitStack() as stack:
        for clz in (
            nn.Linear,
            nn.LayerNorm,
            nn.BatchNorm2d,
            nn.SyncBatchNorm,
            nn.Conv1d,
            nn.Conv2d,
            nn.ConvTranspose1d,
            nn.ConvTranspose2d,
        ):
            stack.enter_context(patch.object(clz, 'reset_parameters', lambda self: None))
        # build models
        vae_local = VQVAE(
            vocab_size=V,
            z_channels=Cvae,
            ch=ch,
            test_mode=True,
            share_quant_resi=share_quant_resi,
            v_patch_nums=patch_nums,
        ).to(device)
        var_wo_ddp = VAR_RoPE(
            vae_local=vae_local,
            num_classes=num_classes,
            depth=depth,
            embed_dim=width,
            num_heads=heads,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=dpr,
            norm_eps=1e-6,
            shared_aln=shared_aln,
            attn_l2_norm=attn_l2_norm,
            patch_nums=patch_nums,
            flash_if_available=flash_if_available,
            fused_if_available=fused_if_available,
            training_mode=train_mode,
            mask_steps=mask_steps,
        ).to(device)
        var_wo_ddp.init_weights(
            init_adaln=init_adaln,
            init_adaln_gamma=init_adaln_gamma,
            init_head=init_head,
            init_std=init_std,
            dino_path=dino_path,
        )

    return vae_local, var_wo_ddp
