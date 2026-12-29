import math
from functools import partial
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torchvision.transforms import v2

import dist
from dinov3.models.vision_transformer import vit_large
from models.basic_var import AdaLNBeforeHead, AdaLNSelfAttn_RoPE, precompute_freqs_cis
from models.helpers import sample_with_top_k_top_p_
from models.vqvae import VQVAE, VectorQuantizer2
from utils.mask_utils import DEFAULT_MASK_STEPS, Scheduler, normalize_mask_steps


class SharedAdaLin(nn.Linear):
    def forward(self, cond_BD):
        C = self.weight.shape[0] // 6
        return super().forward(cond_BD).view(-1, 1, 6, C)  # B16C


class ControlNetConditioningEmbedding(nn.Module):
    def __init__(
        self,
        conditioning_embedding_channels: int,
        conditioning_channels: int = 3,
        block_out_channels: Tuple[int] = (128, 256, 512, 1024),
    ):
        super().__init__()

        self.conv_in = nn.Conv2d(conditioning_channels, block_out_channels[0], kernel_size=3, padding=1)

        self.blocks = nn.ModuleList([])

        for i in range(len(block_out_channels) - 1):
            channel_in = block_out_channels[i]
            channel_out = block_out_channels[i + 1]
            self.blocks.append(nn.Conv2d(channel_in, channel_in, kernel_size=3, padding=1))
            self.blocks.append(nn.Conv2d(channel_in, channel_out, kernel_size=3, padding=1, stride=2))

        self.conv_out = nn.Conv2d(block_out_channels[-1], conditioning_embedding_channels, kernel_size=3, padding=1)

    def forward(self, conditioning):
        embedding = self.conv_in(conditioning)
        embedding = F.silu(embedding, inplace=True)

        for block in self.blocks:
            embedding = block(embedding)
            embedding = F.silu(embedding, inplace=True)

        embedding = self.conv_out(embedding)

        return embedding


def restore_dinov3(var_state, dino_path):
    # Older checkpoints already contain the frozen backbone.
    if any(key.startswith('dinov3.') for key in var_state):
        return
    weights = torch.load(dino_path, map_location='cpu', weights_only=True)
    var_state.update({f'dinov3.{key}': value for key, value in weights.items()})


def load_dinov3(dino_path):
    model = vit_large(
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        layerscale_init=1e-5,
        norm_layer="layernormbf16",
        n_storage_tokens=4,
        mask_k_bias=True,
    )
    if dino_path:
        model.load_state_dict(torch.load(dino_path, map_location="cpu", weights_only=True))
    return model.to(dist.get_device())


def make_transform(resize_size: int | list[int] = 768):
    to_tensor = v2.ToImage()
    resize = v2.Resize((resize_size, resize_size), antialias=True)
    to_float = v2.ToDtype(torch.float32, scale=True)
    normalize = v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    return v2.Compose([to_tensor, resize, to_float, normalize])


class VAR_RoPE(nn.Module):
    def __init__(
        self,
        vae_local: VQVAE,
        num_classes=1000,
        depth=16,
        embed_dim=1024,
        num_heads=16,
        mlp_ratio=4.0,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_eps=1e-6,
        shared_aln=False,
        attn_l2_norm=False,
        patch_nums=(1, 2, 3, 4, 6, 9, 13, 18, 24, 32),  # 10 steps by default
        flash_if_available=True,
        fused_if_available=True,
        training_mode="VAR",
        mask_steps=DEFAULT_MASK_STEPS,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.Cvae, self.V = vae_local.Cvae, vae_local.vocab_size
        self.depth, self.C, self.D, self.num_heads = depth, embed_dim, embed_dim, num_heads

        self.patch_nums: Tuple[int] = patch_nums
        self.L = sum(pn**2 for pn in self.patch_nums)
        self.first_l = self.patch_nums[-1] ** 2 + 1
        self.context_token = context_token = self.first_l
        self.num_stages_minus_1 = len(self.patch_nums) - 1
        self.rng = torch.Generator(device=dist.get_device())
        quant: VectorQuantizer2 = vae_local.quantize
        self.vae_proxy: Tuple[VQVAE] = (vae_local,)
        self.vae_quant_proxy: Tuple[VectorQuantizer2] = (quant,)
        self.con_embedding = ControlNetConditioningEmbedding(self.C, 3, (32, 128, 256, 512, 1536))
        self.word_embed = nn.Linear(self.Cvae, self.C)

        self.dinov3 = None
        self.dinov3_transform = make_transform(512)
        self.dinov3_to_input_dim_local = nn.Sequential(nn.Linear(1024, self.C))
        init_std = math.sqrt(1 / self.C / 3)
        self.num_classes = num_classes
        norm_layer = partial(nn.LayerNorm, eps=norm_eps)
        self.class_emb = nn.Embedding(self.num_classes, self.C)
        nn.init.trunc_normal_(self.class_emb.weight.data, mean=0, std=init_std)
        self.pos_start = nn.Parameter(torch.empty(1, self.first_l, self.C))
        nn.init.trunc_normal_(self.pos_start.data, mean=0, std=init_std)

        rope_patch_nums = (self.patch_nums[-1], *self.patch_nums)
        self.freqs_cis = precompute_freqs_cis(self.C // num_heads, rope_patch_nums)

        self.lvl_embed = nn.Embedding(len(self.patch_nums), self.C)
        nn.init.trunc_normal_(self.lvl_embed.weight.data, mean=0, std=init_std)

        self.shared_ada_lin = (
            nn.Sequential(nn.SiLU(inplace=False), SharedAdaLin(self.D, 6 * self.C)) if shared_aln else nn.Identity()
        )

        self.drop_path_rate = drop_path_rate
        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, depth)
        ]  # stochastic depth decay rule (linearly increasing)
        self.blocks = nn.ModuleList(
            [
                AdaLNSelfAttn_RoPE(
                    cond_dim=self.D,
                    shared_aln=shared_aln,
                    block_idx=block_idx,
                    embed_dim=self.C,
                    norm_layer=norm_layer,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[block_idx],
                    last_drop_p=0 if block_idx == 0 else dpr[block_idx - 1],
                    attn_l2_norm=attn_l2_norm,
                    flash_if_available=flash_if_available,
                    fused_if_available=fused_if_available,
                    is_cross=True,
                )
                for block_idx in range(depth)
            ]
        )

        print(
            f'    [VAR config ] embed_dim={embed_dim}, num_heads={num_heads}, depth={depth}, mlp_ratio={mlp_ratio}\n'
            f'    [drop ratios ] drop_rate={drop_rate}, attn_drop_rate={attn_drop_rate}, drop_path_rate={drop_path_rate:g} ({torch.linspace(0, drop_path_rate, depth)})',
            end='\n\n',
            flush=True,
        )

        d: torch.Tensor = torch.cat(
            [torch.full((context_token,), 0)]
            + [torch.full((pn * pn,), i + 1) for i, pn in enumerate(self.patch_nums[1:])]
        ).view(1, self.L + context_token - 1, 1)
        dT = d.transpose(1, 2)  # dT: 11L
        lvl_1L = dT[:, 0].contiguous()
        self.register_buffer("lvl_1L", lvl_1L)
        attn_bias_for_masking = torch.where(d >= dT, 0.0, -torch.inf).reshape(
            1, 1, self.L + context_token - 1, self.L + context_token - 1
        )
        self.register_buffer("attn_bias_for_masking", attn_bias_for_masking.contiguous())
        self.head_nm = AdaLNBeforeHead(self.C, self.D, norm_layer=norm_layer)
        self.head = nn.Linear(self.C, self.V)
        self.training_mode = training_mode
        if self.training_mode == "MaskGIT":
            self_attn_mask = (
                torch.where(d == dT, 0.0, -torch.inf)
                .reshape(1, 1, self.L + context_token - 1, self.L + context_token - 1)
                .contiguous()
            )
            # Only the LR prefix is shared across scales. The 1x1 token is a prediction.
            self_attn_mask[:, :, : context_token - 1] = 0
            self_attn_mask[..., : context_token - 1] = 0
            self.register_buffer('self_attn_mask', self_attn_mask)
            self.mask_steps = normalize_mask_steps(mask_steps, len(self.patch_nums))
            self.mask_scheduler = Scheduler()
            self.lvl_embed2 = nn.Embedding(len(self.patch_nums), self.C)
            nn.init.trunc_normal_(self.lvl_embed2.weight.data, mean=0, std=init_std)
            self.head_nm2 = AdaLNBeforeHead(self.C, self.D, norm_layer=norm_layer)
            self.head2 = nn.Linear(self.C, self.V)
            self.head_proj = nn.Linear(2 * embed_dim, embed_dim)
            self.dinov3_to_input_dim_local2 = nn.Sequential(nn.Linear(1024, self.C))
            self.dinov3_local_transform = nn.ModuleList(
                [nn.Conv2d(self.C, self.C, kernel_size=3, stride=1, padding=1) for _ in range(len(patch_nums))]
            )
            maskgit_blocks_depth = 3
            self.maskgit_blocks = nn.ModuleList(
                [
                    AdaLNSelfAttn_RoPE(
                        cond_dim=self.D,
                        shared_aln=shared_aln,
                        block_idx=block_idx,
                        embed_dim=self.C,
                        norm_layer=norm_layer,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        drop=drop_rate,
                        attn_drop=attn_drop_rate,
                        drop_path=dpr[block_idx],
                        last_drop_p=0 if block_idx == 0 else dpr[block_idx - 1],
                        attn_l2_norm=attn_l2_norm,
                        flash_if_available=flash_if_available,
                        fused_if_available=fused_if_available,
                        is_cross=False,
                    )
                    for block_idx in range(maskgit_blocks_depth)
                ]
            )
            self.mask_embedding = torch.nn.Parameter(torch.zeros(self.Cvae))
            for p in self.parameters():
                p.requires_grad = False
            training_modules = [
                self.lvl_embed2,
                self.head_nm2,
                self.head2,
                self.head_proj,
                self.maskgit_blocks,
                self.dinov3_to_input_dim_local2,
                self.dinov3_local_transform,
            ]
            self.mask_embedding.requires_grad = True
            for module in training_modules:
                for p in module.parameters():
                    p.requires_grad = True

    def checkpoint_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith('dinov3.')}

    def get_logits(
        self,
        h_or_h_and_residual: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        cond_BD: Optional[torch.Tensor],
    ):
        if not isinstance(h_or_h_and_residual, torch.Tensor):
            h, resi = h_or_h_and_residual  # fused_add_norm must be used
            h = resi + self.blocks[-1].drop_path(h)
        else:  # fused_add_norm is not used
            h = h_or_h_and_residual
        return self.head(self.head_nm(h.float(), cond_BD).float()).float()

    @torch.no_grad()
    def _dino_tokens(self, lr_inp):
        lr_inp_dino = self.dinov3_transform((lr_inp + 1.0) / 2.0)
        return self.dinov3.get_intermediate_layers(lr_inp_dino, n=1, norm=True)[0].contiguous()

    def _project_dino(self, lr_inp, projection):
        tokens = self._dino_tokens(lr_inp)
        if torch.is_autocast_enabled():
            # Match setting5's GEMM shape. Changing it can alter FP16 rounding and token choices.
            batch = tokens.shape[0]
            tokens = F.pad(tokens, (0, 0, 0, 0, 2 * batch, 0))
            return projection(tokens)[-batch:]
        return projection(tokens)

    def _local_dino_feature(self, lr_dino_feature, si):
        pn = self.patch_nums[si]
        size = self.patch_nums[-1]
        feature = lr_dino_feature.transpose(1, 2).reshape(-1, self.C, size, size)
        feature = F.interpolate(feature, (pn, pn), mode='bilinear', align_corners=False)
        return self.dinov3_local_transform[si](feature).flatten(2).transpose(1, 2).contiguous()

    @torch.no_grad()
    def autoregressive_infer_cfg(
        self, B: int, lr_inp, label_B, g_seed: Optional[int] = None, cfg=0.0, top_k=1, top_p=0.75, gt_idx_Bl=None
    ):
        """Restore images in [0, 1]. Training evaluation can also request per-scale accuracy."""
        if g_seed is None:
            rng = None
        else:
            self.rng.manual_seed(g_seed)
            rng = self.rng

        lr_dino_feature = self._project_dino(lr_inp, self.dinov3_to_input_dim_local)
        lr_dino_kv = lr_dino_feature.repeat(2, 1, 1)
        lr_inp = self.con_embedding(lr_inp)
        lr_inp = lr_inp.view(B, self.C, -1).permute(0, 2, 1)

        sos = lr_inp.repeat(2, 1, 1)

        cond_BD = self.class_emb(torch.cat((label_B, torch.full_like(label_B, fill_value=self.num_classes - 1)), dim=0))
        sos = torch.cat((sos, cond_BD.unsqueeze(1)), dim=1)

        lvl_pos = self.lvl_embed(self.lvl_1L)
        sos = sos.expand(2 * B, self.first_l, -1) + self.pos_start.expand(2 * B, self.first_l, -1)
        next_token_map = sos + lvl_pos[:, : self.first_l]

        cur_L = 0
        f_hat = sos.new_zeros(B, self.Cvae, self.patch_nums[-1], self.patch_nums[-1])
        self.freqs_cis = self.freqs_cis.to(lr_inp.device)

        token_accs = []
        for b in self.blocks:
            b.attn.kv_caching(True)
        for si, pn in enumerate(self.patch_nums):  # si: i-th segment
            ratio = si / self.num_stages_minus_1
            if si > 0:
                freqs_cis = self.freqs_cis[cur_L : cur_L + pn * pn]
                cur_L += pn * pn
            else:
                freqs_cis = self.freqs_cis[0 : self.context_token]
                cur_L += self.context_token

            cond_BD_or_gss = self.shared_ada_lin(cond_BD)
            x = next_token_map
            for b in self.blocks:
                x = b(x=x, cond_BD=cond_BD_or_gss, freqs_cis=freqs_cis, attn_bias=None, kv=lr_dino_kv)

            steps = self.mask_steps[si] if self.training_mode == "MaskGIT" else 0
            t = cfg * ratio
            logits_BlV = self.get_logits(x, cond_BD)
            if si == 0:
                logits_BlV = logits_BlV[:, [-1], :]

            if steps > 0:
                dino_for_masking = self._local_dino_feature(lr_dino_feature, si)
                h_BChw = torch.zeros((B, pn * pn, self.Cvae), device=x.device)
                sampler_mask = torch.zeros((B, pn * pn), device=x.device)
                counts = self.mask_scheduler.token_counts(pn, steps)
                prev_emb = torch.cat([sos[:, :-1], x[:, -pn * pn :]], dim=1)
                for step, mask_num in enumerate(counts):
                    logits_BlV = (1 + t) * logits_BlV[:B] - t * logits_BlV[B:]
                    probs = F.softmax(logits_BlV, dim=-1)
                    conf_Bl, idx_Bl = probs.max(dim=-1)
                    if step == steps - 1:
                        h_BChw += self.vae_quant_proxy[0].embedding(idx_Bl) * (1 - sampler_mask[..., None])
                        break
                    conf_Bl[sampler_mask == 1] = -1  # Set conf of confirmed token to -1 to avoid being selected

                    embed_Cvae = self.vae_quant_proxy[0].embedding(idx_Bl)  # B, l, Cvae
                    _, indice_mask = torch.topk(conf_Bl.view(B, -1), k=mask_num, dim=-1)
                    mask_0 = sampler_mask.clone().detach()
                    sampler_mask.scatter_(1, indice_mask, 1)
                    h_BChw += embed_Cvae * (sampler_mask[..., None] - mask_0[..., None])

                    mask_feat = h_BChw.clone()
                    mask_feat[sampler_mask == 0] = self.mask_embedding
                    mask_feat = self.word_embed(mask_feat)
                    mask_feat[sampler_mask == 0] = dino_for_masking[sampler_mask == 0]
                    cur_feature = torch.cat(
                        [
                            sos[:, :-1],
                            mask_feat.repeat(2, 1, 1) + self.lvl_embed2(self.lvl_1L[:, cur_L - pn * pn : cur_L]),
                        ],
                        dim=1,
                    )

                    logits_BlV = self.sample(
                        x_BLC=cur_feature,
                        prev_emb=prev_emb,
                        attn_bias=None,
                        freqs_cis=torch.cat([self.freqs_cis[: self.context_token - 1], freqs_cis[-pn * pn :]], dim=0),
                        cond_BD=cond_BD,
                    )
                    logits_BlV = logits_BlV[:, self.context_token - 1 :]
            else:
                logits_BlV = (1 + t) * logits_BlV[:B] - t * logits_BlV[B:]
                idx_Bl = sample_with_top_k_top_p_(logits_BlV, rng=rng, top_k=top_k, top_p=top_p, num_samples=1)[:, :, 0]
                h_BChw = self.vae_quant_proxy[0].embedding(idx_Bl)  # B, l, Cvae

            if gt_idx_Bl is not None:
                token_accs.append((idx_Bl == gt_idx_Bl[si]).float().mean())
            h_BChw = h_BChw.transpose_(1, 2).reshape(B, self.Cvae, pn, pn)
            f_hat, next_token_map = self.vae_quant_proxy[0].get_next_autoregressive_input(
                si, len(self.patch_nums), f_hat, h_BChw
            )
            if si != self.num_stages_minus_1:  # prepare for next stage
                next_token_map = next_token_map.view(B, self.Cvae, -1).transpose(1, 2)
                next_token_map = (
                    self.word_embed(next_token_map) + lvl_pos[:, cur_L : cur_L + self.patch_nums[si + 1] ** 2]
                )
                next_token_map = next_token_map.repeat(2, 1, 1)  # double the batch sizes due to CFG

        for b in self.blocks:
            b.attn.kv_caching(False)
        images = self.vae_proxy[0].fhat_to_img(f_hat).add_(1).mul_(0.5)
        if gt_idx_Bl is not None:
            return images, torch.stack(token_accs)
        return images

    def forward(self, x_BLCv_wo_first_l, label_B, lr_inp, embed_BLCv=None):
        if self.training_mode == "MaskGIT":
            return self.forward_sampler(x_BLCv_wo_first_l, label_B, lr_inp, embed_BLCv)
        return self.forward_var(x_BLCv_wo_first_l, label_B, lr_inp)

    def forward_var(self, x_BLCv_wo_first_l, label_B, lr_inp, lr_dino_feature=None):
        B = x_BLCv_wo_first_l.shape[0]
        ed = self.L + self.context_token - 1
        # The original zero-length mask consumed one NumPy draw per batch.
        np.random.random()
        with torch.autocast('cuda', enabled=False):
            if lr_dino_feature is None:
                lr_dino_feature = self._project_dino(lr_inp, self.dinov3_to_input_dim_local)
            lr_inp = self.con_embedding(lr_inp)
            sos = lr_inp.view(B, self.C, -1).permute(0, 2, 1)
            cond_BD = self.class_emb(label_B)
            sos = torch.cat((sos, cond_BD.unsqueeze(1)), dim=1)
            sos = sos.expand(B, self.first_l, -1) + self.pos_start.expand(B, self.first_l, -1)

            x_BLC = torch.cat((sos, self.word_embed(x_BLCv_wo_first_l.float())), dim=1)
            x_BLC += self.lvl_embed(self.lvl_1L[:, :ed].expand(B, -1))

        attn_bias = self.attn_bias_for_masking[:, :, :ed, :ed]
        cond_BD_or_gss = self.shared_ada_lin(cond_BD)

        main_type = torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled() else x_BLC.dtype

        x_BLC = x_BLC.to(dtype=main_type)
        cond_BD_or_gss = cond_BD_or_gss.to(dtype=main_type)
        attn_bias = attn_bias.to(dtype=main_type)
        self.freqs_cis = self.freqs_cis.to(x_BLC.device)
        freqs_cis = self.freqs_cis.repeat(B, 1, 1)
        for b in self.blocks:
            x_BLC = b(x=x_BLC, cond_BD=cond_BD_or_gss, freqs_cis=freqs_cis, attn_bias=attn_bias, kv=lr_dino_feature)
        if self.training_mode == "MaskGIT":
            return x_BLC[:, self.first_l - 1 :], sos, cond_BD
        x_BLC_logits = self.get_logits(x_BLC.float(), cond_BD)
        logits_BLV = x_BLC_logits[:, self.context_token - 1 :, :]
        return logits_BLV

    def forward_sampler(self, x_BLCv_wo_first_l, label_B, lr_inp, embed_BLCv):
        B = x_BLCv_wo_first_l.shape[0]
        ed = self.L + self.context_token - 1
        # Setting5 uses projection 2 during mask training and projection 1 at inference.
        lr_dino_feature = self._project_dino(lr_inp, self.dinov3_to_input_dim_local2)
        dino_for_masking_list = torch.cat(
            [self._local_dino_feature(lr_dino_feature, si) for si in range(len(self.patch_nums))], dim=1
        )
        with torch.no_grad():
            feat_BLC, sos, cond_BD = self.forward_var(x_BLCv_wo_first_l, label_B, lr_inp, lr_dino_feature)

        lr_feat = sos[:, :-1]
        proportion_mask = self.mask_scheduler.add_mask_for_training(embed_BLCv[..., 0])
        embed_BLCv[proportion_mask] = self.mask_embedding
        embed_BLCv = self.word_embed(embed_BLCv)
        embed_BLCv[proportion_mask] = dino_for_masking_list[proportion_mask]
        x_BLC = torch.cat([lr_feat, embed_BLCv], dim=1) + self.lvl_embed2(self.lvl_1L[:, :ed].expand(B, -1))
        pre_feat = torch.cat((lr_feat, feat_BLC), dim=1)
        logits_BLV = self.sample(
            x_BLC=x_BLC, cond_BD=cond_BD, prev_emb=pre_feat, attn_bias=self.self_attn_mask, freqs_cis=self.freqs_cis
        )

        return (logits_BLV[:, lr_feat.shape[1] :], proportion_mask)

    def sample(self, x_BLC, cond_BD, prev_emb, freqs_cis, attn_bias=None):
        x_BLC = torch.cat([x_BLC, prev_emb], dim=-1)
        x_BLC = self.head_proj(x_BLC)
        for block in self.maskgit_blocks:
            x_BLC = block(x=x_BLC, cond_BD=cond_BD, attn_bias=attn_bias, freqs_cis=freqs_cis)
        return self.head2(self.head_nm2(x_BLC.float(), cond_BD).float()).float()

    def init_weights(
        self,
        init_adaln=0.5,
        init_adaln_gamma=1e-5,
        init_head=0.02,
        init_std=0.02,
        conv_std_or_gain=0.02,
        dino_path=None,
    ):
        if init_std < 0:
            init_std = (1 / self.C / 3) ** 0.5  # init_std < 0: automated

        print(f'[init_weights] {type(self).__name__} with {init_std=:g}')
        for m in self.modules():
            with_weight = hasattr(m, 'weight') and m.weight is not None
            with_bias = hasattr(m, 'bias') and m.bias is not None
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight.data, std=init_std)
                if with_bias:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight.data, std=init_std)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()
            elif isinstance(
                m,
                (
                    nn.LayerNorm,
                    nn.BatchNorm1d,
                    nn.BatchNorm2d,
                    nn.BatchNorm3d,
                    nn.SyncBatchNorm,
                    nn.GroupNorm,
                    nn.InstanceNorm1d,
                    nn.InstanceNorm2d,
                    nn.InstanceNorm3d,
                ),
            ):
                if with_weight:
                    m.weight.data.fill_(1.0)
                if with_bias:
                    m.bias.data.zero_()
            elif isinstance(
                m, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)
            ):
                if conv_std_or_gain > 0:
                    nn.init.trunc_normal_(m.weight.data, std=conv_std_or_gain)
                else:
                    nn.init.xavier_normal_(m.weight.data, gain=-conv_std_or_gain)
                if with_bias:
                    m.bias.data.zero_()

        if init_head >= 0:
            if isinstance(self.head, nn.Linear):
                self.head.weight.data.mul_(init_head)
                self.head.bias.data.zero_()
            elif isinstance(self.head, nn.Sequential):
                self.head[-1].weight.data.mul_(init_head)
                self.head[-1].bias.data.zero_()

        if isinstance(self.head_nm, AdaLNBeforeHead):
            if hasattr(self.head_nm, 'ada_lin'):
                self.head_nm.ada_lin[-1].weight.data.mul_(init_adaln)
                if hasattr(self.head_nm.ada_lin[-1], 'bias') and self.head_nm.ada_lin[-1].bias is not None:
                    self.head_nm.ada_lin[-1].bias.data.zero_()

        depth = len(self.blocks)
        for sab in self.blocks:
            if isinstance(sab, AdaLNSelfAttn_RoPE):
                sab.attn.proj.weight.data.div_(math.sqrt(2 * depth))
                sab.ffn.fc2.weight.data.div_(math.sqrt(2 * depth))
                if hasattr(sab.ffn, 'fcg') and sab.ffn.fcg is not None:
                    nn.init.ones_(sab.ffn.fcg.bias)
                    nn.init.trunc_normal_(sab.ffn.fcg.weight, std=1e-5)
                if hasattr(sab, 'ada_lin'):
                    sab.ada_lin[-1].weight.data[2 * self.C :].mul_(init_adaln)
                    sab.ada_lin[-1].weight.data[: 2 * self.C].mul_(init_adaln_gamma)
                    if hasattr(sab.ada_lin[-1], 'bias') and sab.ada_lin[-1].bias is not None:
                        sab.ada_lin[-1].bias.data.zero_()
                elif hasattr(sab, 'ada_gss'):
                    sab.ada_gss.data[:, :, 2:].mul_(init_adaln)
                    sab.ada_gss.data[:, :, :2].mul_(init_adaln_gamma)
        self.dinov3 = load_dinov3(dino_path)
        for p in self.dinov3.parameters():
            p.requires_grad = False

    def extra_repr(self):
        return f'drop_path_rate={self.drop_path_rate:g}'
