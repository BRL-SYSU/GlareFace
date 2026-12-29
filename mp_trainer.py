import os
import time
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import wandb
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm

import dist
from models import VQVAE, VAR_RoPE
from myutils.wavelet_color_fix import adain_color_fix
from test import numpy_to_pil, pt_to_numpy
from utils.amp_sc import AmpOptimizer
from utils.misc import MetricLogger

Ten = torch.Tensor
FTen = torch.Tensor
ITen = torch.LongTensor


def save_imgs(recon_B3HW, src_path, save_path):
    ext_path = os.path.basename(src_path)
    os.makedirs(save_path, exist_ok=True)
    image = numpy_to_pil(pt_to_numpy(recon_B3HW.unsqueeze(0)))[0]
    validation_image = Image.open(src_path).convert("RGB")
    validation_image = validation_image.resize((512, 512))
    image = adain_color_fix(image, validation_image)
    image.save(os.path.join(save_path, ext_path))


class MaskPredictionTrainer(object):
    def __init__(
        self,
        device,
        patch_nums: Tuple[int, ...],
        resos: Tuple[int, ...],
        vae_local: VQVAE,
        var_wo_ddp,
        var: DDP,
        var_opt: AmpOptimizer,
        label_smooth: float,
        wandb_flag=False,
    ):
        super(MaskPredictionTrainer, self).__init__()

        self.var, self.vae_local, self.quantize_local = var, vae_local, vae_local.quantize
        self.var_wo_ddp: VAR_RoPE = var_wo_ddp  # after torch.compile
        self.var_opt = var_opt
        self.wandb_flag = wandb_flag

        self.var_wo_ddp.rng = torch.Generator(device=device)

        self.label_smooth = label_smooth
        self.train_loss = nn.CrossEntropyLoss(label_smoothing=label_smooth, reduction='none')
        self.val_loss = nn.CrossEntropyLoss(label_smoothing=0.0, reduction='mean')
        self.L = sum(pn * pn for pn in patch_nums)
        self.start_token = self.L - patch_nums[-1] * patch_nums[-1]

        self.patch_nums, self.resos = patch_nums, resos

        self.prog_it = 0
        self.last_prog_si = -1
        self.first_prog = True

    @torch.no_grad()
    def test_ep(self, ld_test: DataLoader, save_path):
        tot = 0
        token_accs = torch.zeros(len(self.patch_nums), device=dist.get_device())
        stt = time.time()
        training = self.var_wo_ddp.training
        self.var_wo_ddp.eval()
        for batch in tqdm(ld_test):
            inp_B3HW = batch["gt"].to(dist.get_device(), non_blocking=True)
            lr_inp = batch["conditioning_pixel_values"].to(dist.get_device(), non_blocking=True)
            label_B = batch["label_B"].to(dist.get_device(), non_blocking=True)
            B = inp_B3HW.shape[0]
            gt_idx_Bl, _ = self.vae_local.img_to_idxBl(inp_B3HW)
            with torch.autocast(
                'cuda', enabled=torch.cuda.is_available(), dtype=torch.float16
            ):  # using bfloat16 can be faster
                recon_B3HW, token_acc = self.var_wo_ddp.autoregressive_infer_cfg(
                    B=B, cfg=0, top_k=1, top_p=0.75, lr_inp=lr_inp, label_B=label_B, gt_idx_Bl=gt_idx_Bl
                )
            token_accs = token_accs + token_acc * B
            for idx in range(B):
                save_imgs(recon_B3HW=recon_B3HW[idx], src_path=batch['path'][idx], save_path=save_path)
            tot += B

        self.var_wo_ddp.train(training)

        list_accs = [token_accs[i].item() for i in range(len(token_accs))]
        stats = token_accs.new_tensor(list_accs + [tot])
        dist.allreduce(stats)
        tot = round(stats[-1].item())
        stats /= tot
        token_accs = stats.tolist()[:-1]
        return token_accs, tot, time.time() - stt

    @torch.no_grad()
    def eval_ep(self, ld_val: DataLoader):
        tot = 0
        L_mean, L_tail, acc_mean, acc_tail = torch.Tensor([0, 0, 0, 0]).to(dist.get_device())
        stt = time.time()
        training = self.var_wo_ddp.training
        self.var_wo_ddp.eval()
        for batch in tqdm(ld_val):
            inp_B3HW = batch["pixel_values"].to(dist.get_device(), non_blocking=True)
            lr_inp = batch["conditioning_pixel_values"].to(dist.get_device(), non_blocking=True)
            label_B = batch["label_B"].to(dist.get_device(), non_blocking=True)
            B, V = inp_B3HW.shape[0], self.vae_local.vocab_size
            gt_idx_Bl, idx_N_list = self.vae_local.img_to_idxBl(inp_B3HW)
            gt_BL = torch.cat(gt_idx_Bl[0 : len(self.patch_nums)], dim=1)
            x_BLCv_wo_first_l: Ten = self.quantize_local.idxBl_to_var_input(idx_N_list)
            embed_BLCv = self.quantize_local.embedding(gt_BL)

            logits_BLV, mask = self.var(x_BLCv_wo_first_l, label_B, lr_inp, embed_BLCv=embed_BLCv)
            logits_BLV_tail = logits_BLV[:, self.start_token :][mask[:, self.start_token :]]
            gt_BL_tail = gt_BL[:, self.start_token :][mask[:, self.start_token :]]
            logits_BLV = logits_BLV[mask]
            gt_BL = gt_BL[mask]
            L_mean += self.val_loss(logits_BLV.detach().contiguous().view(-1, V), gt_BL.view(-1)) * B
            L_tail += self.val_loss(logits_BLV_tail.detach().contiguous().reshape(-1, V), gt_BL_tail.reshape(-1)) * B
            acc_mean += (logits_BLV.detach().contiguous().argmax(dim=-1) == gt_BL).sum() * (100 / gt_BL.shape[0]) * B
            acc_tail += (
                (logits_BLV_tail.detach().contiguous().argmax(dim=-1) == gt_BL_tail).sum()
                * (100 / gt_BL_tail.shape[0])
                * B
            )

            tot += B
        self.var_wo_ddp.train(training)

        stats = L_mean.new_tensor([L_mean.item(), L_tail.item(), acc_mean.item(), acc_tail.item(), tot])
        dist.allreduce(stats)
        tot = round(stats[-1].item())
        stats /= tot
        L_mean, L_tail, acc_mean, acc_tail, _ = stats.tolist()
        return L_mean, L_tail, acc_mean, acc_tail, tot, time.time() - stt

    def train_step(
        self,
        it: int,
        g_it: int,
        stepping: bool,
        metric_lg: MetricLogger,
        inp_B3HW: FTen,
        lr_inp: Union[ITen, FTen],
        label_B,
        lr,
        wd,
    ) -> Tuple[Optional[Union[Ten, float]], Optional[float]]:
        self.prog_it += 1
        # forward
        B, V = inp_B3HW.shape[0], self.vae_local.vocab_size
        self.var.require_backward_grad_sync = stepping

        with torch.no_grad():
            gt_idx_Bl, idx_N_list = self.vae_local.img_to_idxBl(inp_B3HW)
            gt_BL = torch.cat(gt_idx_Bl[0 : len(self.patch_nums)], dim=1)
            x_BLCv_wo_first_l: Ten = self.quantize_local.idxBl_to_var_input(idx_N_list)
            embed_BLCv = self.quantize_local.embedding(gt_BL)

        with self.var_opt.amp_ctx:
            logits_BLV, mask = self.var(x_BLCv_wo_first_l, label_B, lr_inp, embed_BLCv=embed_BLCv)
            logits_loss = self.train_loss(logits_BLV.contiguous().view(-1, V), gt_BL.view(-1)).view(B, -1)
            logits_loss = logits_loss * mask.int()
            # Normalize by the full sequence length, as in setting5.
            logits_loss = logits_loss.mean(dim=-1).mean()
            loss = logits_loss

        # backward
        grad_norm, scale_log2 = self.var_opt.backward_clip_step(loss=loss, stepping=stepping)

        # log
        if it == 0 or it in metric_lg.log_iters:
            pred_BL = logits_BLV.detach().argmax(dim=-1)
            Lmean = self.val_loss(logits_BLV.detach().contiguous().view(-1, V), gt_BL.view(-1)).item()
            acc_mean = (pred_BL == gt_BL).float().mean().item() * 100
            Ltail = self.val_loss(
                logits_BLV.detach().contiguous()[:, self.start_token :].reshape(-1, V),
                gt_BL[:, self.start_token :].reshape(-1),
            ).item()
            acc_tail = (pred_BL[:, self.start_token :] == gt_BL[:, self.start_token :]).float().mean().item() * 100
            if grad_norm is not None:
                grad_norm = grad_norm.item()
            metric_lg.update(Lm=Lmean, Lt=Ltail, Accm=acc_mean, Acct=acc_tail, tnm=grad_norm)

        if self.wandb_flag and dist.is_master():
            wandb.log(
                {
                    "train/loss": loss.item(),
                    "train/logits_loss": logits_loss.item(),
                    "train/grad_norm": grad_norm,
                    "train/lr": lr,
                    "train/wd": wd,
                }
            )
        return grad_norm, scale_log2

    def get_config(self):
        return {
            'patch_nums': self.patch_nums,
            'resos': self.resos,
            'label_smooth': self.label_smooth,
            'prog_it': self.prog_it,
            'last_prog_si': self.last_prog_si,
            'first_prog': self.first_prog,
        }

    def state_dict(self):
        state = {'config': self.get_config()}
        for k in ('var_wo_ddp', 'vae_local', 'var_opt'):
            m = getattr(self, k)
            if m is not None:
                if hasattr(m, '_orig_mod'):
                    m = m._orig_mod
                state[k] = m.checkpoint_state_dict() if k == 'var_wo_ddp' else m.state_dict()
        return state

    def load_state_dict(self, state, strict=True, skip_vae=False):
        for k in ('var_wo_ddp', 'vae_local', 'var_opt'):
            if skip_vae and 'vae' in k:
                continue
            m = getattr(self, k)
            if m is not None:
                if hasattr(m, '_orig_mod'):
                    m = m._orig_mod
                ret = m.load_state_dict(state[k], strict=strict or k == 'var_wo_ddp')
                if ret is not None:
                    missing, unexpected = ret
                    print(f'[VARTrainer.load_state_dict] {k} missing:  {missing}')
                    print(f'[VARTrainer.load_state_dict] {k} unexpected:  {unexpected}')

        config: dict = state.get('config', {})
        self.prog_it = config.get('prog_it', 0)
        self.last_prog_si = config.get('last_prog_si', -1)
        self.first_prog = config.get('first_prog', True)
        if config is not None:
            for k, v in self.get_config().items():
                if config.get(k, None) != v:
                    err = f'[VAR.load_state_dict] config mismatch:  this.{k}={v} (ckpt.{k}={config.get(k, None)})'
                    if strict:
                        raise AttributeError(err)
                    else:
                        print(err)
