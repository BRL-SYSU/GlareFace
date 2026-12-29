import os
import shutil
import sys
import time
from functools import partial

import torch
import wandb
from torch import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

import dist
from dataloader.testdataset import PairedImageFolderDataset, TestDataset_LR_HR
from utils import arg_util, misc
from utils.data import build_dataset
from utils.data_sampler import DistInfiniteBatchSampler, EvalDistributedSampler
from utils.lr_control import lr_wd_annealing
from utils.misc import auto_resume


def build_everything(args: arg_util.Args):
    if args.wandb_flag:
        if dist.is_master():
            wandb_run = wandb.init(project=args.wandb_project, name=args.exp_name, config=args.state_dict())
        else:
            wandb_run = None
            os.environ["WANDB_DISABLED"] = "true"
    else:
        wandb_run = None

    # resume
    auto_resume_info, start_ep, start_it, trainer_state, _ = auto_resume(args, 'ar-ckpt*.pth')
    dist.barrier()

    # log args
    print(f'global bs={args.glb_batch_size}, local bs={args.batch_size}')
    print(f'initial args:\n{str(args)}')

    # build data
    print('[build PT data] ...')
    dataset_train, dataset_val = build_dataset(args.data_config)
    types = str((type(dataset_train).__name__, type(dataset_val).__name__))

    ld_val = DataLoader(
        dataset_val,
        num_workers=0,
        pin_memory=True,
        batch_size=round(args.batch_size * 1.5),
        sampler=EvalDistributedSampler(dataset_val, num_replicas=dist.get_world_size(), rank=dist.get_rank()),
        shuffle=False,
        drop_last=False,
    )
    del dataset_val

    ld_train = DataLoader(
        dataset=dataset_train,
        num_workers=args.workers,
        pin_memory=True,
        generator=args.get_different_generator_for_each_rank(),
        batch_sampler=DistInfiniteBatchSampler(
            dataset_len=len(dataset_train),
            glb_batch_size=args.glb_batch_size,
            same_seed_for_all_ranks=args.same_seed_for_all_ranks,
            shuffle=True,
            fill_last=True,
            rank=dist.get_rank(),
            world_size=dist.get_world_size(),
            start_ep=start_ep,
            start_it=start_it,
        ),
    )
    del dataset_train

    dataset_test = TestDataset_LR_HR(args.test_root, image_size=args.data_load_reso)
    ld_test = DataLoader(
        dataset_test,
        num_workers=0,
        pin_memory=True,
        batch_size=max(1, args.batch_size // 2),
        sampler=EvalDistributedSampler(dataset_test, num_replicas=dist.get_world_size(), rank=dist.get_rank()),
        shuffle=False,
        drop_last=False,
    )
    del dataset_test

    for line in auto_resume_info:
        print(line)
    print('[dataloader multi processing] ...', end='', flush=True)
    stt = time.time()
    iters_train = len(ld_train)
    if iters_train == 0:
        raise ValueError("Empty training set")
    ld_train = iter(ld_train)
    print(f'     [dataloader multi processing](*) finished! ({time.time() - stt:.2f}s)', flush=True, clean=True)
    print(
        f'[dataloader] gbs={args.glb_batch_size}, lbs={args.batch_size}, iters_train={iters_train}, types(tr, va)={types}'
    )

    # build models
    from torch.nn.parallel import DistributedDataParallel as DDP

    from models import VQVAE, build_var
    from models.var import restore_dinov3
    from mp_trainer import MaskPredictionTrainer
    from utils.amp_sc import AmpOptimizer
    from utils.lr_control import filter_params

    vae_local, var_wo_ddp = build_var(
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

    dist.barrier()
    vae_state = torch.load(args.vae_model_path, map_location='cpu', weights_only=True)['vae']
    vae_local.load_state_dict(vae_state, strict=True)
    del vae_state

    if not trainer_state:
        var_state = torch.load(args.var_pretrain_path, map_location='cpu', weights_only=True, mmap=True)['trainer'][
            'var_wo_ddp'
        ]
        restore_dinov3(var_state, args.dino_path)
        missing, unexpected = var_wo_ddp.load_state_dict(var_state, strict=False)
        # A VAR checkpoint lacks only the mask prediction branch.
        expected = {name for name, p in var_wo_ddp.named_parameters() if p.requires_grad}
        expected.update(name for name in var_wo_ddp.state_dict() if name.startswith('maskgit_blocks.'))
        expected.add('self_attn_mask')
        if set(missing) != expected or unexpected:
            raise ValueError(f'Incompatible VAR checkpoint: {set(missing) ^ expected}, extra: {unexpected}')
        del var_state

    vae_local: VQVAE = args.compile_model(vae_local, args.vfast)
    var_wo_ddp = args.compile_model(var_wo_ddp, args.tfast)
    var: DDP = (DDP if dist.initialized() else NullDDP)(
        var_wo_ddp, device_ids=[dist.get_local_rank()], find_unused_parameters=False, broadcast_buffers=False
    )

    print(f'[INIT] VAR model = {var_wo_ddp}\n\n')

    def count_p(m):
        return f'{sum(p.numel() for p in m.parameters()) / 1e6:.2f}'

    print(
        '[INIT][#para] '
        + ', '.join(
            [
                f'{k}={count_p(m)}'
                for k, m in (
                    ('VAE', vae_local),
                    ('VAE.enc', vae_local.encoder),
                    ('VAE.dec', vae_local.decoder),
                    ('VAE.quant', vae_local.quantize),
                )
            ]
        )
    )
    print('[INIT][#para] ' + ', '.join([f'{k}={count_p(m)}' for k, m in (('VAR', var_wo_ddp),)]) + '\n\n')

    # build optimizer
    names, paras, para_groups = filter_params(
        var_wo_ddp,
        nowd_keys={
            'cls_token',
            'start_token',
            'task_token',
            'cfg_uncond',
            'pos_embed',
            'pos_1LC',
            'pos_start',
            'start_pos',
            'lvl_embed',
            'gamma',
            'beta',
            'ada_gss',
            'moe_bias',
            'scale_mul',
        },
    )
    opt_clz = {
        'adam': partial(torch.optim.AdamW, betas=(0.9, 0.95), fused=args.afuse),
        'adamw': partial(torch.optim.AdamW, betas=(0.9, 0.95), fused=args.afuse),
    }[args.opt.lower().strip()]
    opt_kw = dict(lr=args.tlr, weight_decay=0)
    print(f'[INIT] optim={opt_clz}, opt_kw={opt_kw}\n')

    var_optim = AmpOptimizer(
        mixed_precision=args.fp16,
        optimizer=opt_clz(params=para_groups, **opt_kw),
        names=names,
        paras=paras,
        grad_clip=args.tclip,
        n_gradient_accumulation=args.ac,
    )
    del names, paras, para_groups

    # build trainer
    trainer = MaskPredictionTrainer(
        device=args.device,
        patch_nums=args.patch_nums,
        resos=args.resos,
        vae_local=vae_local,
        var_wo_ddp=var_wo_ddp,
        var=var,
        var_opt=var_optim,
        label_smooth=args.ls,
        wandb_flag=args.wandb_flag,
    )

    if trainer_state:
        trainer.load_state_dict(trainer_state, strict=False, skip_vae=True)  # don't load vae again
    del vae_local, var_wo_ddp, var, var_optim

    if start_it > 0:
        start_ep, start_it = divmod(start_it, iters_train)
    dist.barrier()
    return (trainer, start_ep, start_it, iters_train, ld_train, ld_val, wandb_run, ld_test)


def main_training():
    args: arg_util.Args = arg_util.init_dist_and_get_args(stage="GlareFace")
    import pyiqa
    from pytorch_fid import fid_score

    (trainer, start_ep, start_it, iters_train, ld_train, ld_val, wandb_run, ld_test) = build_everything(args)

    # train
    start_time = time.time()
    best_L_mean, best_L_tail, best_acc_mean, best_acc_tail = 999.0, 999.0, -1.0, -1.0
    best_val_loss_mean, best_val_loss_tail, best_val_acc_mean, best_val_acc_tail = 999, 999, -1, -1
    best_score = -1.0

    L_mean, L_tail = -1, -1
    for ep in range(start_ep, args.ep):
        if hasattr(ld_train, 'sampler') and hasattr(ld_train.sampler, 'set_epoch'):
            ld_train.sampler.set_epoch(ep)
            if ep < 3:
                print(f'[{type(ld_train).__name__}] [ld_train.sampler.set_epoch({ep})]', flush=True, force=True)

        me = misc.MetricLogger(delimiter='  ')
        me.add_meter('tlr', misc.SmoothedValue(window_size=1, fmt='{value:.2g}'))
        me.add_meter('tnm', misc.SmoothedValue(window_size=1, fmt='{value:.2f}'))
        for key in ('Lm', 'Lt'):
            me.add_meter(key, misc.SmoothedValue(fmt='{median:.3f} ({global_avg:.3f})'))
        for key in ('Accm', 'Acct'):
            me.add_meter(key, misc.SmoothedValue(fmt='{median:.2f} ({global_avg:.2f})'))
        header = f'[Ep]: [{ep:4d}/{args.ep}]'
        g_it, max_it = ep * iters_train, args.ep * iters_train
        if ep != start_ep:
            start_it = 0

        for it, batch in me.log_every(
            start_it, iters_train, ld_train, 300 if iters_train > 8000 else iters_train // 10, header
        ):
            g_it = ep * iters_train + it

            inp = batch["pixel_values"].to(args.device, non_blocking=True)
            lr_inp = batch["conditioning_pixel_values"].to(args.device, non_blocking=True)
            label_B = batch["label_B"].to(args.device, non_blocking=True)
            args.cur_it = f'{it + 1}/{iters_train}'
            wp_it = args.wp * iters_train
            min_tlr, max_tlr, min_twd, max_twd = lr_wd_annealing(
                args.sche,
                trainer.var_opt.optimizer,
                args.tlr,
                args.twd,
                args.twde,
                g_it,
                wp_it,
                max_it,
                wp0=args.wp0,
                wpe=args.wpe,
            )
            args.cur_lr, args.cur_wd = max_tlr, max_twd

            stepping = (g_it + 1) % args.ac == 0

            grad_norm, scale_log2 = trainer.train_step(
                it=it,
                g_it=g_it,
                stepping=stepping,
                metric_lg=me,
                inp_B3HW=inp,
                lr_inp=lr_inp,
                label_B=label_B,
                lr=args.cur_lr,
                wd=args.cur_wd,
            )
            me.update(tlr=max_tlr)
            if (g_it != 0 and g_it % (max(1, 16000 // args.glb_batch_size)) == 0) or (
                (it + 1) % iters_train == 0 and iters_train > 1000
            ):
                val_loss_mean, val_loss_tail, val_acc_mean, val_acc_tail, tot, cost = trainer.eval_ep(ld_val)
                best_updated = best_val_loss_tail > val_loss_tail
                best_val_loss_mean, best_val_loss_tail = (
                    min(best_val_loss_mean, val_loss_mean),
                    min(best_val_loss_tail, val_loss_tail),
                )
                best_val_acc_mean, best_val_acc_tail = (
                    max(best_val_acc_mean, val_acc_mean),
                    max(best_val_acc_tail, val_acc_tail),
                )
                args.vL_mean, args.vL_tail, args.vacc_mean, args.vacc_tail = (
                    val_loss_mean,
                    val_loss_tail,
                    val_acc_mean,
                    val_acc_tail,
                )
                print(
                    f' [*] [ep{ep}]  (val {tot})  Lm: {val_loss_mean:.4f}, Lt: {val_loss_tail:.4f}, Acc m&t: {val_acc_mean:.2f} {val_acc_tail:.2f},  Val cost: {cost:.2f}s'
                )
                if dist.is_master():
                    local_out_ckpt = os.path.join(args.local_out_dir_path, 'ar-ckpt-last.pth')
                    local_out_ckpt_best = os.path.join(args.local_out_dir_path, 'ar-ckpt-best.pth')
                    print('[saving ckpt] ...', end='', flush=True)
                    torch.save(
                        {'epoch': ep + 1, 'iter': g_it, 'trainer': trainer.state_dict(), 'args': args.state_dict()},
                        local_out_ckpt,
                    )
                    if best_updated:
                        shutil.copy(local_out_ckpt, local_out_ckpt_best)
                        print(f'     [saving ckpt](*) updated!  @ {local_out_ckpt_best}', flush=True, clean=True)
                    print(f'     [saving ckpt](*) finished!  @ {local_out_ckpt}', flush=True, clean=True)
                    if args.wandb_flag:
                        wandb.log(
                            {
                                "val/L_mean": val_loss_mean,
                                "val/L_tail": val_loss_tail,
                                "val/acc_mean": val_acc_mean,
                                "val/acc_tail": val_acc_tail,
                            }
                        )
                dist.barrier()

        me.synchronize_between_processes()
        stats = {k: meter.global_avg for k, meter in me.meters.items()}
        (sec, remain_time, finish_time) = me.iter_time.time_preds(max_it - (g_it + 1) + (args.ep - ep) * 15)

        L_mean, L_tail, acc_mean, acc_tail, grad_norm = (
            stats['Lm'],
            stats['Lt'],
            stats['Accm'],
            stats['Acct'],
            stats['tnm'],
        )
        best_L_mean, best_acc_mean = min(best_L_mean, L_mean), max(best_acc_mean, acc_mean)
        best_L_tail, best_acc_tail = min(best_L_tail, L_tail), max(best_acc_tail, acc_tail)
        args.L_mean, args.L_tail, args.acc_mean, args.acc_tail, args.grad_norm = (
            L_mean,
            L_tail,
            acc_mean,
            acc_tail,
            grad_norm,
        )
        args.cur_ep = f'{ep + 1}/{args.ep}'
        args.remain_time, args.finish_time = remain_time, finish_time

        print(
            f'     [ep{ep}]  (training )  Lm: {best_L_mean:.3f} ({L_mean:.3f}), Lt: {best_L_tail:.3f} ({L_tail:.3f}),  Acc m&t: {best_acc_mean:.2f} {best_acc_tail:.2f},  Remain: {remain_time},  Finish: {finish_time}',
            flush=True,
        )
        args.dump_log()

        test_freq = 1 if ep > 10 else 2
        if ep % test_freq == 0:
            test_working_dir = os.path.join(args.local_out_dir_path, f"test_epoch{ep}")
            test_save_path = os.path.join(test_working_dir, "images")
            test_token_accs, tot, cost = trainer.test_ep(ld_test, save_path=test_save_path)
            test_acc_mean = sum(test_token_accs) / len(test_token_accs)
            fid = fid_score.calculate_fid_given_paths(
                paths=[args.fid_stats, test_save_path], batch_size=16, device=dist.get_device(), dims=2048
            )
            print(
                f' [*] [ep{ep}]  (test {tot})  Acc m&t: {test_acc_mean:.2f} {test_token_accs},  Val cost: {cost:.2f}s'
            )
            DEVICE = dist.get_device()
            paired_dataset = PairedImageFolderDataset(test_save_path, os.path.join(args.test_root, 'HR'))
            paired_dataloader = DataLoader(
                paired_dataset, batch_size=8, shuffle=False, num_workers=args.workers, pin_memory=True, drop_last=False
            )
            lpips = pyiqa.create_metric("lpips", device=DEVICE).eval()
            niqe = pyiqa.create_metric("niqe", device=DEVICE).eval()
            maniqa = pyiqa.create_metric("maniqa", device=DEVICE).eval()
            clipiqa = pyiqa.create_metric("clipiqa", device=DEVICE).eval()
            musiq = pyiqa.create_metric("musiq", device=DEVICE).eval()
            scores_lpips = []
            scores_niqe = []
            scores_maniqa = []
            scores_clipiqa = []
            scores_musiq = []

            with torch.no_grad():
                for preds, gts in tqdm(paired_dataloader, desc="IQA Evaluating", ncols=100):
                    preds = preds.to(DEVICE, non_blocking=True)
                    gts = gts.to(DEVICE, non_blocking=True)
                    with autocast('cuda'):
                        s_maniqa = maniqa(preds)
                        s_clipiqa = clipiqa(preds)
                        s_musiq = musiq(preds)
                    with autocast('cuda', enabled=False):  # 强制 FP32
                        s_niqe = niqe(preds)
                        s_lpips = lpips(preds, gts)

                    scores_maniqa.append(s_maniqa.cpu())
                    scores_clipiqa.append(s_clipiqa.cpu())
                    scores_musiq.append(s_musiq.cpu())
                    scores_niqe.append(s_niqe.cpu())
                    scores_lpips.append(s_lpips.cpu())

            del lpips, niqe, maniqa, clipiqa, musiq
            scores_maniqa = torch.cat(scores_maniqa).numpy().mean()
            scores_clipiqa = torch.cat(scores_clipiqa).numpy().mean()
            scores_musiq = torch.cat(scores_musiq).numpy().mean()
            scores_niqe = torch.cat(scores_niqe).numpy().mean()
            scores_lpips = torch.cat(scores_lpips).numpy().mean()

            total_score = (
                (1 - scores_lpips)
                + scores_maniqa
                + scores_clipiqa
                + scores_musiq / 100
                + max(0, (10 - scores_niqe) / 10)
                + max(0, (100 - fid) / 100)
            )

            best_updated = total_score > best_score
            best_score = max(best_score, total_score)

            if dist.is_master():
                local_out_ckpt = os.path.join(test_working_dir, 'ar-ckpt.pth')
                local_out_ckpt_best = os.path.join(args.local_out_dir_path, f'ar-ckpt-best-score-epoch{ep}.pth')
                print('[saving ckpt] ...', end='', flush=True)
                torch.save(
                    {'epoch': ep + 1, 'iter': g_it, 'trainer': trainer.state_dict(), 'args': args.state_dict()},
                    local_out_ckpt,
                )
                if best_updated:
                    shutil.copy(local_out_ckpt, local_out_ckpt_best)
                    print(f'     [saving ckpt](*) updated!  @ {local_out_ckpt_best}', flush=True, clean=True)
                    print(
                        f' [*] [ep{ep}]  Best Score: {best_score:.4f} ,FID: {fid:.4f} ,LPIPS: {scores_lpips}, ManIQA: {scores_maniqa}, CLIPIQA: {scores_clipiqa}, MUSIQ: {scores_musiq}, NIQE: {scores_niqe}'
                    )
                print(f'     [saving ckpt](*) finished!  @ {local_out_ckpt}', flush=True, clean=True)
                if args.wandb_flag:
                    test_stats = {
                        "test/total_score": total_score,
                        "test/fid": fid,
                        "test/lpips": scores_lpips,
                        "test/maniqa": scores_maniqa,
                        "test/clipiqa": scores_clipiqa,
                        "test/musiq": scores_musiq,
                        "test/niqe": scores_niqe,
                        "test/acc_mean": test_acc_mean,
                    }
                    for i in range(len(test_token_accs)):
                        test_stats[f"test/acc_s{i + 1}"] = test_token_accs[i]
                    wandb.log(test_stats)

    total_time = f'{(time.time() - start_time) / 60 / 60:.1f}h'
    print('\n\n')
    print(
        f'  [*] [PT finished]  Total cost: {total_time},   Lm: {best_L_mean:.3f} ({L_mean}),   Lt: {best_L_tail:.3f} ({L_tail})'
    )
    print('\n\n')

    del iters_train, ld_train

    args.remain_time, args.finish_time = '-', time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - 60))
    print(f'final args:\n\n{str(args)}')
    args.dump_log()
    if wandb_run is not None:
        wandb_run.finish()
    dist.barrier()


class NullDDP(torch.nn.Module):
    def __init__(self, module, *args, **kwargs):
        super(NullDDP, self).__init__()
        self.module = module
        self.require_backward_grad_sync = False

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


if __name__ == '__main__':
    try:
        main_training()
    finally:
        dist.finalize()
        if isinstance(sys.stdout, misc.SyncPrint) and isinstance(sys.stderr, misc.SyncPrint):
            sys.stdout.close(), sys.stderr.close()
