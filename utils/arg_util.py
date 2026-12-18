import json
import os
import random
import subprocess
import sys
from collections import OrderedDict
from typing import Optional, Union

import numpy as np
import torch
from tap import Tap

import dist
from utils.mask_utils import DEFAULT_MASK_STEPS, normalize_mask_steps


def _git_info(*args):
    try:
        return subprocess.check_output(['git', *args], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return '[unknown]'


class Args(Tap):
    vae_model_path: str = None
    var_pretrain_path: str = None
    var_test_path: str = 'checkpoints/GlareFace.pth'
    dino_path: str = 'checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
    data_config: str = 'dataloader/ffhq_blind_dataset.yml'
    test_root: str = 'testset/celeba_512_test'
    fid_stats: str = 'checkpoints/ffhq_stats.npz'
    input: str = 'testset'
    output_name: str = 'GlareFace'
    output_root: str = 'results'
    resume: str = None
    mask_steps: tuple[int, ...] = DEFAULT_MASK_STEPS
    wandb_flag: bool = False
    wandb_project: str = 'var'
    exp_name: str = None

    # VAE
    vfast: int = 0      # torch.compile VAE; =0: not compile; 1: compile with 'reduce-overhead'; 2: compile with 'max-autotune'
    # VAR
    tfast: int = 0      # torch.compile VAR; =0: not compile; 1: compile with 'reduce-overhead'; 2: compile with 'max-autotune'
    depth: int = 24     # VAR depth
    # VAR initialization
    ini: float = -1     # -1: automated model parameter initialization
    hd: float = 0.02    # head.w *= hd
    aln: float = 0.5    # the multiplier of ada_lin.w's initialization
    alng: float = 1e-4  # the multiplier of ada_lin.w[gamma channels]'s initialization
    # VAR optimization
    fp16: int = 1           # 1: using fp16, 2: bf16
    tblr: float = 5e-5      # base lr
    tlr: float = None       # lr = base lr * accumulation steps
    twd: float = 0.05       # initial wd
    twde: float = 0.05         # final wd, =twde or twd
    tclip: float = 2.       # <=0 for not using grad clip
    ls: float = 0.0         # label smooth

    batch_size: int = 4    # per GPU
    glb_batch_size: int = 0 # [automatically set; don't specify this] global batch size = args.batch_size * dist.get_world_size()
    ac: int = 1             # gradient accumulation

    ep: int = 50
    wp: float = 0.1
    wp0: float = 0.005      # initial lr ratio at the begging of lr warm up
    wpe: float = 0.01       # final lr ratio at the end of training
    sche: str = 'lin0'      # lr schedule

    opt: str = 'adamw'
    afuse: bool = True      # fused adamw

    # Attention
    saln: bool = False      # whether to use shared adaln
    anorm: bool = True      # whether to use L2 normalized attention
    fuse: bool = False       # whether to use fused op like flash attn, xformers, fused MLP, fused LayerNorm, etc.

    # data
    pn: str = '1_2_3_4_6_9_13_18_24_32'
    patch_size: int = 16
    patch_nums: tuple = None    # [automatically set; don't specify this] = tuple(map(int, args.pn.replace('-', '_').split('_')))
    resos: tuple = None         # [automatically set; don't specify this] = tuple(pn * args.patch_size for pn in args.patch_nums)

    data_load_reso: int = None  # [automatically set; don't specify this] would be max(patch_nums) * patch_size
    workers: int = 0
    # Runtime state
    cmd: str = ' '.join(sys.argv[1:])  # [automatically set; don't specify this]
    branch: str = _git_info('rev-parse', '--abbrev-ref', 'HEAD')
    commit_id: str = _git_info('rev-parse', 'HEAD')
    commit_msg: str = _git_info('log', '-1', '--format=%s')
    acc_mean: float = None      # [automatically set; don't specify this]
    acc_tail: float = None      # [automatically set; don't specify this]
    L_mean: float = None        # [automatically set; don't specify this]
    L_tail: float = None        # [automatically set; don't specify this]
    vacc_mean: float = None     # [automatically set; don't specify this]
    vacc_tail: float = None     # [automatically set; don't specify this]
    vL_mean: float = None       # [automatically set; don't specify this]
    vL_tail: float = None       # [automatically set; don't specify this]
    grad_norm: float = None     # [automatically set; don't specify this]
    cur_lr: float = None        # [automatically set; don't specify this]
    cur_wd: float = None        # [automatically set; don't specify this]
    cur_it: str = ''            # [automatically set; don't specify this]
    cur_ep: str = ''            # [automatically set; don't specify this]
    remain_time: str = ''       # [automatically set; don't specify this]
    finish_time: str = ''       # [automatically set; don't specify this]

    # environment
    local_out_dir_path: str = "results"  # [automatically set; don't specify this]
    log_txt_path: str = '...'           # [automatically set; don't specify this]

    tf32: bool = True       # whether to use TensorFloat32
    device: str = 'cpu'     # [automatically set; don't specify this]
    seed: int = None        # seed
    same_seed_for_all_ranks: int = 0

    def configure(self):
        self.add_argument(
            '--mask_steps', nargs='+', type=str, metavar='N',
            help='Passes per scale, including VAR. Use 0 for VAR sampling only.',
        )

    def process_args(self):
        self.patch_nums = tuple(map(int, self.pn.replace('-', '_').split('_')))
        try:
            steps = tuple(int(n) for item in self.mask_steps for n in str(item).split(','))
            self.mask_steps = normalize_mask_steps(steps, len(self.patch_nums))
        except ValueError as exc:
            self.error(f'Invalid mask schedule: {exc}')

    def seed_everything(self, benchmark: bool):
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = benchmark
        if self.seed is None:
            torch.backends.cudnn.deterministic = False
        else:
            torch.backends.cudnn.deterministic = True
            seed = self.seed * dist.get_world_size() + dist.get_rank()
            os.environ['PYTHONHASHSEED'] = str(seed)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)

    def get_different_generator_for_each_rank(self) -> Optional[torch.Generator]:   # for random augmentation
        if self.seed is None:
            return None
        g = torch.Generator()
        g.manual_seed(self.seed * dist.get_world_size() + dist.get_rank())
        return g

    def compile_model(self, m, fast):
        if fast == 0:
            return m
        return torch.compile(m, mode={
            1: 'reduce-overhead',
            2: 'max-autotune',
            3: 'default',
        }[fast]) if hasattr(torch, 'compile') else m

    def state_dict(self, key_ordered=True) -> Union[OrderedDict, dict]:
        d = (OrderedDict if key_ordered else dict)()
        # self.as_dict() would contain methods, but we only need variables
        for k in self.class_variables.keys():
            if k not in {'device'}:     # these are not serializable
                d[k] = getattr(self, k)
        return d

    @staticmethod
    def set_tf32(tf32: bool):
        if torch.cuda.is_available():
            torch.backends.cudnn.allow_tf32 = bool(tf32)
            torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
            if hasattr(torch, 'set_float32_matmul_precision'):
                torch.set_float32_matmul_precision('high' if tf32 else 'highest')
                print(f'[tf32] [precis] torch.get_float32_matmul_precision(): {torch.get_float32_matmul_precision()}')
            print(f'[tf32] [ conv ] torch.backends.cudnn.allow_tf32: {torch.backends.cudnn.allow_tf32}')
            print(f'[tf32] [matmul] torch.backends.cuda.matmul.allow_tf32: {torch.backends.cuda.matmul.allow_tf32}')

    def dump_log(self):
        if not dist.is_local_master():
            return
        if not os.path.exists(self.log_txt_path):
            with open(self.log_txt_path, 'w') as fp:
                json.dump({'is_master': dist.is_master(), 'name': self.exp_name, 'cmd': self.cmd, 'commit': self.commit_id, 'branch': self.branch}, fp, indent=0)
                fp.write('\n')

        log_dict = {}
        for k, v in {
            'it': self.cur_it, 'ep': self.cur_ep,
            'lr': self.cur_lr, 'wd': self.cur_wd, 'grad_norm': self.grad_norm,
            'L_mean': self.L_mean, 'L_tail': self.L_tail, 'acc_mean': self.acc_mean, 'acc_tail': self.acc_tail,
            'vL_mean': self.vL_mean, 'vL_tail': self.vL_tail, 'vacc_mean': self.vacc_mean, 'vacc_tail': self.vacc_tail,
            'remain_time': self.remain_time, 'finish_time': self.finish_time,
        }.items():
            if hasattr(v, 'item'):
                v = v.item()
            log_dict[k] = v
        with open(self.log_txt_path, 'a') as fp:
            fp.write(f'{log_dict}\n')

    def __str__(self):
        s = []
        for k in self.class_variables.keys():
            if k != 'device':     # these are not serializable
                s.append(f'  {k:20s}: {getattr(self, k)}')
        s = '\n'.join(s)
        return f'{{\n{s}\n}}\n'


def init_dist_and_get_args(stage="VAR"):
    for i in range(len(sys.argv)):
        if sys.argv[i].startswith('--local-rank=') or sys.argv[i].startswith('--local_rank='):
            del sys.argv[i]
            break
    parser = Args(explicit_bool=True)
    if stage == 'GlareFace':
        parser.set_defaults(ep=100, tblr=4e-5, var_pretrain_path='checkpoints/VAR_face.pth')
    elif stage == 'VAR':
        parser.set_defaults(ep=50, exp_name='VAR_face', var_pretrain_path='checkpoints/VARSR_C2I.pth')
    if stage != 'inference':
        parser.set_defaults(vae_model_path='checkpoints/vqvae_finetuned.pth')
    args = parser.parse_args()
    if min(args.batch_size, args.ac, args.ep) < 1:
        parser.error('batch_size, ac and ep must be positive')
    args.exp_name = args.exp_name or stage
    args.local_out_dir_path = os.path.join(args.output_root, args.exp_name)
    from utils import misc
    misc.init_distributed_mode(local_out_path=None if stage == 'inference' else args.local_out_dir_path, timeout=30)
    args.set_tf32(args.tf32)
    args.seed_everything(benchmark=True)
    args.device = dist.get_device()
    args.resos = tuple(pn * args.patch_size for pn in args.patch_nums)
    args.data_load_reso = max(args.resos)

    # update args: bs and lr
    args.glb_batch_size = args.batch_size * dist.get_world_size()
    args.workers = min(max(0, args.workers), 8)

    args.tlr = args.ac * args.tblr
    args.twde = args.twde or args.twd

    if args.wp == 0:
        args.wp = args.ep * 1/50

    args.log_txt_path = os.path.join(args.local_out_dir_path, 'log.txt')
    return args
