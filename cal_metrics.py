import os
import argparse
import numpy as np
import torch
import lpips
import cv2
import pyiqa
import face_alignment
from pytorch_fid.fid_score import calculate_fid_given_paths
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# --- 配置 ---
BATCH_SIZE = 4
NUM_WORKERS = 8
IMAGE_SIZE = (512, 512)
FID_STATS_PATH = "checkpoints/ffhq_stats.npz"
DEFAULT_GT_DIR = "testset/celeba_512_test/HR"

# --- 指标开关 ---
CALC_FID = True
CALC_PSNR = False
CALC_LPIPS = True
CALC_LMD = True
CALC_NIQE = False
CALC_MANIQA = False
CALC_CLIPIQA = False
CALC_MUSIQ = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 模型加载 ---
print("Loading models...")

fa = None
if CALC_LMD:
    fa = face_alignment.FaceAlignment(
        face_alignment.LandmarksType.TWO_D,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )

lpips_model = None
if CALC_LPIPS:
    lpips_model = lpips.LPIPS(net='vgg').to(device).eval()

niqe_model = None
if CALC_NIQE:
    niqe_model = pyiqa.create_metric('niqe').to(device).eval()

maniqa_model = None
if CALC_MANIQA:
    maniqa_model = pyiqa.create_metric('maniqa').to(device).eval()

clipiqa_model = None
if CALC_CLIPIQA:
    clipiqa_model = pyiqa.create_metric('clipiqa').to(device).eval()

musiq_model = None
if CALC_MUSIQ:
    musiq_model = pyiqa.create_metric('musiq').to(device).eval()

print("Models loaded.")


# --- 数据集定义 ---
class ImagePairDataset(Dataset):
    def __init__(self, gt_dir, gen_dir, size=(512, 512)):
        self.gen_dir = gen_dir
        self.gt_dir = gt_dir
        self.size = size
        self.transform = transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor()
        ])

        if gt_dir and os.path.exists(gt_dir):
            files = sorted(os.listdir(gt_dir))
            self.pairs = [(os.path.join(gt_dir, f), os.path.join(gen_dir, f)) for f in files if os.path.exists(os.path.join(gen_dir, f))]
            self.has_gt = True
        else:
            files = sorted(os.listdir(gen_dir))
            self.pairs = [(None, os.path.join(gen_dir, f)) for f in files]
            self.has_gt = False

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        gt_path, gen_path = self.pairs[idx]

        gen_img_pil = Image.open(gen_path).convert('RGB')
        gen_tensor = self.transform(gen_img_pil)

        if self.has_gt:
            gt_img_pil = Image.open(gt_path).convert('RGB')
            gt_tensor = self.transform(gt_img_pil)
            return gt_tensor, gen_tensor, gt_path, gen_path
        else:
            return torch.zeros_like(gen_tensor), gen_tensor, "", gen_path


# --- 工具函数 ---
def calculate_psnr_torch(img1, img2):
    mse = torch.mean((img1 - img2) ** 2, dim=[1, 2, 3])
    mse = torch.clamp(mse, min=1e-12)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


def tensor_to_cv2(tensor):
    img = tensor.permute(1, 2, 0).detach().cpu().numpy()
    img = (img * 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def compute_lmd_one(gt_tensor, gen_tensor):
    gt_cv = tensor_to_cv2(gt_tensor)
    gen_cv = tensor_to_cv2(gen_tensor)

    try:
        gt_pts = fa.get_landmarks(gt_cv)
        gen_pts = fa.get_landmarks(gen_cv)

        if gt_pts and gen_pts:
            diff = np.linalg.norm(np.array(gt_pts[0]) - np.array(gen_pts[0]), axis=1).mean()
            return float(diff)
    except Exception:
        pass

    return None


def compute_lmd_batch(gt_tensors, gen_tensors):
    scores = []
    batch_size = gt_tensors.shape[0]

    for i in range(batch_size):
        scores.append(compute_lmd_one(gt_tensors[i], gen_tensors[i]))

    return scores


def is_valid_number(value):
    if value is None:
        return False
    try:
        value = float(value)
    except Exception:
        return False
    return not (np.isnan(value) or np.isinf(value))


def metric_mean(metric_items):
    values = [float(v) for _, _, v in metric_items if is_valid_number(v)]
    if len(values) == 0:
        return None
    return float(np.mean(values))


def print_metric_extremes(metric_name, metric_items, ratio=0.01, higher_better=True):
    valid_items = [(idx, path, float(val)) for idx, path, val in metric_items if is_valid_number(val)]

    if len(valid_items) == 0:
        print(f"\n[{metric_name.upper()}] No valid items.")
        return

    k = max(1, int(len(valid_items) * ratio))
    sorted_items = sorted(valid_items, key=lambda x: x[2], reverse=higher_better)

    best_items = sorted_items[:k]
    worst_items = sorted_items[-k:]

    print(f"\n[{metric_name.upper()}] Best {ratio * 100:.2f}% ({len(best_items)} samples):")
    for idx, path, value in best_items:
        print(f"  idx={idx:05d} | value={value:.6f} | file={os.path.basename(path)}")

    print(f"[{metric_name.upper()}] Worst {ratio * 100:.2f}% ({len(worst_items)} samples):")
    for idx, path, value in worst_items:
        print(f"  idx={idx:05d} | value={value:.6f} | file={os.path.basename(path)}")


def evaluate(gt_dir, gen_dir, dump_extremes=False, extreme_ratio=0.01, fid_stats=FID_STATS_PATH):
    fid_value = None
    if CALC_FID:
        fid_value = calculate_fid_given_paths(
            paths=[gen_dir, fid_stats],
            batch_size=BATCH_SIZE,
            device=device,
            dims=2048,
            num_workers=NUM_WORKERS,
        )
        print('fid:', fid_value)

    dataset_name = os.path.basename(os.path.normpath(gen_dir)) or "Dataset"

    dataset = ImagePairDataset(gt_dir, gen_dir, size=IMAGE_SIZE)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    has_gt = dataset.has_gt

    # 每个元素格式: (sample_index, image_path, value)
    metrics = {
        "psnr": [], "lpips": [], "lmd": [],
        "niqe": [], "maniqa": [], "clipiqa": [], "musiq": []
    }

    print(f"Start evaluating {dataset_name} with Batch Size {BATCH_SIZE}...")

    with torch.inference_mode():
        global_index = 0

        for batch_gt, batch_gen, _, batch_gen_paths in tqdm(dataloader, desc=dataset_name):
            batch_size = batch_gen.shape[0]
            current_indices = list(range(global_index, global_index + batch_size))
            current_paths = list(batch_gen_paths)

            batch_gen = batch_gen.to(device, non_blocking=True)
            if has_gt:
                batch_gt = batch_gt.to(device, non_blocking=True)

            # --- 无参考指标 ---
            if CALC_NIQE:
                niqe_vals = niqe_model(batch_gen).detach().cpu().flatten().tolist()
                for idx, path, val in zip(current_indices, current_paths, niqe_vals):
                    metrics["niqe"].append((idx, path, val))

            if CALC_MANIQA:
                maniqa_vals = maniqa_model(batch_gen).detach().cpu().flatten().tolist()
                for idx, path, val in zip(current_indices, current_paths, maniqa_vals):
                    metrics["maniqa"].append((idx, path, val))

            if CALC_CLIPIQA:
                clipiqa_vals = clipiqa_model(batch_gen).detach().cpu().flatten().tolist()
                for idx, path, val in zip(current_indices, current_paths, clipiqa_vals):
                    metrics["clipiqa"].append((idx, path, val))

            if CALC_MUSIQ:
                musiq_vals = musiq_model(batch_gen).detach().cpu().flatten().tolist()
                for idx, path, val in zip(current_indices, current_paths, musiq_vals):
                    metrics["musiq"].append((idx, path, val))

            # --- 有参考指标 ---
            if has_gt:
                if CALC_PSNR:
                    psnr_vals = calculate_psnr_torch(batch_gt, batch_gen).detach().cpu().tolist()
                    for idx, path, val in zip(current_indices, current_paths, psnr_vals):
                        metrics["psnr"].append((idx, path, val))

                if CALC_LPIPS:
                    lpips_vals = lpips_model(batch_gt, batch_gen).flatten().detach().cpu().tolist()
                    for idx, path, val in zip(current_indices, current_paths, lpips_vals):
                        metrics["lpips"].append((idx, path, val))

                if CALC_LMD:
                    lmd_vals = compute_lmd_batch(batch_gt, batch_gen)
                    for idx, path, val in zip(current_indices, current_paths, lmd_vals):
                        metrics["lmd"].append((idx, path, val))

            global_index += batch_size

    print(f"\nResults for: {dataset_name}")

    def print_metric(name, items):
        mean_value = metric_mean(items)
        if mean_value is not None:
            print(f"[{dataset_name}] {name.upper():<7}: {mean_value:.4f}")

    if has_gt and CALC_PSNR:
        print_metric("psnr", metrics["psnr"])
    if has_gt and CALC_LPIPS:
        print_metric("lpips", metrics["lpips"])
    if has_gt and CALC_LMD:
        print_metric("lmd", metrics["lmd"])

    if CALC_NIQE:
        print_metric("niqe", metrics["niqe"])
    if CALC_MANIQA:
        print_metric("maniqa", metrics["maniqa"])
    if CALC_CLIPIQA:
        print_metric("clipiqa", metrics["clipiqa"])
    if CALC_MUSIQ:
        print_metric("musiq", metrics["musiq"])

    if CALC_FID and fid_value is not None:
        print(f'fid {fid_value:.4f}')

    if dump_extremes:
        metric_directions = {
            "psnr": True,
            "lpips": False,
            "lmd": False,
            "niqe": False,
            "maniqa": True,
            "clipiqa": True,
            "musiq": True,
        }

        print("\n" + "=" * 60)
        print(f"Per-image extremes (ratio={extreme_ratio:.4f})")
        print("=" * 60)

        for metric_name, higher_better in metric_directions.items():
            if len(metrics[metric_name]) > 0:
                print_metric_extremes(
                    metric_name,
                    metrics[metric_name],
                    ratio=extreme_ratio,
                    higher_better=higher_better,
                )

    print("-" * 30)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pred_dir",
        type=str,
        required=True,
        help="修复/生成图像文件夹路径"
    )
    parser.add_argument(
        "--has_gt",
        action="store_true",
        help="按文件名匹配 GT，并计算已启用的有参考指标"
    )
    parser.add_argument(
        "--gt_dir",
        type=str,
        default=DEFAULT_GT_DIR,
        help=f"GT 图像文件夹路径，默认: {DEFAULT_GT_DIR}"
    )
    parser.add_argument(
        "--fid_stats",
        type=str,
        default=FID_STATS_PATH,
        help="计算 FID 时使用的参考统计文件"
    )
    parser.add_argument(
        "--dump_extremes",
        action="store_true",
        help="打印每个指标最好和最差的一部分样本"
    )
    parser.add_argument(
        "--extreme_ratio",
        type=float,
        default=0.01,
        help="打印前后百分比样本，默认 0.01（即 1%）"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    pred_dir = args.pred_dir
    gt_dir = args.gt_dir if args.has_gt else None

    if not os.path.exists(pred_dir):
        raise FileNotFoundError(f"Prediction directory not found: {pred_dir}")

    if args.has_gt and not os.path.exists(gt_dir):
        raise FileNotFoundError(f"GT directory not found: {gt_dir}")

    if not (0 < args.extreme_ratio <= 0.5):
        raise ValueError("--extreme_ratio must be in (0, 0.5].")

    evaluate(
        gt_dir,
        pred_dir,
        dump_extremes=args.dump_extremes,
        extreme_ratio=args.extreme_ratio,
        fid_stats=args.fid_stats,
    )

