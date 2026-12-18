import glob
import os

from PIL import Image
from torch.utils import data as data
from torchvision import transforms


class TestDataset_LR(data.Dataset):
    def __init__(self, pngtxt_dir, image_size=512):
        super(TestDataset_LR, self).__init__()
        self.image_size = image_size
        self.img_preproc = transforms.ToTensor()
        self.img_paths = sorted(
            p
            for p in glob.glob(f'{pngtxt_dir}/LR/*')
            if p.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'))
        )
        if not self.img_paths:
            raise ValueError(f'No images found under {pngtxt_dir}/LR')

    def __getitem__(self, index):
        example = dict()

        img_path = self.img_paths[index]
        resolution = self.image_size
        example['path'] = img_path
        LR_image_t = Image.open(img_path).convert('RGB')
        if LR_image_t.size != (resolution, resolution):
            example["conditioning_pixel_values"] = (
                self.img_preproc(LR_image_t.resize((resolution, resolution))).squeeze(0) * 2.0 - 1.0
            )
        else:
            example["conditioning_pixel_values"] = self.img_preproc(LR_image_t).squeeze(0) * 2.0 - 1.0

        example["label_B"] = 0

        return example

    def __len__(self):
        return len(self.img_paths)


class TestDataset_LR_HR(TestDataset_LR):
    def __getitem__(self, index):
        example = super().__getitem__(index)
        gt_path = self.img_paths[index].replace("/LR/", "/HR/")
        example["gt"] = self.img_preproc(Image.open(gt_path).convert('RGB')) * 2.0 - 1.0
        return example


class PairedImageFolderDataset(data.Dataset):
    def __init__(self, pred_root, gt_root):
        self.pred_paths = sorted(
            [
                os.path.join(pred_root, f)
                for f in os.listdir(pred_root)
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
            ]
        )
        self.gt_paths = [os.path.join(gt_root, os.path.basename(p)) for p in self.pred_paths]
        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.pred_paths)

    def __getitem__(self, idx):
        pred = Image.open(self.pred_paths[idx]).convert("RGB")
        gt = Image.open(self.gt_paths[idx]).convert("RGB")
        return self.transform(pred), self.transform(gt)
