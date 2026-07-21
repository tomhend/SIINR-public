import sys
from pathlib import Path

from nibabel.affines import voxel_sizes

sys.path.append(str(Path(__file__).parent.parent))

import argparse

import numpy as np
import torch
import nibabel as nib

from utils import parse_cfg
from models import get_model
from pathlib import Path

def save_volume_as_nii(volume, path, voxel_size=None, affine = None, header=None):
    if voxel_size is None:
        voxel_size = [1, 1, 1]
    if not path.parent.exists():
        path.parent.mkdir(parents=True)

    affine = np.diag(np.array(voxel_size + [1])) if affine is None else affine
    nifti = nib.Nifti1Image(volume, affine=affine, header=header)

    nib.save(nifti, str(path))


def analyze():
    parser = argparse.ArgumentParser(
        prog="Run trained U-Net on dataset", description="Run trained U-Net on dataset"
    )
    parser.add_argument("model_path")
    parser.add_argument("config_path")
    parser.add_argument("ref_path")
    parser.add_argument("--lr_paths", default=None)
    parser.add_argument("--down_factors", default="4")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    cfg = parse_cfg(Path(args.config_path))
    model = get_model(cfg)
    print(model)
    model.load_state_dict(torch.load(args.model_path))
    model.to(device)
    model.eval()

    ref_file = args.ref_path
    with open(ref_file, "r") as f:
        ref_paths = f.read().splitlines()

    lr_file = args.lr_paths
    if lr_file is not None:
        with open(lr_file, "r") as f:
            lr_paths = f.read().splitlines()

    for i, ref in enumerate(ref_paths):
        ref = Path(ref)
        ref_nifti = nib.load(ref)
        vx, vy, vz, _ = ref_nifti.header.get_zooms()

        mask_paths = list(ref.parent.glob('*mask*'))
        mask_paths = [path for path in mask_paths if 'lr' not in str(path)]
        mask_path = mask_paths[0] if len(mask_paths) > 0 else None
        mask = nib.load(mask_path).get_fdata().astype(bool) if mask_path is not None else None

        for factor in args.down_factors.split(","):
            factor = int(factor)
            out_path = ref.parent / (f'comparisons/down{factor}up_unet.nii.gz')
            if out_path.exists():
                print(f'skipping {out_path}')
                continue
            if not out_path.parent.exists():
                out_path.parent.mkdir()

            #nifti_path = ref.parent/f'downsampled_gt/gt_down{factor}.nii.gz'
            #nifti = nib.load(nifti_path)
            #vx, vy, vz, _ = nifti.header.get_zooms()
            if args.lr_paths is not None:
                lr_nifti = nib.load(lr_paths[i])
                img_data = lr_nifti.get_fdata()
                remainder = 0
                img_tensor = torch.tensor(img_data, dtype=torch.float32)
            else:
                img_data = ref_nifti.get_fdata()
                img_tensor = torch.tensor(img_data, dtype=torch.float32)

                remainder = img_tensor.shape[2] % factor
                if remainder != 0:
                    img_tensor = img_tensor[..., :-remainder, :]
                img_tensor = img_tensor.reshape(*img_tensor.shape[:2], img_tensor.shape[2] // factor,
                                                    factor, img_tensor.shape[-1]).mean(dim=-2)

            img_tensor = img_tensor.permute(-1, 0, 1, 2)
            img_tensor = img_tensor[:, None, ...].to(device)
            out_imgs = []
            with torch.no_grad():
                for i in range(img_tensor.shape[0]):
                    curr_img = img_tensor[[i]]
                    scale = torch.quantile(curr_img, 0.95)
                    out_imgs.append((model(curr_img/scale, out_size=ref_nifti.shape[:-1], z_corr = remainder).squeeze()*scale).cpu().numpy())

            out_img = np.stack(out_imgs, axis=-1)
            # if mask is not None:
            #     out_img[~mask] = 0
            out_nifti = nib.Nifti1Image(out_img, ref_nifti.affine, ref_nifti.header)
            nib.save(out_nifti, ref.parent/(f'comparisons/down{factor}up_unet.nii.gz'))


if __name__ == "__main__":
    analyze()
