import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import argparse

import numpy as np
import torch
import nibabel as nib

from utils import parse_cfg, parse_bvals
from models import get_model
from output_calculators import get_output_calculator
from datasets import get_dataset, create_matching_coords_z, create_input_space_scaled
from inference_unet_old import save_volume_as_nii


def analyze():
    parser = argparse.ArgumentParser(
        prog="Run the INR on a dataset", description="Run the INR on a dataset"
    )
    parser.add_argument("model_path")
    parser.add_argument("config_path")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    cfg = parse_cfg(Path(args.config_path))
    model = get_model(cfg)
    print(model)
    model.load_state_dict(torch.load(args.model_path))
    model.to(device)
    model.eval()

    dataset, _, _ = get_dataset(cfg)
    output_calculator = get_output_calculator(cfg, dataset=dataset, device=device)

    with torch.no_grad():
        nifti = nib.load(cfg['paths']['hires'])
        lores_nifti = nib.load(cfg['paths']['lores'])

        mask = nib.load(cfg['paths']['recon_mask'])
        mask_data = mask.get_fdata().astype(bool)

        bvals = parse_bvals(cfg['paths']['fsl_bvals'])
        b0_idx = bvals < cfg['bval_delta']
        b = cfg['shells'][0]
        dwi_idx = (bvals > b - cfg['bval_delta']) & (bvals < b + cfg['bval_delta'])

        _, _, lz, _ = lores_nifti.header.get_zooms()
        hx, hy, hz, _ = nifti.header.get_zooms()
        input_coor = create_input_space_scaled(nifti.shape[:3], (hx, hy, hz))
        input_coor = input_coor[mask_data]
        #input_coor = input_coor.reshape(-1, 3)

        outs = []
        coeff_out = []
        for chunk in torch.chunk(input_coor, 1000):
            chunk = chunk.to(device)
            model_out = model(chunk, inference=True)
            output, kwargs = output_calculator.output_from_model_out(model_out)
            coeff_out.append(model_out.cpu().numpy())
            outs.append(output.cpu().numpy())

        output = np.concatenate(outs)
        output_coeff = np.concatenate(coeff_out)
        out_3d = np.zeros((*nifti.shape[:-1], output.shape[-1]))

        out_3d_coeff = np.zeros((*nifti.shape[:-1], output_coeff.shape[-1]))
        out_3d_coeff[mask_data] = output_coeff

        out_3d[mask_data] = output
        out_3d *= dataset.get_scale()

        hires_data = nifti.get_fdata()

        hires_data[..., dwi_idx] = out_3d
        hires_data = hires_data[..., (dwi_idx|b0_idx)]
        #output = output.reshape(*nifti.shape[:3], -1)
        save_volume_as_nii(hires_data, Path(cfg['paths']['output'])/cfg['experiment_name']/'inr_out.nii.gz', affine=nifti.affine, header=nifti.header)
        save_volume_as_nii(out_3d_coeff, Path(cfg['paths']['output'])/cfg['experiment_name']/'inr_coeff_out.nii.gz', affine=nifti.affine, header=nifti.header)


if __name__ == "__main__":
    analyze()
