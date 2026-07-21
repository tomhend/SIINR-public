import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from posterior import FVRF
from utils import parse_cfg
import nibabel as nib
import numpy as np
from diffusion_calculator import DiffusionSignal
from utils import parse_bvals, parse_bvecs

from dipy.core.gradients import gradient_table
from dipy.io.gradients import read_bvals_bvecs
import dipy.reconst.dti as dti


def run_posterior():
    cfg = parse_cfg(Path('/software/rocky9/home/th384/SIINR/configs/inr_uq_tum.yaml'))
    out_path = Path(cfg["paths"]["output"])/cfg["experiment_name"]
    if not out_path.exists():
        out_path.mkdir(parents=True)
    field = FVRF(cfg)

    mask_nifti = nib.load(cfg["paths"]["recon_mask"])
    brain_mask = mask_nifti.get_fdata().astype(bool)
    mask = np.zeros_like(brain_mask)
    cx, cy, cz = mask.shape[0]//2, 70, mask.shape[2]//2
    mask[65, :, :] = 1
    #mask[(cx-1):(cx+1),(cy-1):(cy+1),(cz-1):(cz+1)] = 1
    mask *= brain_mask

    dwi_nifti = nib.load(cfg["paths"]["hires"])
    dwi_data = dwi_nifti.get_fdata()

    sel_vox = dwi_data[mask]

    bvecs = parse_bvecs(cfg['paths']['fsl_bvecs'])
    bvals = parse_bvals(cfg['paths']['fsl_bvals'])

    b0_idx = bvals < cfg["bval_delta"]
    bvecs_sel = bvecs[~b0_idx]
    bvals_sel = bvals[~b0_idx]
    diff_calc = DiffusionSignal(cfg['train_cfg']['lmax'], bvecs_sel, bvals_sel)
    rescale_value = np.percentile(dwi_data[..., ~b0_idx], 99)

    output = field.sample_posterior_pointwise(mask, 250)
    #output = field.sample_posterior_W(mask, 250)
    out_signal = diff_calc.compute_signal_from_coeff(output.reshape(-1, output.shape[-1])).cpu().numpy()
    out_signal = out_signal.reshape(*output.shape[:2], -1)*rescale_value
    full_out_signal = np.zeros((*out_signal.shape[:2], sel_vox.shape[-1]))
    full_out_signal[:, :, b0_idx] = sel_vox[:, b0_idx]
    full_out_signal[:, :, ~b0_idx] = out_signal

    signal_mean = full_out_signal.mean(axis=0)
    signal_std = full_out_signal.std(axis=0)
    cva_signal = signal_std/signal_mean

    output_signal_3d = np.zeros(dwi_data.shape)
    output_signal_3d[mask] = cva_signal
    signal_img = nib.Nifti1Image(output_signal_3d, dwi_nifti.affine, dwi_nifti.header)
    nib.save(signal_img, out_path/'signal_cva.nii.gz')

    gtab = gradient_table(bvals, bvecs=bvecs)
    tenmodel = dti.TensorModel(gtab, fit_method="WLS")
    tenfit = tenmodel.fit(full_out_signal)
    fa = tenfit.fa

    fa_mean = fa.mean(axis=0)
    fa_std = fa.std(axis=0)
    cva_fa = fa_std/fa_mean

    fa_025 = np.quantile(fa, 0.025, axis=0)
    fa_975 = np.quantile(fa, 0.975, axis=0)
    names = ['mean_fa.nii.gz', 'quantile025.nii.gz', 'quantile975.nii.gz', 'cva_fa.nii.gz']

    for fa_summary, name in zip([fa_mean, fa_025, fa_975, cva_fa], names):
        output_fa_3d = np.zeros(mask_nifti.shape)
        output_fa_3d[mask] = fa_summary
        fa_img = nib.Nifti1Image(output_fa_3d, dwi_nifti.affine, dwi_nifti.header)
        nib.save(fa_img, out_path/(name))

    adc = tenfit.md
    adc_mean = adc.mean(axis=0)
    adc_std = adc.std(axis=0)
    cva_adc = adc_std/adc_mean

    output_adc_3d = np.zeros(mask_nifti.shape)
    output_adc_3d[mask] = cva_adc
    adc_img = nib.Nifti1Image(output_adc_3d, dwi_nifti.affine, dwi_nifti.header)
    nib.save(adc_img, out_path / 'cva_md.nii.gz')

    output_mean = output.cpu().numpy().mean(axis=0)
    output_std = output.cpu().numpy().std(axis=0)

    output_mean_3d = np.zeros((*mask_nifti.shape, output_mean.shape[-1]))
    output_std_3d = np.zeros_like(output_mean_3d)

    output_mean_3d[mask] = output_mean
    output_std_3d[mask] = output_std

    mean_nifti = nib.Nifti1Image(output_mean_3d, mask_nifti.affine)
    std_nifti = nib.Nifti1Image(output_std_3d, mask_nifti.affine)

    nib.save(mean_nifti, out_path/'coef_mean_uq.nii.gz')
    nib.save(std_nifti, out_path/'coef_std_uq.nii.gz')


if __name__ == "__main__":
    run_posterior()
