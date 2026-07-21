# Taken from https://github.com/MunzerDw/NODF-HashEnc/tree/main
# https://github.com/MunzerDw/NODF-HashEnc/blob/main/models/posterior.py

import os
from pathlib import Path

import numpy as np
import torch
from torch.distributions.multivariate_normal import MultivariateNormal
from datasets import get_dataset, create_matching_coords_z, create_input_space_scaled, get_idx_weight
from models import get_model
from output_calculators import get_output_calculator
import copy
import nibabel as nib
from tqdm import tqdm
from utils import parse_bvals, cartesian_to_spherical
from scipy.special import gamma
from dipy.segment.mask import applymask
from dipy.io.gradients import read_bvals_bvecs
from dipy.reconst.shm import real_sh_tournier

def measurement_error_var_estimator(data_b0: np.array, mask: np.array = None):
    """
    Estimate the variance of the measurement error for a given b0 image.

    data_b0: b0 image
    mask: mask image
    """
    if mask is not None:
        data_b0 = applymask(data_b0, mask)
    data_b0 = np.divide(data_b0, np.mean(data_b0, axis=3)[:, :, :, np.newaxis])
    sigma2_v = np.nanstd(np.where(data_b0 != 0, data_b0, np.nan), axis=3) ** 2
    sigma2_hat = np.nanmean(sigma2_v)
    return sigma2_hat


def matern_spec_density(omega: float, rho: float, nu: float):
    """
    Spectral density for a Matern covariance function. Form can be found in Dutordoir et. al 2020 supplement.

    omega: frequency
    rho: lengthscale
    nu: differentiability
    """
    term1 = (
        (2**3) * (np.pi ** (3 / 2)) * gamma(nu + (3 / 2)) * np.power(2 * nu, nu)
    ) / (gamma(nu) * np.power(rho, 2 * nu))
    term2 = np.power(
        ((2 * nu) / np.power(rho, 2)) + (4 * (np.pi**2) * np.power(omega, 2)),
        -(nu + (3 / 2)),
    )
    return term1 * term2


def get_phi_r_tensors(cfg):
    """
    Get Phi and R tensors.

    args: arguments
    ODFSPACE: flag to use ODF space

    returns:
        Phi_tensor: torch.Tensor (K x M)
        R_tensor: (M x M)
    """
    # load bvals and bvecs
    bvals, bvecs = read_bvals_bvecs(cfg["paths"]["fsl_bvals"], cfg["paths"]["fsl_bvecs"])

    # get b0 and b-shel indices, and their b vectors
    b_bval_indices = np.where(
        (bvals >= cfg["shells"][0] - cfg["bval_delta"]) & (bvals <= cfg["shells"][0] + cfg["bval_delta"])
    )[0]
    bvecs_b = bvecs[b_bval_indices]  # we take the first M b vectors

    # function mapping: convert bvecs to spherical coordinates
    x_obs = cartesian_to_spherical(bvecs_b)
    theta_obs = x_obs[:, 1]
    phi_obs = x_obs[:, 2]
    Phi, _, n = real_sh_tournier(cfg["train_cfg"]["lmax"], theta_obs, phi_obs, legacy=False)
    Phi_tensor = torch.from_numpy(Phi).float()

    R_tensor = torch.from_numpy(
        np.diag(1 / matern_spec_density(np.sqrt(n * (n + 1)), cfg["posterior"]["ro"], cfg["posterior"]["nu"]))
    ).float()

    return Phi_tensor, R_tensor


class FVRF(torch.nn.Module):
    """
    Function-valued random field.
    """

    def __init__(self, cfg):
        super().__init__()
        
        model = get_model(cfg)
        model_path = Path(cfg["paths"]["model"])
        model.load_state_dict(torch.load(model_path)) # fix path

        nifti = nib.load(cfg['paths']['hires'])
        hx, hy, hz, _ = nifti.header.get_zooms()

        lores_nifti = nib.load(cfg['paths']['lores'])
        lx, ly, lz, _ = lores_nifti.header.get_zooms()

        self.hi_coords = create_input_space_scaled(nifti.shape[:3], (hx, hy, hz))
        self.idx, weights = get_idx_weight(lores_nifti.shape[2], nifti.shape[2])
        x_ones = torch.ones(nifti.shape[0])
        y_ones = torch.ones(nifti.shape[1])
        weights_3d = torch.einsum("a, b, cd -> abcd", x_ones, y_ones, weights)
        # self.lo_to_hi = self.hi_coords[:,:,self.idx]

        self.mask_hi = nib.load(cfg['paths']['recon_mask']).get_fdata().astype(bool)
        self.mask_lo = nib.load(cfg['paths']['lores_mask']).get_fdata().astype(bool)

        # self.lo_coords = self.lo_coords[self.mask_lo]
        # self.lo_to_hi = self.lo_to_hi[self.mask_lo]
        self.weights = weights_3d[self.mask_lo]

        signal = nib.load(cfg["paths"]["lores"]).get_fdata()
        sigma2_w = cfg['posterior']['sigma2_w']
        bvals = parse_bvals(cfg["paths"]["fsl_bvals"])
        b_bval_indices = np.where(
            (bvals >= cfg["shells"][0] - cfg["bval_delta"]) & (bvals <= cfg["shells"][0] + cfg["bval_delta"])
        )[0]
        signal = signal[..., b_bval_indices]
        signal = signal/np.percentile(signal, 99)
        # Measurement error variance
        if cfg['posterior'].get('sigma2_e', False):
            sigma2_e = cfg['posterior']['sigma2_e']
        else:
            print(f"Estimating the variance of the measurement error for a given b0 image.")
            # get b0 and b-shel indices, and their b vectors
            b0_bval_indices = np.where(bvals < 100)[0]
            # load signal
            img = nib.load(cfg["paths"]["hires"])
            signal_raw = img.get_fdata()  # X, Y, Z, b
            
            # to prevent division by very small numbers
            signal_raw[signal_raw <= 1e-2] = 1e-2

            # estimate measurement error variance
            sigma2_e = measurement_error_var_estimator(
                signal_raw[..., b0_bval_indices], mask=self.mask_hi
            )
            print('Variance of the measurement error:', sigma2_e)

        self.cfg = cfg
        self.Phi_tensor, self.R_tensor = get_phi_r_tensors(cfg)
        self.sigma2_w = sigma2_w
        self.sigma2_e = sigma2_e
        self.model = model
        self.signal = torch.tensor(signal[self.mask_lo], dtype=torch.float)
        self.K = self.Phi_tensor.shape[1]

        # calculate model inferences
        self.chat = self._get_chat()
        self.X, self.X_hi = self._get_X()
        self.r = self.X.shape[1]

        # calculate W posterior mean and covariance
        vec_W_post_mean, vec_W_post_cov = self._get_W_post()
        
        self.vec_W_post_mean = vec_W_post_mean
        self.vec_W_post_cov = vec_W_post_cov

    def sample_posterior_pointwise(self, mask, npost_samps=250):
        """
        Sample the point-wise posteriors of the ODF coefficients
        
        mask: mask of region of interest, torch.Tensor (X x Y x Z)
        npost_samps: number of samles to generate, int
        
        returns:
            post_samples_chat: torch.Tensor (npost_samps, N, K), 
                generate ODF coefficients from posterior field for the region of interest
        """
        
        # get coords region of interest
        coords = self.hi_coords[mask]

        # get X region of interest
        Xi_evals_3d = torch.zeros((*self.hi_coords.shape[:-1], self.X.shape[-1]))
        Xi_evals_3d[self.mask_hi] = self.X_hi
        Xi_evals = Xi_evals_3d[mask].T

        # get chat region of interest
        chat_3d = torch.zeros((*self.hi_coords.shape[:-1], self.chat.shape[-1]))
        chat_3d[self.mask_hi] = self.chat
        chat = chat_3d[mask]
        
        Nv = coords.shape[0]
        device = torch.device(coords.device)
        
        vec_W_post_mean = self.vec_W_post_mean.to(device)
        vec_W_post_cov = self.vec_W_post_cov.to(device)
        
        Ik = torch.eye(self.K).to(device)
        I_rig = torch.eye(vec_W_post_cov.shape[0]).to(device) * 1e-10
        vec_W_post_cov = vec_W_post_cov + I_rig

        post_mean_c_lst = []
        post_cov_c_lst = []
        # get ODF coefficient means and covariances for all voxels
        for iv in tqdm(range(Nv)): # TODO: optimize this calculation
            XiV_I = torch.kron(Xi_evals[:, iv : iv + 1].T, Ik)
            post_mean_c = torch.squeeze(XiV_I @ vec_W_post_mean)
            post_cov_c = XiV_I @ vec_W_post_cov @ XiV_I.T
            post_mean_c_lst.append(post_mean_c.detach())
            post_cov_c_lst.append(post_cov_c.detach())

        Post_mean_c = torch.stack(post_mean_c_lst, 0)
        Post_cov_c = torch.stack(post_cov_c_lst, 0)

        #C_mu_tensor = chat[:, 0:1]

        #Post_mean_coefs = torch.column_stack((C_mu_tensor, Post_mean_c))
        # Post_cov_mats = torch.zeros((Post_mean_c.shape[0], self.K, self.K)).to(
        #     device
        # )
        
        # Post_cov_mats[:, 0, 0] = self.args.sigma2_mu * torch.ones(
        #     Post_cov_mats.shape[0]
        # )
        # Post_cov_mats[:, 0, 0] = self.cfg["posterior"]["sigma2_w"] * torch.ones(
        #     Post_cov_mats.shape[0]
        # )
        # Post_cov_mats = Post_cov_c

        posterior_field = MultivariateNormal(Post_mean_c, Post_cov_c)
        return posterior_field.sample((npost_samps,))
    
    def sample_posterior_W(self, mask, npost_samps=250):
        """
        Sample the posterior of W and evaluate the ODF coefficients
        
        mask: mask of region of interest, torch.Tensor (X x Y x Z)
        npost_samps: number of samles to generate, int
        
        returns:
            post_samples_chat: torch.Tensor (npost_samps, N, K), 
                generate ODF coefficients from posterior field for the region of interest
        """
        
        # get coords region of interest
        coords = self.hi_coords[mask]
        # get X region of interest
        Xi_evals_3d = torch.zeros((*self.hi_coords.shape[:-1], self.X.shape[-1]))
        Xi_evals_3d[self.mask_hi] = self.X_hi
        Xi_evals = Xi_evals_3d[mask].T

        # get chat region of interest
        chat_3d = torch.zeros((*self.hi_coords.shape[:-1], self.chat.shape[-1]))
        chat_3d[self.mask_hi] = self.chat
        chat = chat_3d[mask]
        
        #Nv = coords.shape[0]
        device = torch.device(coords.device)
        
        vec_W_post_mean = self.vec_W_post_mean.to(device)
        vec_W_post_cov = self.vec_W_post_cov.to(device)
        
        Ik = torch.eye(self.K - 1).to(device) # (K - 1, K - 1)
        # if self.model.args.use_baseline:
        #     I_rig = torch.eye(vec_W_post_cov.shape[0]).to(device) * 1e-9
        #     vec_W_post_cov = vec_W_post_cov + I_rig

        posterior_field = MultivariateNormal(vec_W_post_mean.squeeze(-1), vec_W_post_cov)
        samples = posterior_field.sample((npost_samps,)).T # (r * (K - 1), S)

        # post_samples_lst = []
        # for iv in tqdm(range(Nv)):  # TODO: optimize this calculation
        #     # get from W to ODF coefficients using the network basis evaluations
        #     XiV = Xi_evals[:, iv : iv + 1].T # (1, r)
        #     XiV_I = torch.kron(XiV, Ik) # (K - 1, r * (K - 1))
        #     post_samples = XiV_I @ samples # (K - 1, S)
        #     post_samples = torch.squeeze(post_samples) # (K - 1, S)
        #     post_samples_lst.append(post_samples.detach())
        # Post_samples = torch.stack(post_samples_lst, 0) # (N, K - 1, S)
        
        XV_I = torch.kron(Xi_evals.T, Ik) # (S, r * (K - 1))
        Post_samples = XV_I @ samples # (N * (K - 1), S)
        Post_samples = Post_samples.reshape(Xi_evals.shape[1], Ik.shape[0], Post_samples.shape[-1]) # (N, (K - 1), S)
        
        Post_samples = torch.swapaxes(Post_samples, 1, 2) # (N, S, K - 1)

        # C_mu_tensor_means = chat[:, 0:1]
        #
        # # option 1: select mean C_mu_tensor
        # # C_mu_tensor_samples = C_mu_tensor_means.unsqueeze(-1).repeat(1, npost_samps, 1)
        #
        # # option 2: sample C_mu_tensor from mean (C_mu_tensor_means) and covariance sigma2_mu
        # C_mu_tensor_covs = self.args.sigma2_mu * torch.ones(
        #     (C_mu_tensor_means.shape[0], 1, 1)
        # )
        # C_mu_tensor_posterior_field = MultivariateNormal(C_mu_tensor_means, C_mu_tensor_covs)
        # C_mu_tensor_samples = C_mu_tensor_posterior_field.sample((npost_samps,))
        # C_mu_tensor_samples = torch.swapaxes(C_mu_tensor_samples, 0, 1) # (N X S X 1)

        # post_samples_chat = torch.cat((C_mu_tensor_samples, Post_samples), dim=-1)
        post_samples_chat = torch.swapaxes(Post_samples, 0, 1)

        return post_samples_chat
    
    def evaluate_posterior_W_mean(self, mask):
        """
        Use the posterior W mean to evaluate the ODF coefficients
        
        mask: mask of region of interest, torch.Tensor (X x Y x Z)
        
        returns:
            post_samples_chat: torch.Tensor (npost_samps, N, K), 
                generate ODF coefficients from posterior field for the region of interest
        """
        
        # get coords region of interest
        mask_full = nib.load(self.args.mask_file).get_fdata().astype(bool)  # X x Y x Z
        coords_3d = torch.zeros((*mask_full.shape, self.coords.shape[-1]))
        coords_3d[mask_full] = self.coords
        coords = coords_3d[mask]
        # get X region of interest
        Xi_evals_3d = torch.zeros((*mask_full.shape, self.X.shape[-1]))
        Xi_evals_3d[mask_full] = self.X
        Xi_evals = Xi_evals_3d[mask].T # (r, N)

        # get chat region of interest
        chat_3d = torch.zeros((*mask_full.shape, self.chat.shape[-1]))
        chat_3d[mask_full] = self.chat
        chat = chat_3d[mask]
        
        Nv = coords.shape[0]
        device = torch.device(coords.device)
        
        vec_W_post_mean = self.vec_W_post_mean.to(device)
        vec_W_post_cov = self.vec_W_post_cov.to(device)
        
        Ik = torch.eye(self.K - 1).to(device) # (K - 1, K - 1)
        if self.model.args.use_baseline:
            I_rig = torch.eye(vec_W_post_cov.shape[0]).to(device) * 1e-9
            vec_W_post_cov = vec_W_post_cov + I_rig

        samples = vec_W_post_mean
        
        XV_I = torch.kron(Xi_evals.T, Ik) # (S, r * (K - 1))
        Post_samples = XV_I @ samples # (N * (K - 1), S)
        Post_samples = Post_samples.reshape(Xi_evals.shape[1], Ik.shape[0], Post_samples.shape[-1]) # (N, (K - 1), S)
        
        Post_samples = torch.swapaxes(Post_samples, 1, 2) # (N, S, K - 1)

        C_mu_tensor_means = chat[:, 0:1]
        
        # select mean C_mu_tensor
        C_mu_tensor_samples = C_mu_tensor_means.unsqueeze(-1).repeat(1, 1, 1)

        post_samples_chat = torch.cat((C_mu_tensor_samples, Post_samples), dim=-1)
        post_samples_chat = torch.swapaxes(post_samples_chat, 0, 1)

        return post_samples_chat
        
    def _get_W_post(self):
        """
        Get W posterior mean and covariance
        
        returns:
            vec_W_post_mean: torch.Tensor () W posterior mean
            vec_W_post_cov: torch.Tensor () W posterior covariance
        """
        mean_path = Path(self.cfg["paths"]["output"])/self.cfg["experiment_name"]/'vec_W_post_mean.pt'
        cov_path = Path(self.cfg["paths"]["output"])/self.cfg["experiment_name"]/'vec_W_post_cov.pt'

        if os.path.exists(mean_path) and os.path.exists(cov_path):
            print(f"Using saved vec_W_post_mean.pt and vec_W_post_cov.pt from {mean_path} and {cov_path}")
            vec_W_post_mean = torch.load(mean_path)
            vec_W_post_cov = torch.load(cov_path)
            return vec_W_post_mean, vec_W_post_cov
        
        #chat = self.chat # (N, K)
        Xi_v = self.X.T # (r, N)
        
        #C_mu_tensor = chat[:, 0:1]
        #signal_centered = self.signal.T - self.Phi_tensor[:, 0:1] @ C_mu_tensor.T # (M, N)

        r = Xi_v.shape[0]

        # replace xi_v with the averaged one, replace signal with low-res one
        # Don't do recentering

        Lambda = (1 / self.sigma2_e) * (
            (self.sigma2_e / self.sigma2_w)
            * torch.kron(torch.eye(r), self.R_tensor)
            + torch.kron(Xi_v @ Xi_v.T, self.Phi_tensor.T @ self.Phi_tensor)
        ) # (r * (K - 1), r * (K - 1))
        Lambda_inv = torch.linalg.inv(Lambda) # (r * (K - 1), r * (K - 1))

        pyz_prod = (self.Phi_tensor.T @ self.signal.T @ Xi_v.T).T.reshape(-1, 1) # (r * (K - 1), 1)
        post_mean_w = (1 / self.sigma2_e) * Lambda_inv @ pyz_prod # (r * (K - 1), 1)
        
        # save posterior
        torch.save(
            post_mean_w.cpu().detach(),
            mean_path,
        )
        torch.save(
            Lambda_inv.cpu().detach(),
            cov_path,
        )
        
        return post_mean_w, Lambda_inv
        
    def _get_chat(self):
        """
        Get the ODF coefficients for the model
        
        returns:
            chat: torch.Tensor (N, K) predicted ODF coefficients
        """
        
        chat_path = Path(self.cfg["paths"]["output"])/'name'
        if chat_path.exists():
            print(f"Using saved pointwise_estimates.pt from {chat_path}")
            chat = torch.load(chat_path)
            return chat

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)
        self.model.eval()

        with torch.no_grad():
            outs = []
            for chunk in torch.chunk(self.hi_coords[self.mask_hi], 1000):
                chunk = chunk.to(device)
                model_out = self.model(chunk, inference=True)
                outs.append(model_out.cpu())
            output = torch.concatenate(outs)
            #output = output.reshape(*nifti.shape[:3], -1)

        return output
    
    def _get_X(self):
        """
        Get the basis evaluations for the model
        
        returns:
            X: torch.Tensor (N, r) predicted network basis function evaluations
        """

        X_path = Path(self.cfg["paths"]["output"]) / 'name'
        if X_path.exists():
            print(f"Using saved pointwise_estimates.pt from {X_path}")
            chat = torch.load(X_path)
            return chat

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)
        self.model.eval()
        lo_to_hi = self.hi_coords[:, :, self.idx]
        lo_to_hi = lo_to_hi[self.mask_lo]

        with torch.no_grad():
            outs = []
            for weight, chunk in zip(torch.chunk(self.weights, 1000),torch.chunk(lo_to_hi, 1000)):
                chunk = chunk.to(device)
                weight = weight.to(device)
                model_out = self.model(chunk.reshape(-1, 3), inference=True, base=True)
                model_out = model_out.reshape(-1, lo_to_hi.shape[-2], model_out.shape[-1])
                dwi_out = (model_out * weight[..., None]).sum(dim=1) / weight.sum(dim=1)[..., None]
                outs.append(dwi_out.cpu())
            output = torch.concatenate(outs)

            outs_hi = []
            for chunk in torch.chunk(self.hi_coords[self.mask_hi], 1000):
                chunk = chunk.to(device)
                model_out = self.model(chunk, inference=True, base=True)
                outs_hi.append(model_out.cpu())
            output_hi = torch.concatenate(outs_hi)

            #output = output.reshape(*nifti.shape[:3], -1)

        return output, output_hi


def post_calibration(device, field_model, dataloader_calib, hyper_params, var_grid):
    llk = np.zeros(len(var_grid))

    coordmap_calib = dataloader_calib.dataset.X.to(device)
    data_calib_yvals = dataloader_calib.dataset.Y.to(device)

    Phi_tensor = hyper_params["Phi_tensor"]
    K = Phi_tensor.shape[1]

    for i, svar in enumerate(var_grid):
        sigma2_mu, sigma2_w = var_grid[i]
        hyper_params_i = copy.deepcopy(hyper_params)
        hyper_params_i["sigma2_w"] = sigma2_w
        hyper_params_i["sigma2_mu"] = sigma2_mu
        posterior_field = FVRF(
            field_model, coordmap_calib, data_calib_yvals.T, hyper_params_i
        )
        Post_mean_coefs, Post_cov_mats = posterior_field.compute_predictive_posterior(
            coordmap_calib
        )

        I_N = torch.eye(Phi_tensor.shape[0]).to(device)
        I_N = I_N.reshape((1, Phi_tensor.shape[0], Phi_tensor.shape[0]))
        I_N = I_N.repeat(Post_cov_mats.shape[0], 1, 1)
        Y_pred_mean = Post_mean_coefs @ Phi_tensor.T
        Y_pred_cov = (
            Phi_tensor @ Post_cov_mats @ Phi_tensor.T + hyper_params_i["sigma2_e"] * I_N
        )

        posterior_predictive = MultivariateNormal(Y_pred_mean, Y_pred_cov)
        llk[i] = float(
            posterior_predictive.log_prob(data_calib_yvals).sum().cpu().detach().numpy()
        )

    sigma2_mu_optim, sigma2_w_optim = var_grid[np.argmax(llk)]
    return sigma2_mu_optim, sigma2_w_optim
