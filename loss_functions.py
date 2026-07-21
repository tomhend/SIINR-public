from typing import Callable
from functools import partial
from datasets import grad_mag_batch
import torch.nn
from ssim_3d import ssim3D

def neg_con_mse_loss(
    output: torch.Tensor,
    labels: torch.Tensor,
    neg_values: torch.Tensor,
    _lambda: torch.Tensor,
    *args,
    **kwargs
) -> torch.Tensor:
    loss = (torch.abs((output - labels))).sum(dim=1).mean()
    # loss += (neg_values**2).sum(dim=1).mean() * 1
    return loss


def neg_con_mse_loss_ms(
    output: torch.Tensor,
    labels: torch.Tensor,
    neg_values: torch.Tensor,
    _lambda: torch.Tensor,
    *args,
    **kwargs
) -> torch.Tensor:
    n_grads = (
        labels.shape[-1] - 1
    ) / 2  # rough estimate of the number of directions per shell (unreliable)
    loss = (output - labels) ** 2
    loss[:, -1] = loss[:, -1] * n_grads  # weigh b0's
    loss = loss.sum(dim=1).mean()
    loss += (neg_values**2).sum(dim=1).mean() * 1
    return loss


def grad_inr_loss(outputs, weights, grads_label, dwi_label, weight, *args, **kwargs):
    sobel_3d_x = torch.tensor(
        [
            [[1, 2, 1], [2, 4, 2], [1, 2, 1]],
            [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            [[-1, -2, -1], [-2, -4, -2], [-1, -2, -1]],
        ],
        device=outputs.device,
        dtype=torch.float32,
    )
    sobel_3d_y = sobel_3d_x.permute(1, 2, 0)
    sobel_3d_z = sobel_3d_x.permute(2, 0, 1)
    outputs = outputs.reshape(-1, outputs.shape[1], 3, 3, 3, outputs.shape[-1])
    x_grad = (outputs * sobel_3d_x[..., None]).sum(dim=(-4, -3, -2)) / 32
    y_grad = (outputs * sobel_3d_y[..., None]).sum(dim=(-4, -3, -2)) / 32
    z_grad = (outputs * sobel_3d_z[..., None]).sum(dim=(-4, -3, -2)) / 32
    grad_out = torch.sqrt(x_grad**2 + y_grad**2 + z_grad**2)
    dwi_out = (outputs[:, :, 1, 1, 1] * weights[..., None]).sum(dim=1) / weights.sum(dim=1)[:, None]

    grad_loss = ((grad_out - grads_label) ** 2).sum(dim=-1).mean()
    dwi_loss = ((dwi_out - dwi_label) ** 2).sum(dim=-1).mean()

    return grad_loss * weight + dwi_loss


def multi_inr_loss(outputs, weights, hires_label, dwi_label, weight, *args, **kwargs):
    dwi_out = (outputs * weights[..., None]).sum(dim=1) / weights.sum(dim=1)[...,None]

    grad_loss = (((outputs - hires_label) ** 2)).sum(dim=-1).mean()
    dwi_loss = ((dwi_out - dwi_label) ** 2).sum(dim=-1).mean()

    return grad_loss * weight + dwi_loss


def grad_l2_loss_3d(outputs: torch.Tensor, labels: torch.Tensor, grads=True, grad_weight = 1):
    if grads:
        out_grad = grad_mag_batch(outputs)
        label_grad = grad_mag_batch(labels)

        grad_loss = ((out_grad - label_grad) ** 2).mean()
    else:
        grad_loss = 0

    l2_loss = ((outputs - labels) ** 2).mean()
    return grad_weight*grad_loss + l2_loss


def ssim_l2_loss_3d(outputs: torch.Tensor, labels: torch.Tensor, grads=True, grad_weight = 1):
    if grads:
        ssim_loss = 1-ssim3D(outputs, labels)
    else:
        ssim_loss = 0

    l2_loss = ((outputs - labels) ** 2).mean()
    return ssim_loss + l2_loss


def l2_loss_3d(outputs: torch.Tensor, labels: torch.Tensor):
    return ((outputs - labels) ** 2).mean()


def create_neg_con_mse_loss(cfg: dict, *args, **kwargs) -> Callable:
    _lambda = torch.tensor(cfg["train_cfg"].get("lambda", 0), dtype=torch.float)
    return partial(neg_con_mse_loss, _lambda=_lambda)


def create_neg_con_mse_loss_ms(cfg: dict, *args, **kwargs) -> Callable:
    _lambda = torch.tensor(cfg["train_cfg"].get("lambda", 0), dtype=torch.float)
    return partial(neg_con_mse_loss_ms, _lambda=_lambda)


def create_grad_loss(cfg: dict, *args, **kwargs):
    return partial(grad_l2_loss_3d, grad_weight=cfg["train_cfg"]["grad_weight"])

def create_ssim_loss(cfg: dict, *args, **kwargs):
    return ssim_l2_loss_3d

def create_l2_loss(cfg: dict, *args, **kwargs):
    return l2_loss_3d


def create_grad_inr(cfg: dict, *args, **kwargs):
    return partial(grad_inr_loss, weight=cfg["train_cfg"]["grad_weight"])


def create_multi_inr(cfg: dict, *args, **kwargs):
    return partial(multi_inr_loss, weight=cfg["train_cfg"]["grad_weight"])


LOSS_FUNCTIONS = {
    "singleshell_csd_loss": create_neg_con_mse_loss,
    "multishell_csd_loss": create_neg_con_mse_loss_ms,
    "grad_loss": create_grad_loss,
    "ssim_loss": create_ssim_loss,
    "l2_loss": create_l2_loss,
    "grad_inr_loss": create_grad_inr,
    "multi_inr_loss": create_multi_inr,
}


def get_loss_function(cfg: dict, *args, **kwargs) -> Callable:
    constructor = LOSS_FUNCTIONS.get(cfg["loss_function_name"], None)
    if constructor is None:
        raise Exception("Loss function name not recognized")
    return constructor(cfg, args, kwargs)
