from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import (
    create_input_space_scaled,
)
from output_calculators import OutputCalculator


@dataclass
class INRMultiTrainer:
    model: torch.nn.Module
    dataloader: DataLoader
    loss_fn: Callable
    optimizer: torch.optim.Optimizer
    output_calculator: OutputCalculator
    cfg: dict
    device: str
    scheduler: torch.optim.lr_scheduler.LRScheduler = None
    val_dataloader : DataLoader = None

    def __post_init__(self):
        self.wandb_log = self.cfg["log_freq"] > 0
        if self.wandb_log:
            wandb.watch(self.model, log="all", log_freq=self.cfg["log_freq"])

        self.model.to(self.device)

    def train(self):
        avg_loss = []
        for _ in range(self.cfg["train_cfg"]["epochs"]):
            losses = []
            for i, (hires_coords, weights, dwi, hires) in enumerate(tqdm(self.dataloader)):
                self.model.train()
                hires_coords = hires_coords.to(self.device)
                weights = weights.to(self.device)
                hires = hires.to(self.device)
                dwi = dwi.to(self.device)

                self.optimizer.zero_grad()

                model_out = self.model(hires_coords.reshape(-1, 3))
                if self.cfg.get("fit_b0",False):
                    b0 = model_out[:, [0]]
                    model_out = model_out[:, 1:]
                output, kwargs = self.output_calculator.output_from_model_out(model_out)
                if self.cfg.get("fit_b0",False):
                    output = torch.concat([b0, output], dim=-1)
                output = output.reshape(-1, hires_coords.shape[-2], dwi.shape[-1])

                loss = self.loss_fn(output, weights, hires, dwi, **kwargs)

                loss.backward()
                # torch.nn.utils.clip_grad_value_(self.model.parameters(), 0.5)
                self.optimizer.step()

                loss_item = loss.item()
                losses.append(loss_item)

            mean_loss = np.array(losses).mean()

            if self.wandb_log:
                wandb.log({"loss": mean_loss})
                # self.log_progress_image()

            if self.scheduler:
                self.scheduler.step()

            avg_loss.append(mean_loss)

    def log_progress_image(self) -> None:
        pass

    def create_full_output_image(self, ref_nifti, mask_data) -> Any:
        hx, hy, hz, _ = ref_nifti.header.get_zooms()
        remainder = self.dataloader.dataset.get_remainder()
        if remainder > 0:
            mask_data = mask_data[:, :, :-remainder]
        fit_size = (ref_nifti.shape[0], ref_nifti.shape[1], ref_nifti.shape[2] - remainder)
        input_coor = create_input_space_scaled(fit_size, (hx, hy, hz))
        input_coor = input_coor[mask_data]

        outs = []
        coeff_out = []
        b0_out = []
        with torch.no_grad():
            for chunk in torch.chunk(input_coor, 1000):
                chunk = chunk.to(self.device)
                model_out = self.model(chunk, inference=True)
                if self.cfg.get("fit_b0",False):
                    b0 = model_out[:, [0]]
                    model_out = model_out[:, 1:]
                    b0_out.append(b0.cpu().numpy())
                output, kwargs = self.output_calculator.output_from_model_out(model_out)
                coeff_out.append(model_out.cpu().numpy())
                outs.append(output.cpu().numpy())

        output = np.concatenate(outs)
        out_3d = np.zeros((*fit_size, ref_nifti.shape[-1]))
        dwi_idx = self.dataloader.dataset.get_dwi_idx()
        out_mask = out_3d[mask_data]
        out_mask[:, dwi_idx] = output
        out_3d[mask_data] = out_mask

        if self.cfg.get("fit_b0", False):
            b0s = np.concatenate(b0_out)
            out_mask = out_3d[mask_data]
            out_mask[:, ~dwi_idx] = b0s
            out_3d[mask_data] = out_mask
            out_3d *= self.dataloader.dataset.get_scale()
        else:
            out_3d *= self.dataloader.dataset.get_scale()
            hires_data = ref_nifti.get_fdata()
            if remainder > 0:
                hires_data = hires_data[:, :, :-remainder]
            out_mask = out_3d[mask_data]
            hires_mask = hires_data[mask_data]
            out_mask[:, ~dwi_idx] = hires_mask[:, ~dwi_idx]
            out_3d[mask_data] = out_mask

        out_3d = np.concat([out_3d, np.zeros((*out_3d.shape[:2], remainder, out_3d.shape[-1]))], axis=2)
        # output = output.reshape(*nifti.shape[:3], -1)
        return out_3d


@dataclass
class Up3dTrainer:
    model: torch.nn.Module
    dataloader: DataLoader
    loss_fn: Callable
    optimizer: torch.optim.Optimizer
    cfg: dict
    device: str
    val_dataloader: DataLoader = None
    scheduler: torch.optim.lr_scheduler.LRScheduler = None

    def __post_init__(self):
        self.log_freq = self.cfg["log_freq"]
        self.val_freq = self.cfg["val_freq"]
        self.epochs = self.cfg["train_cfg"]["epochs"]
        self.wandb_log = self.log_freq > 0
        if self.wandb_log:
            wandb.watch(self.model, log="all", log_freq=self.log_freq)

        self.model.to(self.device)

    def transform_pairs(self, slices, labels):  # , masks):
        noise = torch.randn(slices.shape, device=self.device) * 0.05

        return slices+noise, labels  # , masks

    def train(self):
        avg_loss = []
        best_loss = np.inf
        for epoch in range(self.epochs):
            losses = []
            for i, (low_res, grads, z_corr) in enumerate(tqdm(self.dataloader)):
                self.model.train()
                low_res = low_res.to(self.device)[:, None, ...]
                grads = grads.to(self.device)[:, None, ...]
                # low_res, grads =  self.transform_pairs(low_res, grads)
                # masks = masks.to(self.device)[:, None, ...]

                model_out = self.model(low_res, grads.shape[-3:])
                use_grad_loss = (epoch > 0) | (i > 500)
                loss = self.loss_fn(model_out, grads, grads=use_grad_loss)

                loss.backward()
                # torch.nn.utils.clip_grad_value_(self.model.parameters(), 0.5)
                if ((i+1)%5 == 0):
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                if (self.val_dataloader is not None) & ((i + 1) % self.val_freq == 0):
                    print("validating")
                    val_loss = self.validate()
                    if val_loss < best_loss:
                        best_loss = val_loss
                        output_folder = (
                            Path(self.cfg["paths"]["output"])
                            / self.cfg["experiment_name"]
                        )
                        file_inf = self.cfg.get("experiment_name", "test")
                        torch.save(
                            self.model.state_dict(),
                            output_folder / f"model_best_val_{file_inf}.pt",
                        )

                loss_item = loss.item()
                if i % self.log_freq == 0:
                    print(loss_item)
                    self.log_progress_image()
                    wandb.log({"loss": loss_item})
                    output_folder = (
                        Path(self.cfg["paths"]["output"]) / self.cfg["experiment_name"]
                    )
                    file_inf = self.cfg.get("experiment_name", "test")
                    torch.save(
                        self.model.state_dict(),
                        output_folder / f"model_checkpoint_{file_inf}.pt",
                    )

                losses.append(loss_item)

            mean_loss = np.array(losses).mean()
            wandb.log({"mean_loss": mean_loss})

            if (self.scheduler is not None) & (
                (epoch + 1) % self.cfg.get("step_freq", 3) == 0
            ):
                self.scheduler.step()
                print("step")

            avg_loss.append(mean_loss)

    def validate(self):
        self.model.eval()
        with torch.no_grad():
            losses = []
            for low_res, grads, z_corr in self.val_dataloader:
                low_res = low_res.to(self.device)[:, None, ...]
                grads = grads.to(self.device)[:, None, ...]
                model_out = self.model(low_res, grads.shape[-3:], z_corr=z_corr)
                loss = self.loss_fn(model_out, grads)
                losses.append(loss.item())

            mean_val_loss = np.array(losses).mean()
            wandb.log({"val_loss": mean_val_loss}, commit=False)
        return mean_val_loss

    def log_progress_image(self) -> None:
        self.model.eval()
        slice_id = self.cfg["train_cfg"]["slice_id"]
        temp_dataloader = DataLoader(self.dataloader.dataset, 1, shuffle=True)
        with torch.no_grad():
            for low_res, grads, z_corr in temp_dataloader:
                low_res = low_res[:, None, :, :].to(self.device)
                out_img = self.model(low_res, grads.shape[-3:], z_corr=z_corr).cpu().numpy()
                break

        label_img = grads[0].cpu().numpy()
        out_img = out_img[0, 0]
        input_img = torch.nn.functional.interpolate(low_res, label_img.shape, mode="nearest")[0, 0].cpu().numpy()

        if out_img.ndim > 2:
            label_img = label_img[..., slice_id, :].T
            out_img = out_img[..., slice_id, :].T
            input_img = input_img[..., slice_id, :].T

        out_img = np.concatenate([input_img, out_img, label_img], axis=1)
        out_img -= out_img.min()
        out_img /= out_img.max()
        out_img *= 255
        wandb_image = wandb.Image(np.flipud(out_img), normalize=False)
        wandb.log({"progress image": wandb_image}, commit=False)


TRAINERS = {
    "up3d2": Up3dTrainer,
    "multiinr": INRMultiTrainer,
}


def get_trainer(cfg, **kwargs):
    trainer = TRAINERS[cfg["trainer"]]
    return trainer(cfg=cfg, **kwargs)
