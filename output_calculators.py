from typing import Protocol, Any
from torch import Tensor

from diffusion_calculator import DiffusionSignal
from datasets import DiffusionDataset

import numpy as np


class OutputCalculator(Protocol):
    def output_from_model_out(self, model_out: Any) -> Any:
        ...


class CoeffDiff:
    def __init__(self, diff_calculator: Any):
        self.diff_calculator = diff_calculator

    def output_from_model_out(self, model_out: Any) -> tuple[Any, dict[str, Any]]:
        diff_signal = self.diff_calculator.compute_signal_from_coeff(model_out)
        neg_signal = self.diff_calculator.compute_negative_signal(model_out)
        return diff_signal, {"neg_values": neg_signal, "model_out": model_out}


def create_diffusion(
    cfg: dict, dataset: DiffusionDataset, device: str, **kwargs
) -> CoeffDiff:
    directions = dataset.get_directions()
    diff_calculator = DiffusionSignal(
        cfg["train_cfg"]["lmax"],
        cart_bvec=directions,
        device=device,
    )
    return CoeffDiff(diff_calculator)


OUTPUT_CALCULATORS = {
    "diffusion": create_diffusion,
}


def get_output_calculator(cfg: dict, **kwargs) -> OutputCalculator:
    constructor = OUTPUT_CALCULATORS.get(cfg["output_calculator"], None)

    if constructor is None:
        raise Exception("No output calculator for found")
    return constructor(cfg, **kwargs)
