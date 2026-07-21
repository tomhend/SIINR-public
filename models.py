import torch.nn as nn
import torch
from nibabel.affines import voxel_sizes

import wandb
from functools import partial


def positional_encoding(
    x: torch.Tensor, lpos: int, sigma: float = None
) -> torch.Tensor:
    if not sigma:
        js = 2 ** torch.arange(lpos).to(x.device) * torch.pi
    else:
        js = 2 ** torch.linspace(0, sigma, lpos).to(x.device) * torch.pi

    jx = js * x
    sin_out = torch.sin(jx)
    cos_out = torch.cos(jx)
    return torch.cat([x, sin_out, cos_out], dim=-1)


def input_mapping(x, B=None):
    if B is None:
        return x
    else:
        x_proj = (2.0 * torch.pi * x) @ B.T
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


def progressive_emb(x_emb: torch.Tensor, t_frac: float) -> torch.Tensor:
    a = torch.ones(x_emb.shape[1]).to(x_emb.device)
    start = int(t_frac * x_emb.shape[1] + 3)
    end = int(t_frac * x_emb.shape[1] + 4)
    a[start:end] = (t_frac * x_emb.shape[1]) - int(t_frac * x_emb.shape[1])
    a[int(end) :] = 0

    return x_emb * a.unsqueeze(dim=0)


def histogram_hook(name):
    def hook(_, _input, output):
        with torch.no_grad():
            wandb.log(
                {
                    f"{name}_input": wandb.Histogram(
                        _input[0].detach().cpu(), num_bins=20
                    )
                }
            )
            wandb.log(
                {f"{name}_output": wandb.Histogram(output.detach().cpu(), num_bins=20)}
            )

    return hook


def calculate_pad(volume, n):
    x, y, z = volume.shape[-3:]
    mx = x % 2**n
    my = y % 2**n
    mz = z % 2**n

    return 2**n - mx, 2**n - my, 2**n - mz


class GradINR(nn.Module):
    def __init__(
        self,
        l_max=8,
        lpos=10,
        hidden_dim=256,
        n_layers=11,
        sigma=None,
        gaussian=True,
        sigma_scale=torch.tensor([1, 1, 1]),
        voxel_size=(2 / 174, 2 / 174, 2 / 174),
    ) -> None:
        super().__init__()

        output_size = (l_max + 1) * (l_max + 2) // 2

        input_size = lpos * 2 if gaussian else lpos * 6 + 3
        self.mlp = nn.Sequential(
            *(
                [nn.Linear(input_size, hidden_dim), nn.ReLU()]
                + [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()] * (n_layers - 1)
                + [nn.Linear(hidden_dim, output_size)]
            )
        )
        self.Lpos = lpos
        self.sigma = sigma
        self.B = (
            nn.Parameter(
                torch.randn([lpos, 3]) * sigma * sigma_scale, requires_grad=False
            )
            if gaussian
            else None
        )
        self.voxel_size = voxel_size

    def forward(self, x_hi, inference=False) -> torch.Tensor:
        vox_x, vox_y, vox_z = self.voxel_size

        x_hi = x_hi[..., None]
        if not inference:
            coor_offset = torch.tensor(
                [
                    [
                        -vox_x,
                        -vox_x,
                        -vox_x,
                        -vox_x,
                        -vox_x,
                        -vox_x,
                        -vox_x,
                        -vox_x,
                        -vox_x,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        vox_x,
                        vox_x,
                        vox_x,
                        vox_x,
                        vox_x,
                        vox_x,
                        vox_x,
                        vox_x,
                        vox_x,
                    ],
                    [
                        -vox_y,
                        -vox_y,
                        -vox_y,
                        0,
                        0,
                        0,
                        vox_y,
                        vox_y,
                        vox_y,
                        -vox_y,
                        -vox_y,
                        -vox_y,
                        0,
                        0,
                        0,
                        vox_y,
                        vox_y,
                        vox_y,
                        -vox_y,
                        -vox_y,
                        -vox_y,
                        0,
                        0,
                        0,
                        vox_y,
                        vox_y,
                        vox_y,
                    ],
                    [
                        -vox_z,
                        0,
                        vox_z,
                        -vox_z,
                        0,
                        vox_z,
                        -vox_z,
                        0,
                        vox_z,
                        -vox_z,
                        0,
                        vox_z,
                        -vox_z,
                        0,
                        vox_z,
                        -vox_z,
                        0,
                        vox_z,
                        -vox_z,
                        0,
                        vox_z,
                        -vox_z,
                        0,
                        vox_z,
                        -vox_z,
                        0,
                        vox_z,
                    ],
                ],
                device=x_hi.device,
            )
            x_hi = x_hi + coor_offset

        x_hi = torch.transpose(x_hi, -2, -1)
        x_hi = x_hi.reshape(-1, 3)

        if self.B is not None:
            x_hi_emb = input_mapping(x_hi, self.B.to(x_hi.device))
        else:
            x_hi_emb = positional_encoding(x_hi, self.Lpos, self.sigma)

        return self.mlp(x_hi_emb)


class MultiINR(nn.Module):
    def __init__(
        self,
        l_max=8,
        lpos=10,
        hidden_dim=256,
        n_layers=11,
        sigma=None,
        gaussian=True,
        sigma_scale=torch.tensor([1, 1, 1]),
        voxel_size=None,
        fit_b0=False,
    ) -> None:
        super().__init__()

        output_size = (l_max + 1) * (l_max + 2) // 2
        output_size = output_size+1 if fit_b0 else output_size

        input_size = lpos * 2 if gaussian else lpos * 6 + 3
        self.mlp = nn.Sequential(
            *(
                [nn.Linear(input_size, hidden_dim), nn.ReLU()]
                + [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()] * (n_layers - 1)
            )
        )
        self.output_layer = nn.Linear(hidden_dim, output_size, bias=False)
        self.Lpos = lpos
        self.sigma = sigma
        self.B = (
            nn.Parameter(
                torch.randn([lpos, 3]) * sigma * sigma_scale, requires_grad=False
            )
            if gaussian
            else None
        )

    def forward(self, x_hi, inference=False, base=False) -> torch.Tensor:
        if self.B is not None:
            x_hi_emb = input_mapping(x_hi, self.B.to(x_hi.device))
        else:
            x_hi_emb = positional_encoding(x_hi, self.Lpos, self.sigma)
            
        if base:
            return self.mlp(x_hi_emb)
        return self.output_layer(self.mlp(x_hi_emb))


class Downsample3D(nn.Module):
    def __init__(
        self,
        channels,
        kernel_size,
    ):
        super().__init__()
        self.conv_block = nn.Sequential(
            *(
                nn.Conv3d(channels, channels * 2, kernel_size, padding="same"),
                nn.ReLU(),
                nn.Conv3d(channels * 2, channels * 2, kernel_size, padding="same"),
                nn.ReLU(),
            )
        )
        self.max_pool = nn.MaxPool3d(2, 2)

    def forward(self, x):
        res = self.conv_block(x)
        return self.max_pool(res), res


class Upsample3D(nn.Module):
    def __init__(
        self,
        channels,
        kernel_size,
    ):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="trilinear")
        self.conv_block = nn.Sequential(
            *(
                nn.Conv3d(channels, channels // 2, kernel_size, padding="same"),
                nn.ReLU(),
                nn.Conv3d(channels // 2, channels // 2, kernel_size, padding="same"),
                nn.ReLU(),
            )
        )

    def forward(self, x, res) -> torch.Tensor:
        x = self.upsample(x)
        x = x + res
        return self.conv_block(x)


class Up3D(nn.Module):
    def __init__(
        self,
        hidden_dim=64,
        kernel_size=3,
        n_layers=2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        self.input_layer = nn.Conv3d(1, hidden_dim, kernel_size, padding="same")

        self.down_layers = nn.ModuleList(
            [Downsample3D(hidden_dim * 2**i, kernel_size) for i in range(n_layers)]
        )
        self.latent_conv = nn.Sequential(
            *(
                nn.Conv3d(
                    hidden_dim * 2**n_layers,
                    hidden_dim * 2**n_layers,
                    kernel_size,
                    padding="same",
                ),
                nn.ReLU(),
                nn.Conv3d(
                    hidden_dim * 2**n_layers,
                    hidden_dim * 2**n_layers,
                    kernel_size,
                    padding="same",
                ),
                nn.ReLU(),
            )
        )
        self.up_layers = nn.ModuleList(
            [
                Upsample3D(hidden_dim * 2 ** (n_layers - i), kernel_size)
                for i in range(n_layers)
            ]
        )
        self.output_layer = nn.Sequential(
            *[
                nn.Conv3d(hidden_dim, 1, kernel_size=kernel_size, padding="same"),
                nn.ReLU(),
            ]
        )
        self.n_layers = n_layers

    def forward(self, x) -> torch.Tensor:
        pad_x, pad_y, pad_z = calculate_pad(x, self.n_layers)
        x = nn.functional.pad(x, (0, pad_z, 0, pad_y, 0, pad_x))
        x = self.input_layer(x)
        residuals = []
        for down_layer in self.down_layers:
            x, res = down_layer(x)
            residuals.append(res)
        x = self.latent_conv(x)
        residuals.reverse()
        for i, up_layer in enumerate(self.up_layers):
            x = up_layer(x, residuals[i])
        x = x[:, :, :-pad_x, :-pad_y, :-pad_z]
        return self.output_layer(x)


class Up3D2(nn.Module):
    def __init__(
            self,
            hidden_dim=64,
            kernel_size=3,
            n_layers=2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        self.input_layer = nn.Conv3d(1, hidden_dim, kernel_size, padding="same")

        self.down_layers = nn.ModuleList(
            [Downsample3D(hidden_dim * 2 ** i, kernel_size) for i in range(n_layers)]
        )
        self.latent_conv = nn.Sequential(
            *(
                nn.Conv3d(
                    hidden_dim * 2 ** n_layers,
                    hidden_dim * 2 ** n_layers,
                    kernel_size,
                    padding="same",
                ),
                nn.ReLU(),
                nn.Conv3d(
                    hidden_dim * 2 ** n_layers,
                    hidden_dim * 2 ** n_layers,
                    kernel_size,
                    padding="same",
                ),
                nn.ReLU(),
            )
        )
        self.up_layers = nn.ModuleList(
            [
                Upsample3D(hidden_dim * 2 ** (n_layers - i), kernel_size)
                for i in range(n_layers)
            ]
        )
        self.output_layer = nn.Sequential(
            *[
                nn.Conv3d(hidden_dim, 1, kernel_size=kernel_size, padding="same"),
                #nn.ReLU(),
            ]
        )
        self.n_layers = n_layers

    def forward(self, x, out_size, z_corr = 0) -> torch.Tensor:
        out_x, out_y, out_z = out_size
        out_z -= z_corr
        x = nn.functional.interpolate(x, size=(out_x, out_y, out_z),
                                      mode="trilinear", align_corners=False)
        x = nn.functional.pad(x, (0, z_corr, 0, 0, 0, 0))

        pad_x, pad_y, pad_z = calculate_pad(x, self.n_layers)
        x = nn.functional.pad(x, (0, pad_z, 0, pad_y, 0, pad_x))
        x = self.input_layer(x)
        residuals = []
        for down_layer in self.down_layers:
            x, res = down_layer(x)
            residuals.append(res)
        x = self.latent_conv(x)
        residuals.reverse()
        for i, up_layer in enumerate(self.up_layers):
            x = up_layer(x, residuals[i])
        x = self.output_layer(x)
        model_out = x[:, :, :-pad_x, :-pad_y, :-pad_z]

        return model_out


def create_std_model(cfg: dict, model: nn.Module) -> nn.Module:
    train_cfg = cfg["train_cfg"]
    sigma = train_cfg["sigma"]
    lpos = train_cfg["lpos"]
    hidden_dim = train_cfg["hidden_dim"]
    n_layers = train_cfg["n_layers"]
    l_max = train_cfg["lmax"]
    sigma_scale = train_cfg["sigma_scale"]
    return model(
        l_max=l_max,
        lpos=lpos,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        sigma=sigma,
        gaussian=cfg["gaussian_encoding"],
        sigma_scale=torch.tensor(sigma_scale),
        voxel_size=cfg.get("voxel_size", None),
        fit_b0=cfg.get("fit_b0", False),
    )


def create_up_model3d(cfg: dict):
    return Up3D(
        hidden_dim=cfg["train_cfg"]["hidden_dim"],
        kernel_size=cfg["train_cfg"]["kernel_size"],
        n_layers=cfg["train_cfg"]["n_layers"],
    )


def create_up_model3d2(cfg: dict):
    return Up3D2(
        hidden_dim=cfg["train_cfg"]["hidden_dim"],
        kernel_size=cfg["train_cfg"]["kernel_size"],
        n_layers=cfg["train_cfg"]["n_layers"],
    )

MODELS = {
    "up3d": create_up_model3d,
    "up3d2": create_up_model3d2,
    "grad": partial(create_std_model, model=GradINR),
    "multi": partial(create_std_model, model=MultiINR)
}


def get_model(cfg: dict) -> nn.Module:
    constructor = MODELS.get(cfg["model_name"], None)
    if constructor is None:
        raise Exception("Model name not recognized")
    return constructor(cfg)
