import math
from pathlib import Path
from typing import Tuple, Any

import nibabel as nib
import numpy as np
import torch
from nibabel.volumeutils import shape_zoom_affine
from torch.utils.data import Dataset

from utils import (
    parse_bvecs,
    parse_bvecs_col,
    parse_bvals,
    parse_bvals_col,
    parse_response,
    parse_mrtrix,
)


def create_input_space(width: int, height: int, depth: int) -> torch.Tensor:
    p_width = 2 / width
    p_height = 2 / height
    p_depth = 2 / depth

    x = torch.linspace(-1 + p_width / 2, (1 - p_width / 2), width)
    y = torch.linspace(-1 + p_height / 2, (1 - p_height / 2), height)
    z = torch.linspace(-1 + p_depth / 2, (1 - p_depth / 2), depth)

    input_tensor = torch.cartesian_prod(x, y, z)

    return input_tensor.reshape(width, height, depth, 3)


def create_input_space_prop(width: int, height: int, depth: int) -> torch.Tensor:
    dims = np.array([width, height, depth])
    max_dim = np.max(dims)
    p_size = 2 / max_dim

    sizes = p_size * (dims - 1)

    x = torch.linspace(-sizes[0] / 2, sizes[0] / 2, width)
    y = torch.linspace(-sizes[1] / 2, sizes[1] / 2, height)
    z = torch.linspace(-sizes[2] / 2, sizes[2] / 2, depth)

    input_tensor = torch.cartesian_prod(x, y, z)

    return input_tensor.reshape(width, height, depth, 3)


def create_input_space_prop_upsampled(
    train_width: int,
    train_height: int,
    train_depth: int,
    pred_width: int,
    pred_height: int,
    pred_depth: int,
) -> torch.Tensor:
    train_dims = np.array([train_width, train_height, train_depth])
    max_dim = np.max(train_dims)
    p_size = 2 / max_dim
    sizes = p_size * (train_dims - 1)

    x = torch.linspace(-sizes[0] / 2, sizes[0] / 2, pred_width)
    y = torch.linspace(-sizes[1] / 2, sizes[1] / 2, pred_height)
    z = torch.linspace(-sizes[2] / 2, sizes[2] / 2, pred_depth)

    input_tensor = torch.cartesian_prod(x, y, z)
    return input_tensor.reshape(pred_width, pred_height, pred_depth, 3)


def create_input_space_scaled(
    size: tuple[int, int, int], voxel_size: tuple[float, float, float]
) -> torch.Tensor:
    real_size = np.array(size) * np.array(voxel_size)
    max = np.max(real_size)
    rel_size = real_size / max

    latent_size = 2 * rel_size
    lat_vox = latent_size / np.array(size)

    x = torch.linspace(
        -latent_size[0] / 2 + lat_vox[0] / 2,
        latent_size[0] / 2 - lat_vox[0] / 2,
        size[0],
    )
    y = torch.linspace(
        -latent_size[1] / 2 + lat_vox[1] / 2,
        latent_size[1] / 2 - lat_vox[1] / 2,
        size[1],
    )
    z = torch.linspace(
        -latent_size[2] / 2 + lat_vox[2] / 2,
        latent_size[2] / 2 - lat_vox[2] / 2,
        size[2],
    )

    input_tensor = torch.cartesian_prod(x, y, z)
    return input_tensor.reshape(size[0], size[1], size[2], 3)


def get_matching_idx_weights(hires, lores, lores_size):
    i = 0
    r = 1
    weights = []
    coors = []
    idx = []
    while len(weights) < lores.shape[0]:
        factor = math.ceil(lores_size)
        first = r
        second, third = 1, 1
        fourth = lores_size - (2 + first)

        weights.append([first, second, third, fourth])
        coors.append([hires[i : (i + factor)]])
        idx.append(list(range(i, i + factor)))
        r = 1 - fourth
        i = i + factor - 1
        if r == 0:
            r = 1
            i += 1
    return idx, weights, coors


def get_idx_weight(z_lo, z_hi):
    lo_size = 1/z_lo
    hi_size = 1/z_hi

    idx = []
    weights = []
    j = 0
    for i in range(z_lo):
        voxel_start = i*lo_size
        voxel_end = i*lo_size + lo_size
        idx_in_vox = []
        weight_in_vox = []


        while j * hi_size < voxel_end:
            hi_start = j*hi_size
            hi_end = j*hi_size + hi_size
            weight = (min(voxel_end, hi_end) - max(voxel_start, hi_start))*z_hi
            weight_in_vox.append(weight)

            idx_in_vox.append(j)
            if (j*hi_size + hi_size) > voxel_end:
                break
            j += 1
        weights.append(torch.tensor(weight_in_vox))
        idx.append(torch.tensor(idx_in_vox))

    return torch.nn.utils.rnn.pad_sequence(idx).T, torch.nn.utils.rnn.pad_sequence(weights).T


def create_matching_coords_z(hires_shape, lores_shape, lores_size):
    """
    Not yet generalized, only for hires z voxel size = 1.
    """

    n_x, n_y = hires_shape[:2]
    lores_z = lores_shape[-1]

    x_coor = torch.linspace(0.5, n_x - 0.5, n_x)
    y_coor = torch.linspace(0.5, n_y - 0.5, n_y)

    vox_z = lores_size[-1]
    z_space = vox_z * lores_z
    hires_z_coor = torch.linspace(
        0.5, math.ceil(z_space) - 0.5, math.ceil(z_space)
    )  # Cover same space as lores
    lores_z_coor = torch.linspace(vox_z / 2, z_space - vox_z / 2, lores_z)

    idx, weights, _ = get_matching_idx_weights(hires_z_coor, lores_z_coor, vox_z)

    max_space = max(n_x, n_y, z_space)
    x_coor = x_coor / max_space * 2 - (n_x/max_space)
    y_coor = y_coor / max_space * 2 - (n_y/max_space)
    hires_z_coor = hires_z_coor / max_space * 2 - (z_space/max_space)
    lores_z_coor = lores_z_coor / max_space * 2 - (z_space/max_space)

    hires_coors = torch.cartesian_prod(x_coor, y_coor, hires_z_coor).reshape(
        x_coor.shape[0], y_coor.shape[0], hires_z_coor.shape[0], 3
    )
    lores_coors = torch.cartesian_prod(x_coor, y_coor, lores_z_coor).reshape(
        x_coor.shape[0], y_coor.shape[0], lores_z_coor.shape[0], 3
    )

    weights = torch.tensor(weights, dtype=torch.float)
    x_ones = torch.ones(n_x)
    y_ones = torch.ones(n_y)

    weights_3d = torch.einsum("a, b, cd -> abcd", x_ones, y_ones, weights)

    return hires_coors, lores_coors, weights_3d, idx


def get_dwi_indices(bvals: np.array, bval: float, delta: float):
    bval_low = bval - delta
    bval_high = bval + delta

    return np.nonzero((bval_low < bvals) & (bvals < bval_high))[0]


def get_mean_b0(img: np.array, b0_idx: np.array):
    if len(b0_idx) == 0:
        raise Exception("No b0 images found")
    b0_imgs = img[..., b0_idx]
    if b0_idx.sum() == 1:
        return b0_imgs
    return b0_imgs.mean(axis=-1, keepdims=True)


def gkern(l=5, sig=1.0):
    """\
    creates gaussian kernel with side length `l` and a sigma of `sig`
    """
    ax = np.linspace(-(l - 1) / 2.0, (l - 1) / 2.0, l)
    gauss = np.exp(-0.5 * np.square(ax) / np.square(sig))
    kernel = np.einsum("i, j, k -> ijk", gauss, gauss, gauss)
    return kernel / np.sum(kernel)


def grad_mag(outputs):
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

    x_out = (
        1
        / 32
        * torch.nn.functional.conv3d(
            outputs[None, None, ...], sobel_3d_x[None, None, ...], padding=1
        )
    )
    y_out = (
        1
        / 32
        * torch.nn.functional.conv3d(
            outputs[None, None, ...], sobel_3d_y[None, None, ...], padding=1
        )
    )
    z_out = (
        1
        / 32
        * torch.nn.functional.conv3d(
            outputs[None, None, ...], sobel_3d_z[None, None, ...], padding=1
        )
    )

    return torch.sqrt(x_out**2 + y_out**2 + z_out**2 + 1e-8).squeeze()

def grad_mag_batch(outputs):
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

    x_out = (
        1
        / 32
        * torch.nn.functional.conv3d(
            outputs, sobel_3d_x[None, None, ...], padding=1
        )
    )
    y_out = (
        1
        / 32
        * torch.nn.functional.conv3d(
            outputs, sobel_3d_y[None, None, ...], padding=1
        )
    )
    z_out = (
        1
        / 32
        * torch.nn.functional.conv3d(
            outputs, sobel_3d_z[None, None, ...], padding=1
        )
    )

    return torch.sqrt(x_out**2 + y_out**2 + z_out**2 + 1e-8)


class DiffusionDataset(Dataset):
    def get_dwi_idx(self) -> np.ndarray:
        pass

    def get_bvals(self) -> np.ndarray:
        pass

    def get_scale(self) -> float | np.ndarray:
        pass

    def get_directions(self) -> np.ndarray:
        pass


class GradINRDataset(DiffusionDataset):
    def __init__(
        self,
        bvec_path: Path,
        bval_path: Path,
        shell: int,
        bval_delta: int,
        grad_path: Path,
        lores_path: Path,
        lores_mask_path: Path = None,
        scale: bool = True,
    ) -> None:
        grad_nifti = nib.load(grad_path)  # assumed to be 1mm iso resolution
        lores_nifti = nib.load(lores_path)

        lx, ly, lz, _ = lores_nifti.header.get_zooms()

        self.bvals = parse_bvals(bval_path)
        self.bvecs = parse_bvecs(bvec_path)

        grad_img = grad_nifti.get_fdata()
        lores_img = lores_nifti.get_fdata()

        self.dwi_idx = (self.bvals > (shell - bval_delta)) & (
            self.bvals < (shell + bval_delta)
        )
        grad_dwi = torch.tensor(grad_img[..., self.dwi_idx], dtype=torch.float32)
        lores_dwi = torch.tensor(lores_img[..., self.dwi_idx], dtype=torch.float32)
        l_width, l_height, l_depth, _ = lores_dwi.shape

        lores_resampled = torch.nn.functional.interpolate(
            lores_dwi[None, ...].permute(4, 0, 1, 2, 3), scale_factor=(lx, ly, 1), mode="trilinear", align_corners=True,
        )
        lores_resampled = lores_resampled.permute(1, 2, 3, 4, 0).squeeze()

        self.cart_bvecs = self.bvecs[self.dwi_idx]

        hires_coors, lores_coors, weights_3d, idx = create_matching_coords_z(
            grad_dwi.shape[:-1], lores_dwi.shape[:-1], (1, 1, lz)
        )
        lo_to_hi = hires_coors[:, :, idx]
        grad_matched = grad_dwi[:, :, idx]

        self.scale_value = np.percentile(lores_resampled, 99) if scale else 1
        lores_dwi = lores_dwi / self.scale_value

        if lores_mask_path:
            mask_data = nib.load(lores_mask_path).get_fdata().astype(bool)

            # self.lores_coors = lores_coors[mask_data]
            self.lo_to_hi = lo_to_hi[mask_data]
            self.weights = weights_3d[mask_data]

            self.out_grad = grad_matched[mask_data]  # out_grad[mask_data]
            self.out_dwi = lores_dwi[mask_data]
        else:
            raise Exception("No mask")

    def __len__(self) -> int:
        return self.lo_to_hi.shape[0]

    def __getitem__(self, idx: int) -> tuple[Any, Any, Any, Any]:
        return self.lo_to_hi[idx], self.weights[idx], self.out_dwi[idx], self.out_grad[idx]

    def get_dwi_idx(self) -> np.ndarray:
        return self.dwi_idx.nonzero()[0]

    def get_scale(self) -> float | np.ndarray:
        return self.scale_value

    def get_directions(self) -> np.ndarray:
        return self.cart_bvecs

    def get_bvals(self) -> np.ndarray:
        return self.bvals


class MultiINRDataset(DiffusionDataset):
    def __init__(
        self,
        bvec_path: Path,
        bval_path: Path,
        shell: int,
        bval_delta: int,
        hires_path: Path,
        lores_path: Path,
        lores_mask_path: Path = None,
        scale: bool = True,
        fit_b0: bool = False,
    ) -> None:
        hires_nifti = nib.load(hires_path)
        lores_nifti = nib.load(lores_path)

        hx, hy, hz, _ = hires_nifti.header.get_zooms()

        self.bvals = parse_bvals(bval_path)
        self.bvecs = parse_bvecs(bvec_path)

        hires_img = hires_nifti.get_fdata()
        lores_img = lores_nifti.get_fdata() # TODO: think about what to use for low-res image (downsampling?)

        self.remainder = hires_nifti.shape[2] % 4

        self.dwi_idx = (self.bvals > (shell - bval_delta)) & (
            self.bvals < (shell + bval_delta)
        )

        hires_dwi = torch.tensor(hires_img[..., self.dwi_idx], dtype=torch.float32)
        lores_dwi = torch.tensor(lores_img[..., self.dwi_idx], dtype=torch.float32)

        if fit_b0:
            avg_b0_lr = torch.tensor(np.mean(lores_img[..., ~self.dwi_idx], axis=-1, keepdims=True), dtype=torch.float32)
            avg_b0_hr = torch.tensor(np.mean(hires_img[..., ~self.dwi_idx], axis=-1, keepdims=True), dtype=torch.float32)
            hires_dwi = torch.concat([avg_b0_hr, hires_dwi], dim=-1)
            lores_dwi = torch.concat([avg_b0_lr, lores_dwi], dim=-1)

        l_width, l_height, l_depth, _ = lores_dwi.shape

        # lores_resampled = torch.nn.functional.interpolate(
        #     lores_dwi[None, ...].permute(4, 0, 1, 2, 3), scale_factor=(lx, ly, 1), mode="trilinear", align_corners=True,
        # )
        # lores_resampled = lores_resampled.permute(1, 2, 3, 4, 0).squeeze()

        self.cart_bvecs = self.bvecs[self.dwi_idx]

        hires_coors = create_input_space_scaled(hires_img.shape[:3], (hx, hy, hz))
        idx, weights = get_idx_weight(lores_dwi.shape[2], hires_dwi.shape[2])
        x_ones = torch.ones(hires_dwi.shape[0])
        y_ones = torch.ones(hires_dwi.shape[1])

        weights_3d = torch.einsum("a, b, cd -> abcd", x_ones, y_ones, weights)

        self.scale_value = np.percentile(lores_dwi, 95) if scale else 1.0
        lores_dwi = lores_dwi / self.scale_value
        hires_dwi = hires_dwi/ self.scale_value

        lo_to_hi = hires_coors[:, :, idx]
        hires_matched = hires_dwi[:, :, idx]

        if lores_mask_path:
            mask_data = nib.load(lores_mask_path).get_fdata().astype(bool)
            if self.remainder > 0:
                mask_data = mask_data[:, :, :-1]
            # self.lores_coors = lores_coors[mask_data]
            self.lo_to_hi = lo_to_hi[mask_data]
            self.weights = weights_3d[mask_data]

            self.out_hires = hires_matched[mask_data]  # out_grad[mask_data]
            self.out_dwi = lores_dwi[mask_data]
        else:
            raise Exception("No mask")

    def __len__(self) -> int:
        return self.lo_to_hi.shape[0]

    def __getitem__(self, idx: int) -> tuple[Any, Any, Any, Any]:
        return self.lo_to_hi[idx], self.weights[idx], self.out_dwi[idx], self.out_hires[idx]

    def get_dwi_idx(self) -> np.ndarray:
        return self.dwi_idx

    def get_scale(self) -> float | np.ndarray:
        return self.scale_value

    def get_directions(self) -> np.ndarray:
        return self.cart_bvecs

    def get_bvals(self) -> np.ndarray:
        return self.bvals

    def get_remainder(self):
        return self.remainder


class Supervised3DDataset:
    def __init__(
        self,
        hires_paths: list,
        scale: bool = True,
        kernel_size: int = 3,
        kernel_scale: float = 0.25,
        val: bool = False,
        cache: bool = False,
    ):
        self.dirs = []
        self.nifti_list = []
        self.idx_list = []
        self.gauss_kern = gkern(kernel_size, kernel_scale)
        self.scale = scale
        self.val = val
        self.cache = cache
        for i in range(len(hires_paths)):
            hires_path = Path(hires_paths[i])

            if not hires_path.exists():
                print("One or more files missing for:")
                print(hires_path)
                continue

            hires_nifti = nib.load(hires_paths[i])
            self.nifti_list.append(hires_nifti)

            for j in range(hires_nifti.shape[-1]):
                self.idx_list.append((i, j))

    def __len__(self) -> int:
        return len(self.idx_list)

    def __getitem__(self, idx: int):
        nifti_idx, volume_idx = self.idx_list[idx]
        hires_nifti = self.nifti_list[nifti_idx]

        if self.cache:
            hires_volume = hires_nifti.slicer[..., volume_idx].get_fdata()
        else:
            hires_volume = hires_nifti.dataobj[..., volume_idx]

        hires_volume = torch.tensor(hires_volume, dtype=torch.float32)[None, None, ...]

        vx, vy, vz, _ = hires_nifti.header.get_zooms()
        if (vx, vy, vz) != (1, 1, 1):
            hires_volume = torch.nn.functional.interpolate(
                hires_volume, scale_factor=(vx, vy, vz), mode="trilinear", align_corners=True,
            )

        factor = 4 if self.val else np.random.choice(np.array([4, 5, 6]))
        lores_volume = torch.nn.functional.interpolate(
            hires_volume, scale_factor=(1, 1, 1 / factor), mode="trilinear", align_corners=True,
        )
        scale_value = np.percentile(lores_volume, 95) if self.scale else 1
        lores_volume /= scale_value
        lores_volume = torch.nn.functional.interpolate(
            lores_volume, size=hires_volume.shape[2:], mode="trilinear", align_corners=True,
        )

        hires_volume = hires_volume/scale_value

        smooth = torch.nn.functional.conv3d(
            hires_volume,
            torch.tensor(self.gauss_kern[None, None, ...], dtype=torch.float32),
            padding=1,
        )
        grad_volume = grad_mag(smooth.squeeze())

        return lores_volume.squeeze(), grad_volume


class Supervised3DDwiDataset:
    def __init__(
        self,
        hires_paths: list,
        scale: bool = True,
        kernel_size: int = 3,
        kernel_scale: float = 0.25,
        val: bool = False,
        cache: bool = False,
    ):
        self.dirs = []
        self.nifti_list = []
        self.idx_list = []
        self.gauss_kern = gkern(kernel_size, kernel_scale)
        self.scale = scale
        self.val = val
        self.cache = cache
        for i in range(len(hires_paths)):
            hires_path = Path(hires_paths[i])

            if not hires_path.exists():
                print("One or more files missing for:")
                print(hires_path)
                continue

            hires_nifti = nib.load(hires_paths[i])
            self.nifti_list.append(hires_nifti)

            for j in range(hires_nifti.shape[-1]):
                self.idx_list.append((i, j))

    def __len__(self) -> int:
        return len(self.idx_list)

    def __getitem__(self, idx: int):
        nifti_idx, volume_idx = self.idx_list[idx]
        hires_nifti = self.nifti_list[nifti_idx]

        if self.cache:
            hires_volume = hires_nifti.slicer[..., volume_idx].get_fdata()
        else:
            hires_volume = hires_nifti.dataobj[..., volume_idx]

        hires_volume = torch.tensor(hires_volume, dtype=torch.float32)[None, None, ...]

        vx, vy, vz, _ = hires_nifti.header.get_zooms()
        if (vx, vy, vz) != (1, 1, 1):
            hires_volume = torch.nn.functional.interpolate(
                hires_volume, scale_factor=(vx, vy, vz), mode="trilinear", align_corners=True,
            )

        out_plane = 4 if self.val else np.random.choice(np.array([3, 4, 5, 6]))
        in_plane = 1 if self.val else np.random.choice([1, 1.5, 2, 2.5])
        lores_volume = torch.nn.functional.interpolate(
            hires_volume, scale_factor=(1 / in_plane, 1 / in_plane, 1 / out_plane), mode="trilinear", align_corners=True,
        )
        scale_value = np.percentile(lores_volume, 95) if self.scale else 1
        lores_volume /= scale_value
        lores_volume = torch.nn.functional.interpolate(
            lores_volume, size=hires_volume.shape[2:], mode="trilinear", align_corners=True,
        )

        hires_volume = hires_volume/scale_value

        return lores_volume.squeeze(), hires_volume.squeeze()


class Supervised3DDwiDataset2:
    def __init__(
        self,
        hires_paths: list,
        scale: bool = True,
        kernel_size: int = 3,
        kernel_scale: float = 0.25,
        val: bool = False,
        cache: bool = False,
    ):
        self.dirs = []
        self.nifti_list = []
        self.idx_list = []
        self.gauss_kern = gkern(kernel_size, kernel_scale)
        self.scale = scale
        self.val = val
        self.cache = cache
        for i in range(len(hires_paths)):
            hires_path = Path(hires_paths[i])

            if not hires_path.exists():
                print("One or more files missing for:")
                print(hires_path)
                continue

            hires_nifti = nib.load(hires_paths[i])
            self.nifti_list.append(hires_nifti)

            for j in range(hires_nifti.shape[-1]):
                self.idx_list.append((i, j))

    def __len__(self) -> int:
        return len(self.idx_list)

    def __getitem__(self, idx: int):
        nifti_idx, volume_idx = self.idx_list[idx]
        hires_nifti = self.nifti_list[nifti_idx]

        if self.cache:
            hires_volume = hires_nifti.slicer[..., volume_idx].get_fdata()
        else:
            hires_volume = hires_nifti.dataobj[..., volume_idx]

        hires_volume = torch.tensor(hires_volume, dtype=torch.float32)#[None, None, ...]
        vx, vy, vz, _ = hires_nifti.header.get_zooms()

        # out_plane = 4 if self.val else np.random.choice(np.array([3, 4]))
        # in_plane = vx if self.val else np.random.choice([1.25, 1.5, 2, 2.5])
        # in_plane = np.maximum(in_plane, vx)
        scale_factor = 4 #if self.val else np.random.choice(np.array([3, 4]))
        remainder = hires_volume.shape[2]%scale_factor
        if remainder != 0:
            hires_volume = hires_volume[..., :-remainder]
        lores_volume = hires_volume.reshape(*hires_volume.shape[:2], hires_volume.shape[2]//scale_factor, scale_factor).mean(dim=-1)
        scale_value = np.percentile(lores_volume, 95) if self.scale else 1
        lores_volume /= scale_value
        hires_volume = hires_volume/scale_value

        return lores_volume.squeeze(), hires_volume.squeeze(), remainder


def create_supervised3ddwi(cfg: dict):
    with open(cfg["paths"]["path_file"], "r") as f:
        train_paths = f.read().splitlines()

    train_dataset = Supervised3DDwiDataset(
        hires_paths=train_paths,
        scale=cfg["scale_data"],
        kernel_size=cfg["train_cfg"]["smooth_size"],
        kernel_scale=cfg["train_cfg"]["smooth_scale"],
        cache=cfg["cache"],
    )

    if cfg["paths"].get("val_file", False):
        with open(cfg["paths"]["val_file"], "r") as f:
            val_paths = f.read().splitlines()

            val_dataset = Supervised3DDwiDataset(
                hires_paths=val_paths,
                scale=cfg["scale_data"],
                kernel_size=cfg["train_cfg"]["smooth_size"],
                kernel_scale=cfg["train_cfg"]["smooth_scale"],
                val=True,
                cache=cfg["cache"],
            )
    else:
        val_dataset = None

    if cfg["paths"].get("test_file", False):
        with open(cfg["paths"]["test_file"], "r") as f:
            test_paths = f.read().splitlines()

            test_dataset = Supervised3DDwiDataset(
                hires_paths=test_paths,
                scale=cfg["scale_data"],
                kernel_size=cfg["train_cfg"]["smooth_size"],
                kernel_scale=cfg["train_cfg"]["smooth_scale"],
                val=True,
                cache=False,
            )
    else:
        test_dataset = None

    return train_dataset, val_dataset, test_dataset


def create_supervised3ddwi2(cfg: dict):
    with open(cfg["paths"]["path_file"], "r") as f:
        train_paths = f.read().splitlines()

    train_dataset = Supervised3DDwiDataset2(
        hires_paths=train_paths,
        scale=cfg["scale_data"],
        kernel_size=cfg["train_cfg"]["smooth_size"],
        kernel_scale=cfg["train_cfg"]["smooth_scale"],
        cache=cfg["cache"],
    )

    if cfg["paths"].get("val_file", False):
        with open(cfg["paths"]["val_file"], "r") as f:
            val_paths = f.read().splitlines()

            val_dataset = Supervised3DDwiDataset2(
                hires_paths=val_paths,
                scale=cfg["scale_data"],
                kernel_size=cfg["train_cfg"]["smooth_size"],
                kernel_scale=cfg["train_cfg"]["smooth_scale"],
                val=True,
                cache=cfg["cache"],
            )
    else:
        val_dataset = None

    if cfg["paths"].get("test_file", False):
        with open(cfg["paths"]["test_file"], "r") as f:
            test_paths = f.read().splitlines()

            test_dataset = Supervised3DDwiDataset2(
                hires_paths=test_paths,
                scale=cfg["scale_data"],
                kernel_size=cfg["train_cfg"]["smooth_size"],
                kernel_scale=cfg["train_cfg"]["smooth_scale"],
                val=True,
                cache=False,
            )
    else:
        test_dataset = None

    return train_dataset, val_dataset, test_dataset


def create_supervised3d(cfg: dict):
    with open(cfg["paths"]["path_file"], "r") as f:
        train_paths = f.read().splitlines()

    train_dataset = Supervised3DDataset(
        hires_paths=train_paths,
        scale=cfg["scale_data"],
        kernel_size=cfg["train_cfg"]["smooth_size"],
        kernel_scale=cfg["train_cfg"]["smooth_scale"],
        cache=cfg["cache"],
    )

    if cfg["paths"].get("val_file", False):
        with open(cfg["paths"]["val_file"], "r") as f:
            val_paths = f.read().splitlines()

            val_dataset = Supervised3DDataset(
                hires_paths=val_paths,
                scale=cfg["scale_data"],
                kernel_size=cfg["train_cfg"]["smooth_size"],
                kernel_scale=cfg["train_cfg"]["smooth_scale"],
                val=True,
                cache=cfg["cache"],
            )
    else:
        val_dataset = None

    if cfg["paths"].get("test_file", False):
        with open(cfg["paths"]["test_file"], "r") as f:
            test_paths = f.read().splitlines()

            test_dataset = Supervised3DDataset(
                hires_paths=test_paths,
                scale=cfg["scale_data"],
                kernel_size=cfg["train_cfg"]["smooth_size"],
                kernel_scale=cfg["train_cfg"]["smooth_scale"],
                val=True,
                cache=False,
            )
    else:
        test_dataset = None

    return train_dataset, val_dataset, test_dataset


def create_gradinr(cfg: dict):
    dataset = GradINRDataset(
        bvec_path=cfg["paths"]["fsl_bvecs"],
        bval_path=cfg["paths"]["fsl_bvals"],
        shell=cfg["shells"][0],
        bval_delta=cfg["bval_delta"],
        grad_path=Path(cfg["paths"]["hires"]),
        lores_path=Path(cfg["paths"]["lores"]),
        lores_mask_path=Path(cfg["paths"]["lores_mask"]),
        scale=cfg["scale_data"],
    )

    return dataset, None, None


def create_multiinr(cfg: dict):
    dataset = MultiINRDataset(
        bvec_path=cfg["paths"]["fsl_bvecs"],
        bval_path=cfg["paths"]["fsl_bvals"],
        shell=cfg["shells"][0],
        bval_delta=cfg["bval_delta"],
        hires_path=Path(cfg["paths"]["hires"]),
        lores_path=Path(cfg["paths"]["lores"]),
        lores_mask_path=Path(cfg["paths"]["lores_mask"]),
        scale=cfg["scale_data"],
        fit_b0=cfg.get("fit_b0", False)
    )

    return dataset, None, None


DATASETS = {
    "supervised3d": create_supervised3d,
    "supervised3ddwi": create_supervised3ddwi,
    "supervised3ddwi2": create_supervised3ddwi2,
    "gradinr": create_gradinr,
    "multiinr": create_multiinr,
}


def get_dataset(cfg: dict) -> Dataset:
    constructor = DATASETS.get(cfg["dataset_name"], None)
    if constructor is None:
        raise Exception("Dataset name not recognized")
    return constructor(cfg)
