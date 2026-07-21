import wandb
import torch
import nibabel as nib

from utils import parse_cfg, parse_bvals

from output_calculators import get_output_calculator
from loss_functions import get_loss_function
from ml_utils import get_trainer
from models import get_model
from datasets import get_dataset
from pathlib import Path
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR


def initialize_run():
    base_cfg = parse_cfg(Path("configs/inr_multi_run.yaml"))

    paths_file = base_cfg["paths"]["gts"]
    with open(paths_file, "r") as f:
        paths = f.read().splitlines()

    for path in paths:
        base_path = Path(path).parent
        base_cfg["paths"]["lores_mask"] = base_path/'lr4_mask.nii.gz'
        base_cfg["paths"]["fsl_bvecs"] = list(base_path.glob('*bvec*'))[0]
        base_cfg["paths"]["fsl_bvals"] = list(base_path.glob('*bval*'))[0]
        base_cfg["paths"]["hires"] = base_path/'comparisons/down4up_unet.nii.gz'
        base_cfg["paths"]["lores"] = base_path/'native_res.nii.gz'
        mask_paths = list(base_path.glob('*mask*'))
        mask_paths = [path for path in mask_paths if 'lr' not in str(path)]
        print(mask_paths[0])
        base_cfg["paths"]["recon_mask"] = mask_paths[0]
        base_cfg["paths"]["recon_nifti"] = base_cfg["paths"]["hires"]
        base_cfg["paths"]["output"] = base_path/'inr_outputs'

        bvals = parse_bvals(base_cfg["paths"]["fsl_bvals"])
        base_cfg["shells"] = [bvals.max()]

        wandb.init(project=base_cfg["project_name"], job_type="testing", config=base_cfg, reinit='finish_previous')
        cfg = wandb.config
        train_cfg = cfg["train_cfg"]
        lr = train_cfg["lr"]

        model = get_model(cfg)
        print(model)

        if cfg["paths"].get("pretrained", None) is not None:
            model.load_state_dict(torch.load(cfg["paths"]["pretrained"]))
            print("loaded")

        train_dataset, val_dataset, _ = get_dataset(cfg)
        print(f"{len(train_dataset)} volumes")
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=train_cfg["batch_size"],
            shuffle=True,
            num_workers=4,
            prefetch_factor=10,
        )
        if val_dataset is not None:
            val_dataloader = DataLoader(
                val_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=4,
                prefetch_factor=10,
            )
        else:
            val_dataloader = None

        loss_fn = get_loss_function(cfg)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = (
            StepLR(optimizer, step_size=1, gamma=cfg["train_cfg"]["gamma"])
            if cfg["train_cfg"].get("scheduler", False)
            else None
        )

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(device)

        output_folder = Path(cfg["paths"]["output"]) / cfg["experiment_name"]
        if not output_folder.exists():
            output_folder.mkdir(parents=True)

        train_args = {
            "model": model,
            "dataloader": train_dataloader,
            "val_dataloader" : val_dataloader,
            "loss_fn" : loss_fn,
            "optimizer" : optimizer,
            "device": device,
            "scheduler" : scheduler,
            "cfg" : cfg,
        }

        if cfg.get('output_calculator', None) is not None:
            train_args['output_calculator'] = get_output_calculator(cfg, dataset = train_dataset, device=device)

        trainer = get_trainer(
            **train_args
        )

        trainer.train()

        file_inf = cfg.get("experiment_name", "test")
        torch.save(trainer.model.state_dict(), output_folder / f"model_{file_inf}.pt")

        ref_nifti = nib.load(base_cfg["paths"]["recon_nifti"])
        mask_data = nib.load(base_cfg["paths"]["recon_mask"]).get_fdata().astype(bool)
        out_volume = trainer.create_full_output_image(ref_nifti, mask_data)

        out_img = nib.Nifti1Image(out_volume, ref_nifti.affine, ref_nifti.header)
        nib.save(out_img, base_path/'comparisons/down4up_inr.nii.gz')


if __name__ == "__main__":
    initialize_run()
