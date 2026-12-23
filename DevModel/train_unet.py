"""
Script for U-Net model training, with wandb logging.
"""

import argparse
from functools import partial
from pathlib import Path
import logging
from typing import Any, NamedTuple, Optional
import json

import torch
import torch.optim as opt
from torch.utils.data import DataLoader
from torch.types import Tensor
import wandb

import spark as pk

from pkdev.camera import CodedMaskCamera, codedmask
from pkdev.dataset import get_dataset, get_dataloaders
from pkdev.model import exists, Unet, JointDiffusionLoss
from pkdev.sampling import DPMSolverPP2MSampler
from pkdev.training import (
    TrainParams,
    TrainResults,
    ModelCompiler,
    CheckPointManager,
    config_training,
    train_model,
)

# helpers
def parse_args() -> argparse.Namespace:
    descr = """

    U-Net trainer for LEM-X sources joint-diffusion, with WnB logging.

    Required Args:
        * runID (str): WnB run ID.
        * epochs (int): Number of training epochs.
    
    """
    parser = argparse.ArgumentParser(
        description=descr,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # ------------------------------------------------------------------------------------------------------------------------------ #
    train_grp = parser.add_argument_group("Training Hyperparameters")        #%%%%%%%%%%%%%%%%%%%%%%%%%#
    train_grp.add_argument("--epochs", type=int, required=True, help="Number of training epochs.")
    train_grp.add_argument("--lr", type=float, default=5e-3, help="Initial learning rate (default: %(default)s).")
    train_grp.add_argument("--lr_patience", type=int, default=10, help="Epochs to wait before reducing learning rate (default: %(default)s).")
    train_grp.add_argument("--lr_factor", type=float, default=0.5, help="Learning rate reducing factor at plateau (default: %(default)s).")
    train_grp.add_argument(
        "--include_pinn_term", action="store_true", help="Flag for including PINN term in training loss computation (default: %(default)s)."
    )

    data_grp = parser.add_argument_group("Dataset Configuration")            #%%%%%%%%%%%%%%%%%%%%%%%%%#
    data_grp.add_argument("--batch_size", type=int, default=32, help="Batch size for training and validation (default: %(default)s).")
    data_grp.add_argument("--valid_size", type=float, default=0.2, help="Fraction of data to use for validation (default: %(default)s).")
    data_grp.add_argument("--datasetID", type=str, default='srcIROS_jointdiffusion.pt', help="Dataset ID (default: %(default)s).")
    # data_grp.add_argument(
    #     "--reshape_sgs_to", type=int, nargs=2, default=None, help="Shadowgrams reshaping dims (`[H, W]`) (default: %(default)s)."
    # )
    # data_grp.add_argument("--reshape_mode", type=str, default='nearest', help="Shadowgrams interpolation mode (default: %(default)s).")

    diff_grp = parser.add_argument_group("Diffusion Noise Scheduler")        #%%%%%%%%%%%%%%%%%%%%%%%%%#
    diff_grp.add_argument("--beta_start", type=float, default=1e-4, help="Noise schedule start value (default: %(default)s).")
    diff_grp.add_argument("--beta_end", type=float, default=0.02, help="Noise schedule end value (default: %(default)s).")
    diff_grp.add_argument("--timesteps", type=int, default=1000, help="Number of diffusion timesteps (default: %(default)s).")

    mask_grp = parser.add_argument_group("Coded-Mask Camera Configuration")  #%%%%%%%%%%%%%%%%%%%%%%%%%#
    mask_grp.add_argument(
        "--mask_pattern",
        type=str,
        default='mask_NTHT_20260129_CORRECTED.fits',
        help="Coded-mask file with camera specifics (default: %(default)s)."
    )
    mask_grp.add_argument(
        "--wfm_upfine", type=int, default=2,
        help="Upsampling factor for digital binning structure along the camera FINE axis (default: %(default)s).",
    )
    mask_grp.add_argument(
        "--wfm_upcoarse", type=int, default=1,
        help="Upsampling factor for digital binning structure along the camera COARSE axis (default: %(default)s).",
    )
    mask_grp.add_argument(
        "--wfm_hide_bulk_els_fine", type=float, default=0.0,
        help="Detector binning elements to hide along the camera FINE axis, in [mm] (default: %(default)s).",
    )
    mask_grp.add_argument(
        "--wfm_hide_bulk_els_coarse", type=float, default=0.0,
        help="Detector binning elements to hide along the camera COARSE axis, in [mm] (default: %(default)s).",
    )
    mask_grp.add_argument(
        "--wfm_crop_bulk_els_fine", type=float, default=0.0,
        help="Detector binning elements to crop along the camera FINE axis, in [mm] (default: %(default)s).",
    )
    mask_grp.add_argument(
        "--wfm_crop_bulk_els_coarse", type=float, default=0.0,
        help="Detector binning elements to crop along the camera COARSE axis, in [mm] (default: %(default)s).",
    )    

    wnb_grp = parser.add_argument_group("WnB Logging")                       #%%%%%%%%%%%%%%%%%%%%%%%%%#
    wnb_grp.add_argument("--project", type=str, default='Src-Joint-Diffusion', help="WnB project name (default: %(default)s).")
    wnb_grp.add_argument("--runID", type=str, required=True, help="WnB run ID.")
    wnb_grp.add_argument("--wnbkeypath", type=str, default=None, help="Path to JSON file containing WnB API key (default: %(default)s).")

    ckpt_grp = parser.add_argument_group("Checkpoint and Early Stopping")    #%%%%%%%%%%%%%%%%%%%%%%%%%#
    ckpt_grp.add_argument(
        "--log_ckpnt_every", type=int, default=None, help="Epoch interval to save model checkpoint (if None defaults to `epochs // 10`).",
    )
    ckpt_grp.add_argument(
        "--log_bestmodel_every", type=int, default=None, help="Epoch interval to check and save best model (default: %(default)s).",
    )
    ckpt_grp.add_argument(
        "--patience_bestmodel",
        type=int,
        default=None,
        help=(
            "Window size for evaluating best model improvements (if None AND best "
            "model check enabled, defaults to `log_bestmodel_every // 2`)."
        ),
    )
    ckpt_grp.add_argument(
        "--check_training_every",
        type=int,
        default=None,
        help="Epoch interval to check for early stopping conditions (default: %(default)s).",
    )
    ckpt_grp.add_argument(
        "--patience_train",
        type=int,
        default=None,
        help="Patience for overall early stopping (if None AND model train check, defaults to `check_training_every // 2`).",
    )

    model_grp = parser.add_argument_group("Model Architecture Parameters")   #%%%%%%%%%%%%%%%%%%%%%%%%%#
    model_grp.add_argument("--dim", type=int, default=8, help="Base dimension (default: %(default)s).")
    model_grp.add_argument(
        "--dim_mults",
        type=int,
        nargs='+',
        default=[1, 2, 4, 8],
        help=(
            "Dimension multipliers, also config arch depth as `len(dim_mults) - 1`. "
            "Pass values separated by spaces, default: %(default)s."
        ),
    )
    model_grp.add_argument("--bottleneck_blocks", type=int, default=1, help="Number of bottleneck blocks (default: %(default)s).")
    model_grp.add_argument("--drop_cond_prob", type=float, default=0.5, help="Condition dropout probability (default: %(default)s).")
    model_grp.add_argument("--cond_dim", type=int, default=32, help="Conditioning dimension (default: %(default)s).")
    model_grp.add_argument("--attn_dim_head", type=int, default=16, help="Attention head dimension (default: %(default)s).")
    model_grp.add_argument("--attn_heads", type=int, default=4, help="Number of attention heads (default: %(default)s).")
    model_grp.add_argument("--convnext_mult", type=int, default=2, help="ConvNeXt dimension multiplier (default: %(default)s).")

    model_compiler_grp = parser.add_argument_group("Model GPU Compilation")  #%%%%%%%%%%%%%%%%%%%%%%%%%#
    model_compiler_grp.add_argument(
        "--compile_model", action="store_true", help="Flag for model compilation through `torch.compile` (default: %(default)s)."
    )

    grad_accum_grp = parser.add_argument_group("Batch Gradient Accumulation")  #%%%%%%%%%%%%%%%%%%%%%%%%%#
    grad_accum_grp.add_argument(
        "--accumulate_grad_every",
        type=int,
        default=1,
        help="Batches stepsize for loss grad accumulation, so that `eff_batch = batch x acc_grad_every` (default: %(default)s)."
    )
    # ------------------------------------------------------------------------------------------------------------------------------ #

    args = parser.parse_args()

    args.dim_mults = tuple(args.dim_mults)
    if len(args.dim_mults) == 0:
        args.dim_mults = (1,)

    if args.log_ckpnt_every is None:
        args.log_ckpnt_every = max(1, args.epochs // 10)

    if args.patience_bestmodel is None and exists(args.log_bestmodel_every):
        args.patience_bestmodel = max(1, args.log_bestmodel_every // 2)

    if args.patience_train is None and exists(args.check_training_every):
        args.patience_train = max(1, args.check_training_every // 2)
    
    return args

class DirPaths(NamedTuple):
    """
    Parent paths to coded-mask camera file and joint-diffusion
    parent directory with dataset and checkpoints sub-directories.
    """
    camera_path: Path
    dataset_path: Path
    chkpnt_path: Path
    
def select_dirpaths(json_file: Optional[str] = None) -> DirPaths:
    """
    Returns container with:
        * dirpath to coded-mask camera file with specifics and patterns
        * dirpaths to dataset(s) and model checkpoints
    based on the OS on which the training is being performed.

    If no input `.json` filepath is specified, this func assumes that the
    target `.json` is contained in the project directory.
    """
    def get_path(os_paths: dict[str, str]) -> Path: 
        dirpath = next((p for p in os_paths.values() if Path(p).is_dir()), None)
        if dirpath is None:
            raise ValueError('A0, ma ndo sei finit* (which OS are you using)?')
        return Path(dirpath)
    
    json_file: Path = Path(json_file) if exists(json_file) else Path(__file__).parent / 'dirpaths.json'
    if not json_file.is_file():
        raise ValueError(f'Invalid .json filepath {json_file}.')
    
    with open(json_file, mode='r') as f:
        data = json.load(f)

    camera_path = get_path(data['codedmaskcamera_dirpath'])
    dataset_path = get_path(data['dataset_dirpath'])
    chkpnt_path = get_path(data['checkpoint_dirpath'])
    
    return DirPaths(camera_path, dataset_path, chkpnt_path)


# `wandb` wrappers
def wnb_login(filepath: Optional[str | Path] = None, **kwargs) -> None:
    """Execute `wandb` login, optionally extracting API key from `.json` file."""
    key: Optional[str] = None

    if filepath is not None:
        with open(filepath, mode='r') as f:
            data = json.load(f)
        key = data.get('wnd_key')

    wandb.login(key=key, **kwargs)
    return

def run_w_wnb(
    project: str,
    runID: str,
    camera: CodedMaskCamera,
    params: TrainParams,
    epochs: int,
    learning_rate: float,
    dataloaders: tuple[DataLoader, Optional[DataLoader]],
    accumulate_grad_every: Optional[int] = None,
    ckpnt_manager: Optional[CheckPointManager] = None,
    model_compiler: Optional[ModelCompiler] = None,
    entity: Optional[str] = None,
    **model_kws: Any,
) -> TrainResults:
    """
    Performs model training with `wandb` logging.
    """
    train_dl, valid_dl = dataloaders
    wnb_factory = dict(
        entity=entity,
        project=project,
        name=runID,
        config={
            'device': params.device,
            'epochs': epochs,
            'dataset': 'JointDiffusionDataset',
            'batch_size': train_dl.batch_size,
            'lr': learning_rate,
            'architecture': 'U-Net',
        },
        save_code=False,
    )
    with wandb.init(**wnb_factory) as logger:
        try:
            results: TrainResults = train_model(
                camera=camera,
                params=params,
                epochs=epochs,
                learning_rate=learning_rate,
                train_dl=train_dl,
                valid_dl=valid_dl,
                accumulate_grad_every=accumulate_grad_every,
                wandb_logger=logger,
                ckpnt_manager=ckpnt_manager,
                model_compiler=model_compiler,
                **model_kws,
            )
        except Exception as e:
            print(f'\n\n[Train Failure] {e.__class__.__name__} hit during training :c\n\n')
            if ckpnt_manager is not None:
                ckpnt_manager.save_checkpoint(
                    state_dict=params.model.state_dict(),
                    name=f'run-{runID}_model_checkpnt-last_updated.pt',
                    info={'runID': runID},
                )
            raise

    return results





def train():
    args = parse_args()
    dirpaths = select_dirpaths()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # define coded-mask camera obj
    cmc_factory = dict(
        hide_bulk_els_x=args.wfm_hide_bulk_els_fine,
        hide_bulk_els_y=args.wfm_hide_bulk_els_coarse,
        crop_bulk_els_x=args.wfm_crop_bulk_els_fine,
        crop_bulk_els_y=args.wfm_crop_bulk_els_coarse,
        device=device,
    )
    wfm = codedmask(
        mask_filepath=dirpaths.camera_path / args.mask_pattern,
        upscale_x=args.wfm_upfine,
        upscale_y=args.wfm_upcoarse,
        **cmc_factory,
    )

    # config dataset + dataloaders
    def adapt_sgshape_to_crp(sg: Tensor) -> Tensor:
        """Reshapes sgs in dataset to accomodate cropped els from camera bulk."""
        if any((wfm.crop_bulk_els_x, wfm.crop_bulk_els_y)):
            b, c, *_ = sg.shape
            wfm_base = codedmask(
                mask_filepath=dirpaths.camera_path / args.mask_pattern,
                upscale_x=wfm.upscale_f.x,
                upscale_y=wfm.upscale_f.y,
            )
            
            b_idxs = torch.arange(b, device=sg.device).view(b, 1, 1, 1)
            c_idxs = torch.arange(c, device=sg.device).view(1, c, 1, 1)
            offs = (
                int(wfm.crop_bulk_els_y * wfm.upscale_f.y / wfm.specs.mask_deltay),
                int(wfm.crop_bulk_els_x * wfm.upscale_f.x / wfm.specs.mask_deltax),
            )
            rows, cols = map(
                lambda s, off: torch.arange(off, s - off, device=sg.device),
                wfm_base.shape_detector, offs,
            )
            rows, cols = torch.meshgrid(rows, cols, indexing='ij')
            
            sg = sg[b_idxs, c_idxs, rows, cols]
        return sg
    
    ds_processed = dirpaths.dataset_path / f'processed/{args.datasetID}'
    if Path(ds_processed).is_file():
        dataset = pk.load_dataset(ds_processed)
    else:
        dataset = get_dataset(
            dirpath=dirpaths.dataset_path / 'raw',
            reshape_sgs_to=adapt_sgshape_to_crp,
        )
        pk.save_dataset(dataset, ds_processed)

    train_dl, valid_dl = get_dataloaders(dataset, args.batch_size, args.valid_size)

    # noise scheduler + define model & training params
    scheduler = pk.NoiseScheduler(args.timesteps)
    betas = scheduler.cosine()

    model: Unet = Unet(
        dim=args.dim,
        dim_mults=args.dim_mults,
        bottleneck_blocks=args.bottleneck_blocks,
        drop_cond_prob=args.drop_cond_prob,
        cond_dim=args.cond_dim,
        attn_dim_head=args.attn_dim_head,
        attn_heads=args.attn_heads,
        convnext_mult=args.convnext_mult,
    )
    tpars_factory = dict(
        model=model,
        sampler=DPMSolverPP2MSampler(betas, pred_type='v'),
        loss=JointDiffusionLoss(wfm, include_pinn_term=args.include_pinn_term),
        optimiser=opt.Adam,
        lr_scheduler=partial(
            opt.lr_scheduler.ReduceLROnPlateau, patience=args.lr_patience, factor=args.lr_factor,
        ),
        device=device,
        model_info={'project': args.project, 'runID': args.runID},
    )
    tpars = config_training(**tpars_factory)

    # init CheckPointManager + ModelCompiler
    chkpnt_path = dirpaths.chkpnt_path / args.project / args.runID
    chkpnt_path.mkdir(parents=True, exist_ok=True)
    mng_factory = dict(
        log_ckpnt_every=args.log_ckpnt_every,
        savepath=chkpnt_path,
        log_bestmodel_every=args.log_bestmodel_every,
        patience_bestmodel=args.patience_bestmodel,
        check_training_every=args.check_training_every,
        patience_train=args.patience_train,
    )
    chkpnt_mng = CheckPointManager(**mng_factory)

    if args.compile_model:
        compiler_factory = dict()
        model_compiler = ModelCompiler(compiler_factory)
    else:
        model_compiler = None

    # train model
    wnb_login(args.wnbkeypath)
    results: TrainResults = run_w_wnb(
        project=args.project,
        runID=args.runID,
        camera=wfm,
        params=tpars,
        epochs=args.epochs,
        learning_rate=args.lr,
        dataloaders=(train_dl, valid_dl),
        accumulate_grad_every=args.accumulate_grad_every,
        ckpnt_manager=chkpnt_mng,
        model_compiler=model_compiler,
    )

    # save trained model (accounting for model compiling) + results
    out_model = getattr(tpars.model, '_orig_mod', tpars.model)
    pk.save_model(
        state_dict=out_model.state_dict(),
        save_to=chkpnt_path / 'unet_jd-final.pt',
        info={
            'loss': {
                'train_loss': results.train_loss,
                'valid_loss': results.valid_loss,
            },
            'noise_schedule': {
                'stype': 'cosine',
                'beta_start': args.beta_start,
                'beta_end': args.beta_end,
                'timesteps': args.timesteps,
            },
            'setup': {
                'project': args.project,
                'runID': args.runID,

                'datasetID': args.datasetID,
                'batch_size': args.batch_size,
                'accumulate_grad_every': args.accumulate_grad_every,
                'valid_size': args.valid_size,
                'epochs': args.epochs,
                'learning_rate': args.lr,
                'lr_patience': args.lr_patience,
                'lr_factor': args.lr_factor,
                'pinn_term': args.include_pinn_term,
            
                'log_ckpnt_every': args.log_ckpnt_every,
                'log_bestmodel_every': args.log_bestmodel_every,
                'patience_bestmodel': args.patience_bestmodel,
                'check_training_every': args.check_training_every,
                'patience_train': args.patience_train,

                'camera_binning_upsampling_xy': (wfm.upscale_x, wfm.upscale_y),
                'camera_bulk_artefact_mask_xy': (wfm.hide_bulk_els_x, wfm.hide_bulk_els_y),

                'model_compilation': args.compile_model,
                'compiler_setup': 'default',
            },
        }
    )

    return




if __name__ == '__main__':
    train()


# end