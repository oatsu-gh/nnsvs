import contextlib
import logging
import shutil
from collections.abc import Iterable
from functools import partial
from pathlib import Path

import hydra
import mlflow
import numpy as np
import torch
import torch.distributed as dist
from hydra.utils import to_absolute_path
from nnmnkwii import metrics
from omegaconf import DictConfig
from torch import nn
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm.contrib.logging import logging_redirect_tqdm

from nnsvs.base import PredictionType
from nnsvs.mdn import mdn_get_most_probable_sigma_and_mu, mdn_loss
from nnsvs.multistream import split_streams
from nnsvs.train_util import (
    EarlyStopping,
    Model,
    collate_fn_default,
    collate_fn_random_segments,
    get_stream_weight,
    log_params_from_omegaconf_dict,
    optimizer_step,
    save_checkpoint,
    save_configs,
    setup,
)
from nnsvs.util import PyTorchStandardScaler, make_non_pad_mask


@torch.no_grad()
def compute_distortions(
    pred_out_feats: torch.Tensor,
    out_feats: torch.Tensor,
    lengths: torch.Tensor,
    out_scaler: PyTorchStandardScaler,
) -> dict[str, float]:
    assert pred_out_feats.shape == out_feats.shape
    out_feats = out_scaler.inverse_transform(out_feats)
    pred_out_feats = out_scaler.inverse_transform(pred_out_feats)

    dist = {}
    with contextlib.suppress(ZeroDivisionError):
        dist["ObjEval_RMSE"] = np.sqrt(
            metrics.mean_squared_error(out_feats, pred_out_feats, lengths=lengths)
        )

    return dist


def train_step(
    model: Model,
    optimizer: Optimizer,
    grad_scaler: GradScaler | None,
    train: bool,
    in_feats: torch.Tensor,
    out_feats: torch.Tensor,
    lengths: torch.Tensor,
    out_scaler: PyTorchStandardScaler,
    feats_criterion: str = "mse",
    stream_wise_loss: bool = False,
    stream_weights: list[float] | None = None,
    stream_sizes: list[int] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    model.train() if train else model.eval()
    optimizer.zero_grad()

    if feats_criterion in ["l2", "mse"]:
        criterion = nn.MSELoss(reduction="none")
    elif feats_criterion in ["l1", "mae"]:
        criterion = nn.L1Loss(reduction="none")
    elif feats_criterion == "laplace":
        # Laplace NLL; the model outputs [mu, log b] (2 * out_dim)
        def criterion(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            mu, log_b = pred.chunk(2, dim=-1)
            return (target - mu).abs() * torch.exp(-log_b) + log_b

    else:
        raise RuntimeError("not supported criterion")

    prediction_type = (
        model.module.prediction_type()
        if isinstance(model, (nn.DataParallel, DDP))
        else model.prediction_type()
    )

    # Apply preprocess if required (e.g., FIR filter for shallow AR)
    # defaults to no-op
    if isinstance(model, (nn.DataParallel, DDP)):
        out_feats = model.module.preprocess_target(out_feats)
    else:
        out_feats = model.preprocess_target(out_feats)

    # Run forward
    with autocast("cuda", enabled=grad_scaler is not None):
        pred_out_feats = model(in_feats, lengths)

    # Mask (B, T, 1)
    mask = make_non_pad_mask(lengths).unsqueeze(-1).to(in_feats.device)

    # Compute loss
    if prediction_type == PredictionType.PROBABILISTIC:
        pi, sigma, mu = pred_out_feats
        # (B, max(T)) or (B, max(T), D_out)
        mask_ = mask if len(pi.shape) == 4 else mask.squeeze(-1)
        # Compute loss and apply mask
        with autocast("cuda", enabled=grad_scaler is not None):
            loss = mdn_loss(pi, sigma, mu, out_feats, reduce=False)
        loss = loss.masked_select(mask_).mean()
    else:
        if stream_wise_loss:
            assert stream_sizes is not None
            w = get_stream_weight(stream_weights, stream_sizes).to(in_feats.device)
            streams = split_streams(out_feats, stream_sizes)
            pred_streams = split_streams(pred_out_feats, stream_sizes)
            loss: torch.Tensor = 0  # ty: ignore[invalid-assignment]  # accumulates Tensors
            for pred_stream, stream, sw in zip(pred_streams, streams, w, strict=False):
                with autocast("cuda", enabled=grad_scaler is not None):
                    loss += (
                        sw
                        * criterion(
                            pred_stream.masked_select(mask), stream.masked_select(mask)
                        ).mean()
                    )
        elif feats_criterion == "laplace":
            with autocast("cuda", enabled=grad_scaler is not None):
                loss = criterion(pred_out_feats, out_feats).masked_select(mask).mean()
            pred_out_feats = pred_out_feats.chunk(2, dim=-1)[0]
        else:
            with autocast("cuda", enabled=grad_scaler is not None):
                loss = criterion(
                    pred_out_feats.masked_select(mask), out_feats.masked_select(mask)
                ).mean()

    if prediction_type == PredictionType.PROBABILISTIC:
        with torch.no_grad():
            pred_out_feats_ = mdn_get_most_probable_sigma_and_mu(pi, sigma, mu)[1]
    else:
        pred_out_feats_ = pred_out_feats
    distortions = compute_distortions(pred_out_feats_, out_feats, lengths, out_scaler)

    if train:
        if grad_scaler is not None:
            grad_scaler.scale(loss).backward()
            grad_scaler.step(optimizer)
            grad_scaler.update()
        else:
            loss.backward()
            optimizer_step(optimizer, loss)

    return loss, distortions


@logging_redirect_tqdm()  # keep tqdm bars intact while logging
def train_loop(
    config: DictConfig,
    logger: logging.Logger,
    device: torch.device,
    model: Model,
    optimizer: Optimizer,
    lr_scheduler: LRScheduler,
    grad_scaler: GradScaler | None,
    data_loaders: dict[str, DataLoader],
    samplers: dict[str, DistributedSampler | None],
    writer: SummaryWriter | None,
    out_scaler: PyTorchStandardScaler,
    use_mlflow: bool,
) -> float:
    out_dir = Path(to_absolute_path(config.train.out_dir))
    best_dev_loss = torch.finfo(torch.float32).max
    last_dev_loss = torch.finfo(torch.float32).max
    best_epoch = 0
    # NOTE: patience should be larger than the step_size of StepLR
    es_config = config.train.get("early_stopping") or {}
    early_stopping = EarlyStopping(
        es_config.get("patience"), es_config.get("min_delta", 0.0)
    )
    restore_best = es_config.get("restore_best", False)
    should_stop = False

    if "feats_criterion" not in config.train:
        logger.warning(
            "feats_criterion is not found in the train config. Fallback to MSE."
        )
        feats_criterion = "mse"
    else:
        feats_criterion = config.train.feats_criterion

    if dist.is_initialized() and dist.get_rank() != 0:

        def tqdm(x: Iterable, **kwargs: object) -> Iterable:
            return x

    else:
        from tqdm.auto import tqdm

    train_iter = 1
    epoch = 0
    for epoch in tqdm(
        range(1, config.train.nepochs + 1), desc="Epochs", colour="green"
    ):
        for phase in data_loaders:
            train = phase.startswith("train")
            # schedulefree optimizers need to switch between train and eval modes
            if hasattr(optimizer, "train"):
                optimizer.train() if train else optimizer.eval()  # ty: ignore[not-callable, missing-attribute]  # schedulefree-only API
            # https://pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler
            sampler = samplers[phase]
            if dist.is_initialized() and train and sampler is not None:
                sampler.set_epoch(epoch)
            running_loss = 0
            running_metrics = {}
            for in_feats, out_feats, lengths in tqdm(
                data_loaders[phase], desc=f"{phase} iter", leave=False
            ):
                # NOTE: This is needed for pytorch's PackedSequence
                lengths, indices = torch.sort(lengths, dim=0, descending=True)
                in_feats, out_feats = (
                    in_feats[indices].to(device),
                    out_feats[indices].to(device),
                )
                loss, log_metrics = train_step(
                    model=model,
                    optimizer=optimizer,
                    grad_scaler=grad_scaler,
                    train=train,
                    in_feats=in_feats,
                    out_feats=out_feats,
                    lengths=lengths,
                    out_scaler=out_scaler,
                    feats_criterion=feats_criterion,
                    stream_wise_loss=config.train.stream_wise_loss,
                    stream_weights=config.model.stream_weights,
                    stream_sizes=config.model.stream_sizes,
                )

                if train:
                    if writer is not None:
                        for key, val in log_metrics.items():
                            writer.add_scalar(f"{key}_Step/{phase}", val, train_iter)
                    train_iter += 1

                running_loss += loss.item()
                for k, v in log_metrics.items():
                    try:
                        running_metrics[k] += float(v)
                    except KeyError:
                        running_metrics[k] = float(v)

            ave_loss = running_loss / len(data_loaders[phase])
            if writer is not None:
                writer.add_scalar(f"Loss/{phase}", ave_loss, epoch)
            if use_mlflow:
                mlflow.log_metric(f"{phase}_loss", ave_loss, step=epoch)

            ave_loss = running_loss / len(data_loaders[phase])
            logger.info("[%s] [Epoch %s]: loss %s", phase, epoch, ave_loss)
            if writer is not None:
                writer.add_scalar(f"Loss_Epoch/{phase}", ave_loss, epoch)
            if use_mlflow:
                mlflow.log_metric(f"{phase}_loss", ave_loss, step=epoch)

            for k, v in running_metrics.items():
                ave_v = v / len(data_loaders[phase])
                if writer is not None:
                    writer.add_scalar(f"{k}_Epoch/{phase}", ave_v, epoch)
                if use_mlflow:
                    mlflow.log_metric(f"{phase}_{k}", ave_v, step=epoch)

            if not train:
                last_dev_loss = ave_loss
                should_stop = early_stopping.step(ave_loss, epoch)
            if not train and ave_loss < best_dev_loss:
                best_dev_loss = ave_loss
                best_epoch = epoch
                save_checkpoint(
                    logger, out_dir, model, optimizer, lr_scheduler, epoch, is_best=True
                )

        lr_scheduler.step()
        if epoch % config.train.checkpoint_epoch_interval == 0:
            save_checkpoint(
                logger, out_dir, model, optimizer, lr_scheduler, epoch, is_best=False
            )

        if early_stopping.enabled and dist.is_initialized():
            # dev loss differs between ranks; follow rank 0 (which saves best_loss.pth)
            flag = torch.tensor(int(should_stop), device=device)
            dist.broadcast(flag, src=0)
            should_stop = bool(flag.item())
        if should_stop:
            logger.info(
                "Early stopping at epoch %s (no improvement for %s epochs)",
                epoch,
                early_stopping.patience,
            )
            break

    save_checkpoint(logger, out_dir, model, optimizer, lr_scheduler, epoch)
    is_main = not dist.is_initialized() or dist.get_rank() == 0
    if restore_best and best_epoch > 0 and is_main:
        shutil.copyfile(out_dir / "best_loss.pth", out_dir / "latest.pth")
        logger.info("Restored the best checkpoint (epoch %s) to latest.pth", best_epoch)
    if writer is not None:
        writer.add_scalar("EarlyStopping/stop_epoch", epoch, epoch)
        writer.add_scalar("EarlyStopping/best_epoch", best_epoch, epoch)
    logger.info("The best loss was %s at epoch %s", best_dev_loss, best_epoch)
    if use_mlflow:
        mlflow.log_metric("best_dev_loss", best_dev_loss, step=epoch)
        mlflow.log_artifacts(str(out_dir))

    return last_dev_loss


@hydra.main(config_path="conf/train", config_name="config")
def my_app(config: DictConfig) -> float:
    if "max_time_frames" in config.data and config.data.max_time_frames > 0:
        collate_fn = partial(
            collate_fn_random_segments, max_time_frames=config.data.max_time_frames
        )
    else:
        collate_fn = collate_fn_default

    if config.train.use_ddp:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        device_id = rank % torch.cuda.device_count()
        torch.cuda.set_device(device_id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (
        model,
        optimizer,
        lr_scheduler,
        grad_scaler,
        data_loaders,
        samplers,
        writer,
        logger,
        _,
        out_scaler,
    ) = setup(config, device, collate_fn)

    assert out_scaler is not None
    out_scaler = PyTorchStandardScaler(
        torch.from_numpy(out_scaler.mean_), torch.from_numpy(out_scaler.scale_)
    ).to(device)
    use_mlflow = config.mlflow.enabled

    if use_mlflow:
        with mlflow.start_run() as run:
            # NOTE: modify out_dir when running with mlflow
            config.train.out_dir = f"{config.train.out_dir}/{run.info.run_id}"
            save_configs(config)
            log_params_from_omegaconf_dict(config)
            last_dev_loss = train_loop(
                config=config,
                logger=logger,
                device=device,
                model=model,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                grad_scaler=grad_scaler,
                data_loaders=data_loaders,
                samplers=samplers,
                writer=writer,
                out_scaler=out_scaler,
                use_mlflow=use_mlflow,
            )
    else:
        save_configs(config)
        last_dev_loss = train_loop(
            config=config,
            logger=logger,
            device=device,
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            grad_scaler=grad_scaler,
            data_loaders=data_loaders,
            samplers=samplers,
            writer=writer,
            out_scaler=out_scaler,
            use_mlflow=use_mlflow,
        )

    return last_dev_loss


def entry() -> None:
    my_app()


if __name__ == "__main__":
    my_app()
