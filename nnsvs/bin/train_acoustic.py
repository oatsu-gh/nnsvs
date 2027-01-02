import logging
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import hydra
import mlflow
import torch
import torch.distributed as dist
from hydra.utils import to_absolute_path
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
from nnsvs.diffsinger.denoiser import compile_diffnet
from nnsvs.mdn import mdn_get_most_probable_sigma_and_mu, mdn_loss
from nnsvs.multistream import split_streams
from nnsvs.svs import load_vocoder
from nnsvs.train_util import (
    EarlyStopping,
    Model,
    check_resf0_config,
    collate_fn_default,
    collate_fn_random_segments,
    compute_batch_pitch_regularization_weight,
    compute_distortions,
    eval_model,
    fixed_rng,
    get_stream_weight,
    get_train_state,
    iter_batches,
    iter_batches_in_order,
    log_params_from_omegaconf_dict,
    optimizer_step,
    recalibrate_batch_norm,
    resume_training_state,
    save_checkpoint,
    save_configs,
    setup,
)
from nnsvs.util import (
    MinMaxScaler,
    PyTorchStandardScaler,
    StandardScaler,
    make_non_pad_mask,
    make_pad_mask,
)


def drop_diffusion_metrics(
    distortions: dict[str, float], pred_streams: Sequence[torch.Tensor | tuple]
) -> None:
    """Remove the metrics of the diffusion streams, whose training step gives a noise
    instead of the features. (mgc or mel, lf0, vuv[, bap])"""
    names = ("MGC_MCD", "F0_RMSE", "VUV_ERR", "BAP_MCD")
    for name, pred in zip(names, pred_streams, strict=False):
        if isinstance(pred, tuple) and len(pred) == 2:
            distortions.pop(f"ObjEval_{name}", None)


def train_step(
    logger: logging.Logger,
    model: Model,
    model_config: DictConfig,
    optim_config: DictConfig,
    optimizer: Optimizer,
    grad_scaler: GradScaler | None,
    train: bool,
    in_feats: torch.Tensor,
    out_feats: torch.Tensor,
    lengths: torch.Tensor,
    out_scaler: PyTorchStandardScaler,
    feats_criterion: str = "mse",
    pitch_reg_dyn_ws: torch.Tensor | float = 1.0,
    pitch_reg_weight: float = 1.0,
    stream_wise_loss: bool = False,
    stream_weights: list[float] | None = None,
) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
    model.train() if train else model.eval()
    optimizer.zero_grad()
    log_metrics: dict[str, float | torch.Tensor] = {}

    if feats_criterion in ["l2", "mse"]:
        criterion = nn.MSELoss(reduction="none")
    elif feats_criterion in ["l1", "mae"]:
        criterion = nn.L1Loss(reduction="none")
    else:
        raise RuntimeError("not supported criterion")

    prediction_type = (
        model.module.prediction_type()
        if isinstance(model, (nn.DataParallel, DDP))
        else model.prediction_type()
    )

    # Run forward
    with autocast("cuda", enabled=grad_scaler is not None):
        outs = model(in_feats, lengths, out_feats)
        base_model = (
            model.module if isinstance(model, (nn.DataParallel, DDP)) else model
        )
        if base_model.has_residual_lf0_prediction():
            pred_out_feats, lf0_residual = outs
        else:
            pred_out_feats, lf0_residual = outs, None

    # Mask (B, T, 1)
    with torch.no_grad():
        mask = make_non_pad_mask(lengths).unsqueeze(-1).to(in_feats.device)

    # Compute loss
    if prediction_type == PredictionType.MULTISTREAM_HYBRID:
        loss_feats: torch.Tensor = 0  # ty: ignore[invalid-assignment]  # accumulates Tensors
        streams = split_streams(out_feats, model_config.stream_sizes)
        assert len(streams) == len(pred_out_feats)
        if stream_wise_loss:
            weights = get_stream_weight(stream_weights, model_config.stream_sizes).to(
                in_feats.device
            )
        else:
            weights = [None] * len(streams)
            N = 0

        for pred_stream, stream, sw in zip(
            pred_out_feats, streams, weights, strict=False
        ):
            # DDPM
            if isinstance(pred_stream, tuple) and len(pred_stream) == 2:
                noise, x_recon = pred_stream
                loss_feats_ = criterion(
                    noise.masked_select(mask), x_recon.masked_select(mask)
                )
                if stream_wise_loss:
                    loss_feats += sw * loss_feats_.mean()
                else:
                    loss_feats += loss_feats_.sum()
                    N += len(loss_feats_.view(-1))
            # MDN
            elif isinstance(pred_stream, tuple) and len(pred_stream) == 3:
                pi, sigma, mu = pred_stream
                # (B, max(T)) or (B, max(T), D_out)
                mask_ = mask if len(pi.shape) == 4 else mask.squeeze(-1)
                # Compute loss and apply mask
                with autocast("cuda", enabled=grad_scaler is not None):
                    loss_feats_ = mdn_loss(
                        pi, sigma, mu, stream, reduce=False
                    ).masked_select(mask_)
                    if stream_wise_loss:
                        loss_feats += sw * loss_feats_.mean()  # ty: ignore[unsupported-operator]  # sw is a Tensor here
                    else:
                        loss_feats += loss_feats_.sum()
                        N += len(loss_feats_.view(-1))
            else:
                # non-MDN
                with autocast("cuda", enabled=grad_scaler is not None):
                    loss_feats_ = criterion(
                        pred_stream.masked_select(mask), stream.masked_select(mask)
                    )
                    if stream_wise_loss:
                        loss_feats += sw * loss_feats_.mean()
                    else:
                        loss_feats += loss_feats_.sum()
                        N += len(loss_feats_.view(-1))
        # NOTE: Mean over batch, time and feature axis
        if not stream_wise_loss:
            loss_feats /= N
    elif prediction_type == PredictionType.PROBABILISTIC:
        pi, sigma, mu = pred_out_feats

        # (B, max(T)) or (B, max(T), D_out)
        mask_ = mask if len(pi.shape) == 4 else mask.squeeze(-1)
        # Compute loss and apply mask
        with autocast("cuda", enabled=grad_scaler is not None):
            loss_feats = mdn_loss(pi, sigma, mu, out_feats, reduce=False)
            loss_feats = loss_feats.masked_select(mask_).mean()
    else:
        with autocast("cuda", enabled=grad_scaler is not None):
            if not isinstance(pred_out_feats, list):
                # NOTE: treat as multiple predictions
                pred_out_feats = [pred_out_feats]
            loss_feats: torch.Tensor = 0  # ty: ignore[invalid-assignment]  # accumulates Tensors
            for pred_out_feats_ in pred_out_feats:
                if stream_wise_loss:
                    weights = get_stream_weight(
                        stream_weights, model_config.stream_sizes
                    ).to(in_feats.device)
                    streams = split_streams(out_feats, model_config.stream_sizes)
                    pred_streams = split_streams(
                        pred_out_feats_, model_config.stream_sizes
                    )
                else:
                    streams = [out_feats]
                    pred_streams = [pred_out_feats_]
                    weights = [1.0]
                for pred_stream, stream, sw in zip(
                    pred_streams, streams, weights, strict=False
                ):
                    with autocast("cuda", enabled=grad_scaler is not None):
                        loss_feats += (
                            sw
                            * criterion(
                                pred_stream.masked_select(mask),
                                stream.masked_select(mask),
                            ).mean()
                        )

    # Pitch regularization
    # NOTE: l1 loss seems to be better than mse loss in my experiments
    # we could use l2 loss as suggested in the sinsy's paper
    if pitch_reg_weight > 0.0 and lf0_residual is not None:
        with autocast("cuda", enabled=grad_scaler is not None):
            if isinstance(lf0_residual, list):
                loss_pitch: torch.Tensor = 0  # ty: ignore[invalid-assignment]  # accumulates Tensors
                for lf0_residual_ in lf0_residual:
                    loss_pitch += (
                        (pitch_reg_dyn_ws * lf0_residual_.abs())
                        .masked_select(mask)
                        .mean()
                    )
            else:
                loss_pitch = (
                    (pitch_reg_dyn_ws * lf0_residual.abs()).masked_select(mask).mean()
                )
    else:
        loss_pitch = torch.tensor(0.0).to(in_feats.device)

    loss = loss_feats + pitch_reg_weight * loss_pitch
    if not train:
        with torch.no_grad():
            if prediction_type == PredictionType.MULTISTREAM_HYBRID:
                if len(pred_out_feats) == 4:
                    pred_mgc, pred_lf0, pred_vuv, pred_bap = pred_out_feats
                    if isinstance(pred_lf0, tuple) and len(pred_lf0) == 3:
                        pred_lf0 = mdn_get_most_probable_sigma_and_mu(*pred_lf0)[1]
                    elif isinstance(pred_lf0, tuple) and len(pred_lf0) == 2:
                        # Diffusion case: noise
                        pred_lf0 = pred_lf0[1]
                    if isinstance(pred_mgc, tuple) and len(pred_mgc) == 3:
                        pred_mgc = mdn_get_most_probable_sigma_and_mu(*pred_mgc)[1]
                    elif isinstance(pred_mgc, tuple) and len(pred_mgc) == 2:
                        # Diffusion case: noise
                        pred_mgc = pred_mgc[1]
                    if isinstance(pred_bap, tuple) and len(pred_bap) == 3:
                        pred_bap = mdn_get_most_probable_sigma_and_mu(*pred_bap)[1]
                    elif isinstance(pred_bap, tuple) and len(pred_bap) == 2:
                        # Diffusion case: noise
                        pred_bap = pred_bap[1]
                    pred_out_feats_ = torch.cat(
                        [pred_mgc, pred_lf0, pred_vuv, pred_bap], dim=-1
                    )
                elif len(pred_out_feats) == 3:
                    pred_mel, pred_lf0, pred_vuv = pred_out_feats
                    if isinstance(pred_lf0, tuple) and len(pred_lf0) == 3:
                        pred_lf0 = mdn_get_most_probable_sigma_and_mu(*pred_lf0)[1]
                    elif isinstance(pred_lf0, tuple) and len(pred_lf0) == 2:
                        # Diffusion case: noise
                        pred_lf0 = pred_lf0[1]
                    if isinstance(pred_mel, tuple) and len(pred_mel) == 3:
                        pred_mel = mdn_get_most_probable_sigma_and_mu(*pred_mel)[1]
                    elif isinstance(pred_mel, tuple) and len(pred_mel) == 2:
                        # Diffusion case: noise
                        pred_mel = pred_mel[1]
                    pred_out_feats_ = torch.cat([pred_mel, pred_lf0, pred_vuv], dim=-1)
                else:
                    raise RuntimeError("not supported")
            elif prediction_type == PredictionType.PROBABILISTIC:
                pred_out_feats_ = mdn_get_most_probable_sigma_and_mu(pi, sigma, mu)[1]
            else:
                if isinstance(pred_out_feats, list):
                    pred_out_feats_ = pred_out_feats[-1]
                else:
                    pred_out_feats_ = pred_out_feats
            distortions = compute_distortions(
                pred_out_feats_, out_feats, lengths, out_scaler, model_config
            )
            if prediction_type == PredictionType.MULTISTREAM_HYBRID:
                drop_diffusion_metrics(distortions, pred_out_feats)
            log_metrics.update(distortions)

    if train:
        if grad_scaler is not None:
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), optim_config.clip_norm
            )
            if not torch.isfinite(grad_norm):
                logger.info("grad norm is NaN. Skip updating")
            else:
                log_metrics["GradNorm"] = grad_norm
                grad_scaler.step(optimizer)
            grad_scaler.update()
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), optim_config.clip_norm
            )
            if not torch.isfinite(grad_norm):
                logger.info("grad norm is NaN. Skip updating")
            else:
                log_metrics["GradNorm"] = grad_norm
                optimizer_step(optimizer, loss)

    log_metrics.update(
        {
            "Loss": loss.item(),
            "Loss_Feats": loss_feats.item(),
            "Loss_Pitch": loss_pitch.item(),
        }
    )

    return loss, log_metrics


def is_dev_epoch(
    epoch: int,
    dev_interval: int,
    eval_interval: int,
    checkpoint_interval: int,
    nepochs: int,
) -> bool:
    """Whether to run the dev phase in this epoch.

    Besides every ``dev_interval`` epochs, it always runs where the weights are saved or
    evaluated: the dev phase switches schedule-free optimizers to the averaged weights and
    recalibrates the batch norm statistics, so a checkpoint without it would be broken.
    """
    return (
        epoch % dev_interval == 0
        or epoch in (1, nepochs)
        or epoch % checkpoint_interval == 0
        or (eval_interval > 1 and epoch % eval_interval == 0)
    )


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
    in_scaler: MinMaxScaler,
    out_scaler: PyTorchStandardScaler,
    use_mlflow: bool,
    vocoder: Any = None,  # noqa: ANN401  # PWG/uSFGAN/Wavehax: duck-typed inference()
    vocoder_in_scaler: StandardScaler | None = None,
    vocoder_config: DictConfig | None = None,
) -> float:
    out_dir = Path(to_absolute_path(config.train.out_dir))
    best_dev_loss = torch.finfo(torch.float32).max
    last_dev_loss = torch.finfo(torch.float32).max
    best_epoch = 0
    # Monitors the dev total loss (ave. of train_step's loss: feature loss over all
    # streams + pitch_reg_weight * pitch reg. loss), the same value as best_loss.pth.
    # NOTE: patience should be larger than the step_size of StepLR
    early_stopping = EarlyStopping.from_config(config.train)
    # Opt-in: same random draws (diffusion step t, noise) in every dev phase, so that
    # the dev losses are comparable between epochs
    dev_seed = config.train.get("dev_seed")
    # Opt-in (schedule-free optimizers): recompute the batch norm statistics with the
    # averaged weights before each dev phase (so also before saving the checkpoints),
    # on this many mini-batches of the epoch, or on the whole training set ("all")
    num_bn_batches = config.train.get("bn_recalibration_batches", 0) or 0
    bn_all_batches = num_bn_batches == "all"
    num_bn_batches = 0 if bn_all_batches else int(num_bn_batches)
    bn_batches: list = []
    should_stop = False
    # Opt-in: release the cached GPU memory after the synthesis for tensorboard and at
    # the end of each phase. On WSL a GPU memory full of cached blocks (left by the
    # synthesis or the dev phase) slows the following training steps by several times.
    empty_cuda_cache = bool(config.train.get("empty_cuda_cache", False)) and (
        torch.cuda.is_available()
    )

    # Opt-in: prepare this many mini-batches ahead in a thread
    prefetch_batches = int(config.train.get("prefetch_batches", 0) or 0)
    # Opt-in: write the checkpoints in a thread (except for the last one)
    ckpt_writer = (
        ThreadPoolExecutor(1) if config.train.get("async_checkpoint", False) else None
    )
    # Opt-in: the CPU part of the synthesis for tensorboard in another process (llsm)
    eval_executor = (
        ProcessPoolExecutor(1) if config.train.get("async_eval", False) else None
    )
    # Opt-in: faster diffusion models on CUDA (same outputs up to rounding)
    if config.train.get("compile_diffnet", False) and device.type == "cuda":
        logger.info("Compile %s DiffNet", compile_diffnet(model))

    in_lf0_idx = config.data.in_lf0_idx
    in_rest_idx = config.data.in_rest_idx
    if in_lf0_idx is None or in_rest_idx is None:
        raise ValueError("in_lf0_idx and in_rest_idx must be specified")
    pitch_reg_weight = config.train.pitch_reg_weight

    if "sample_rate" not in config.data:
        logger.warning(
            "sample_rate is not found in the data config. Fallback to 48000."
        )
        sr = 48000
    else:
        sr = config.data.sample_rate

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

    # eval_model (synthesis + figures/audio for tensorboard) runs on the first dev batch
    # every eval_epoch_interval epochs (and at the first and the last epoch; 1: in every
    # dev phase)
    eval_epoch_interval = max(1, int(config.train.get("eval_epoch_interval", 1)))
    # The dev phase runs every dev_epoch_interval epochs (see is_dev_epoch). It does not
    # change the trained weights. Training time saved, compared with 1 (calculated from
    # the llsm + diffusion model, 40000 steps, RTX 4070 Ti SUPER: 1.8 s of the 26 s of an
    # epoch are the dev phase):
    #   2: 3.5 %, 3: 4.7 %, 4: 5.3 %, 5: 5.6 %, 10: 6.3 %, without dev phase: 7.0 %
    dev_epoch_interval = max(1, int(config.train.get("dev_epoch_interval", 1) or 1))

    start_epoch, train_iter = resume_training_state(
        logger,
        config.train.get("resume"),
        lr_scheduler,
        grad_scaler,
        data_loaders["train_no_dev"],
    )
    epoch = last_dev_epoch = start_epoch
    for epoch in tqdm(
        range(start_epoch + 1, config.train.nepochs + 1),
        desc="Epochs",
        colour="green",
    ):
        run_dev = is_dev_epoch(
            epoch,
            dev_epoch_interval,
            eval_epoch_interval,
            config.train.checkpoint_epoch_interval,
            config.train.nepochs,
        )
        for phase in data_loaders:
            train = phase.startswith("train")
            if not (train or run_dev):
                continue
            # schedulefree optimizers need to switch between train and eval modes
            if hasattr(optimizer, "train"):
                optimizer.train() if train else optimizer.eval()  # ty: ignore[not-callable, missing-attribute]  # schedulefree-only API
            # https://pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler
            sampler = samplers[phase]
            if dist.is_initialized() and train and sampler is not None:
                sampler.set_epoch(epoch)
            if train:
                bn_batches = []
            elif bn_all_batches or num_bn_batches > 0:
                recalibrate_batch_norm(
                    model,
                    iter_batches_in_order(data_loaders["train_no_dev"])
                    if bn_all_batches
                    else bn_batches,
                    device,
                    use_amp=grad_scaler is not None,
                )
            running_loss = 0
            running_metrics = {}
            evaluated = not (
                epoch % eval_epoch_interval == 0 or epoch in (1, config.train.nepochs)
            )
            batches = iter_batches(data_loaders[phase], prefetch_batches)
            for batch_idx, (in_feats, out_feats, lengths) in enumerate(
                tqdm(
                    batches,
                    desc=f"{phase} iter",
                    leave=False,
                    total=len(data_loaders[phase]),
                )
            ):
                if train and run_dev and len(bn_batches) < num_bn_batches:
                    bn_batches.append((in_feats, out_feats, lengths))
                in_feats, out_feats = (
                    in_feats.to(device, non_blocking=True),
                    out_feats.to(device, non_blocking=True),
                )
                # Compute denormalized log-F0 in the musical scores
                with torch.no_grad():
                    lf0_score_denorm = (
                        in_feats[:, :, in_lf0_idx] - in_scaler.min_[in_lf0_idx]
                    ) / in_scaler.scale_[in_lf0_idx]
                    # Fill zeros for rest and padded frames
                    lf0_score_denorm *= (in_feats[:, :, in_rest_idx] <= 0).float()
                    lf0_score_denorm[make_pad_mask(lengths)] = 0

                    # Compute time-variant pitch regularization weight vector
                    # NOTE: the current impl. is very slow
                    if pitch_reg_weight > 0.0:
                        pitch_reg_dyn_ws = compute_batch_pitch_regularization_weight(
                            lf0_score_denorm,
                            decay_size=config.train.pitch_reg_decay_size,
                        )
                    else:
                        pitch_reg_dyn_ws = 1.0

                if (not train) and (not evaluated):
                    eval_model(
                        phase,
                        epoch,
                        model,
                        in_feats,
                        out_feats,
                        lengths,
                        config.model,
                        out_scaler,
                        writer,
                        sr=sr,
                        lf0_score_denorm=lf0_score_denorm,
                        use_world_codec=config.data.use_world_codec,
                        vocoder=vocoder,
                        vocoder_in_scaler=vocoder_in_scaler,
                        vocoder_config=vocoder_config,
                        max_num_eval_utts=config.train.max_num_eval_utts,
                        feature_type=config.data.get("feature_type", "world"),
                        executor=eval_executor,
                    )
                    evaluated = True
                    if empty_cuda_cache:
                        torch.cuda.empty_cache()

                seed = None if train or dev_seed is None else dev_seed + batch_idx
                # NOTE: with grad, a dev step would keep the graph of the previous one
                with fixed_rng(seed, device), torch.set_grad_enabled(train):
                    loss, log_metrics = train_step(
                        logger=logger,
                        model=model,
                        model_config=config.model,
                        optim_config=config.train.optim,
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
                        pitch_reg_dyn_ws=pitch_reg_dyn_ws,
                        pitch_reg_weight=pitch_reg_weight,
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

            if empty_cuda_cache:
                torch.cuda.empty_cache()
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
                should_stop = early_stopping.step(
                    ave_loss, epoch, epoch - last_dev_epoch
                )
                last_dev_epoch = epoch
            if not train and ave_loss < best_dev_loss:
                best_dev_loss = ave_loss
                best_epoch = epoch
                save_checkpoint(
                    logger,
                    out_dir,
                    model,
                    optimizer,
                    lr_scheduler,
                    epoch,
                    is_best=True,
                    train_state=get_train_state(
                        epoch, train_iter, grad_scaler, data_loaders["train_no_dev"]
                    ),
                    writer=ckpt_writer,
                )

        lr_scheduler.step()
        if epoch % config.train.checkpoint_epoch_interval == 0:
            save_checkpoint(
                logger,
                out_dir,
                model,
                optimizer,
                lr_scheduler,
                epoch,
                is_best=False,
                train_state=get_train_state(
                    epoch, train_iter, grad_scaler, data_loaders["train_no_dev"]
                ),
                writer=ckpt_writer,
            )

        should_stop = early_stopping.sync(should_stop, device)
        if should_stop:
            logger.info(
                "Early stopping at epoch %s (no improvement for %s epochs)",
                epoch,
                early_stopping.patience,
            )
            break

    for executor in (ckpt_writer, eval_executor):
        if executor is not None:
            executor.shutdown()
    save_checkpoint(
        logger,
        out_dir,
        model,
        optimizer,
        lr_scheduler,
        epoch,
        train_state=get_train_state(
            epoch, train_iter, grad_scaler, data_loaders["train_no_dev"]
        ),
    )
    early_stopping.finish(logger, out_dir, epoch, best_epoch, writer)
    logger.info("The best loss was %s at epoch %s", best_dev_loss, best_epoch)
    if use_mlflow:
        mlflow.log_metric("best_dev_loss", best_dev_loss, step=epoch)
        mlflow.log_artifacts(str(out_dir))

    return last_dev_loss


@hydra.main(config_path="conf/train_acoustic", config_name="config")
def my_app(config: DictConfig) -> float:
    if "max_time_frames" in config.data and config.data.max_time_frames > 0:
        collate_fn = partial(
            collate_fn_random_segments, max_time_frames=config.data.max_time_frames
        )
    else:
        if "reduction_factor" in config.model.netG:
            collate_fn = partial(
                collate_fn_default,
                reduction_factor=config.model.netG.reduction_factor,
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
        in_scaler,
        out_scaler,
    ) = setup(config, device, collate_fn)

    path = config.train.pretrained_vocoder_checkpoint
    if path is not None and len(path) > 0:
        logger.info(f"Loading pretrained vocoder checkpoint from {path}")
        vocoder, vocoder_in_scaler, vocoder_config = load_vocoder(
            path, device, config.model
        )
    else:
        vocoder, vocoder_in_scaler, vocoder_config = None, None, None

    check_resf0_config(logger, model, config, in_scaler, out_scaler)
    assert in_scaler is not None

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
                in_scaler=in_scaler,
                out_scaler=out_scaler,
                use_mlflow=use_mlflow,
                vocoder=vocoder,
                vocoder_in_scaler=vocoder_in_scaler,
                vocoder_config=vocoder_config,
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
            in_scaler=in_scaler,
            out_scaler=out_scaler,
            use_mlflow=use_mlflow,
            vocoder=vocoder,
            vocoder_in_scaler=vocoder_in_scaler,
            vocoder_config=vocoder_config,
        )
    return last_dev_loss


def entry() -> None:
    my_app()


if __name__ == "__main__":
    my_app()
