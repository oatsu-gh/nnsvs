"""CUDA graphs for training steps whose batch shapes repeat every epoch (opt-in).

A training step of a model with packed (variable-length) cuDNN LSTMs runs one kernel per
time step, so it is bound by the kernel launch cost (about 10 us each on WSL2) rather
than by the GPU. :class:`ShapeGraphs` captures the forward, loss and backward of each
batch shape once and replays it afterwards; the optimizer step, gradient clipping and
the AMP grad scaler stay eager.

- One graph per key (batch shape and lengths); all graphs share one memory pool, the
  input buffers and the gradient tensors (backward accumulates into the zeroed ``.grad``).
- Random numbers (dropout, diffusion noise and time steps) come from the default CUDA
  generator, which PyTorch advances on every replay, so they are the same as in eager mode.
- Outputs are valid until the next call (graphs share the memory pool).
- A key whose capture fails, or new keys once ``max_graphs`` or the free memory limits
  (``min_free_host_gb``, ``min_free_gpu_gb``) are reached, run eagerly. Captured graphs
  are kept (no LRU eviction: every batch comes once per epoch, so evicting would mean a
  capture, slower than an eager step, on most calls).

Memory: a graph holds its kernel nodes, one or more per LSTM time step, so it grows with
the batch length T. The production acoustic model (T ~ 2000) takes about 0.75 GB of host
RAM and 0.13 GB of GPU memory (plus the shared pool) per graph, and the keys (lengths
included, since packed LSTMs bake them into the kernels) differ in every mini-batch, so
not all of them fit in memory: the limits decide how many are captured.
"""

import logging
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils._pytree import TreeSpec, tree_flatten, tree_unflatten


def is_capturing(x: torch.Tensor) -> bool:
    """True during CUDA graph capture, where host syncs (e.g. ``assert`` on tensors) fail."""
    return x.is_cuda and torch.cuda.is_current_stream_capturing()


def select_by_lengths(
    x: torch.Tensor, mask: torch.Tensor, lengths: Sequence[int]
) -> torch.Tensor:
    """``x.masked_select(mask)`` for the non-pad mask of ``lengths`` (B, T, ...).

    The same elements in the same order without a host sync (``masked_select`` has a
    data-dependent output size and cannot be captured).
    """
    x = x.expand(torch.broadcast_shapes(x.shape, mask.shape))
    return torch.cat([x[b, :n].reshape(-1) for b, n in enumerate(lengths)])


def host_available_gb() -> float:
    """MemAvailable of /proc/meminfo in GiB (inf where it is not available)."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("inf")


def gpu_available_gb(device: torch.device | None = None) -> float:
    """Free device memory plus the allocator's cached unused memory in GiB.

    The allocator releases its cached blocks when a capture needs memory.
    """
    free, _ = torch.cuda.mem_get_info(device)
    cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return (free + cached) / 2**30


def capture_limit(
    num_graphs: int,
    max_graphs: int,
    min_free_host_gb: float = 0.0,
    min_free_gpu_gb: float = 0.0,
) -> str | None:
    """Why no more graph may be captured (None: it may). Limits <= 0 are off."""
    if num_graphs >= max_graphs:
        return f"max_graphs {max_graphs} reached"
    if min_free_host_gb > 0:
        host = host_available_gb()
        if host < min_free_host_gb:
            return f"host RAM {host:.1f} GiB < min_free_host_gb {min_free_host_gb}"
    if min_free_gpu_gb > 0:
        gpu = gpu_available_gb()
        if gpu < min_free_gpu_gb:
            return f"GPU memory {gpu:.1f} GiB < min_free_gpu_gb {min_free_gpu_gb}"
    return None


@dataclass
class _Graph:
    graph: torch.cuda.CUDAGraph
    inputs: list[torch.Tensor]
    outputs: list[Any]
    spec: TreeSpec


class ShapeGraphs:
    """Captures ``fn(inputs)`` once per key and replays it (see the module docstring).

    Args:
        params: parameters whose gradients ``fn`` computes (``backward=True`` calls).
        warmup_steps: eager calls (on a side stream) before the first capture.
        max_graphs: keys beyond this run eagerly.
        min_free_host_gb, min_free_gpu_gb: once the available host RAM or GPU memory
            (GiB, checked before each capture) is below this, new keys run eagerly.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        warmup_steps: int = 3,
        max_graphs: int = 512,
        logger: logging.Logger | None = None,
        min_free_host_gb: float = 0.0,
        min_free_gpu_gb: float = 0.0,
    ) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.warmup_steps = warmup_steps
        self.max_graphs = max_graphs
        self.min_free_host_gb = min_free_host_gb
        self.min_free_gpu_gb = min_free_gpu_gb
        self.logger = logger or logging.getLogger(__name__)
        self.graphs: dict[Hashable, _Graph] = {}
        self.failed: set[Hashable] = set()
        self.num_eager = 0
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()
        self._buffers: dict[int, torch.Tensor] = {}
        self._grad_params: list[nn.Parameter] | None = None
        self._grads: list[torch.Tensor] = []
        self.full: str | None = None  # the limit reached: new keys run eagerly

    def __call__(
        self,
        key: Hashable,
        inputs: Sequence[torch.Tensor],
        fn: Callable[[Sequence[torch.Tensor]], Any],
        backward: bool = True,
    ) -> Any:  # noqa: ANN401  # the outputs of fn
        """Run ``fn(inputs)`` (``backward``: it also computes the grads of ``params``).

        Call with the gradients cleared (``optimizer.zero_grad()``) as in eager mode.
        """
        key = (backward, key)
        entry = self.graphs.get(key)
        if entry is None and self._can_capture(key, backward):
            entry = self._capture(key, inputs, fn, backward)
        if entry is None:
            return self._eager(inputs, fn, backward)
        for static, x in zip(entry.inputs, inputs, strict=True):
            static.copy_(x)
        entry.graph.replay()
        if backward:
            assert self._grad_params is not None
            for p, g in zip(self._grad_params, self._grads, strict=True):
                p.grad = g
        return tree_unflatten(entry.outputs, entry.spec)

    def summary(self) -> str:
        full = f" ({self.full})" if self.full else ""
        return (
            f"{len(self.graphs)} graphs{full}, {len(self.failed)} failed, "
            f"{self.num_eager} eager calls"
        )

    def _can_capture(self, key: Hashable, backward: bool) -> bool:
        if self.num_eager < self.warmup_steps or key in self.failed:
            return False
        if backward and self._grad_params is None:
            return False  # not known yet which parameters get gradients
        if not self.graphs and len(self.failed) >= 3:
            return False  # capture does not work for this model: stay eager
        if self.full is not None:
            return False  # a limit was reached (once: no capture near a threshold)
        full = capture_limit(
            len(self.graphs),
            self.max_graphs,
            self.min_free_host_gb,
            self.min_free_gpu_gb,
        )
        if full is not None:
            self.logger.warning(
                "CUDA graphs: %s after %d graphs, new shapes run eagerly",
                full,
                len(self.graphs),
            )
            self.full = full
            return False
        return True

    def _eager(
        self,
        inputs: Sequence[torch.Tensor],
        fn: Callable[[Sequence[torch.Tensor]], Any],
        backward: bool,
    ) -> Any:  # noqa: ANN401
        self.num_eager += 1
        if self.graphs or self.failed:
            return fn(inputs)
        # Warm up lazy initialization (cuDNN/cuBLAS, autograd, TorchScript) on the
        # capture stream so that it does not end up in a capture
        main = torch.cuda.current_stream()
        self.stream.wait_stream(main)
        with torch.cuda.stream(self.stream):
            out = fn(inputs)
        main.wait_stream(self.stream)
        # memory allocated on the side stream and used on the main stream
        for x in [*tree_flatten(out)[0], *(p.grad for p in self.params)]:
            if isinstance(x, torch.Tensor) and x.is_cuda:
                x.record_stream(main)
        if backward and self._grad_params is None:
            # parameters without gradients keep None in the graphs (as in eager mode)
            self._grad_params = [p for p in self.params if p.grad is not None]
            self._grads = [torch.zeros_like(p) for p in self._grad_params]
        return out

    def _static_input(self, i: int, x: torch.Tensor) -> torch.Tensor:
        """A view of a buffer shared by all graphs (a larger input gets a new buffer)."""
        buf = self._buffers.get(i)
        n = x.numel()
        if buf is None or buf.numel() < n or buf.dtype != x.dtype:
            buf = torch.empty(n, dtype=x.dtype, device=x.device)
            self._buffers[i] = buf  # graphs captured earlier keep the old buffer
        return buf[:n].view(x.shape)

    def _capture(
        self,
        key: Hashable,
        inputs: Sequence[torch.Tensor],
        fn: Callable[[Sequence[torch.Tensor]], Any],
        backward: bool,
    ) -> _Graph | None:
        if backward:
            assert self._grad_params is not None
            for p, g in zip(self._grad_params, self._grads, strict=True):
                p.grad = g  # backward accumulates into it in place
        static = [self._static_input(i, x) for i, x in enumerate(inputs)]
        for s, x in zip(static, inputs, strict=True):
            s.copy_(x)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
                if backward and self._grads:
                    torch._foreach_zero_(self._grads)
                out = fn(static)
        except Exception as e:  # any capture error: fall back to eager
            self.failed.add(key)
            cause = e.__context__  # the error in fn if capture_end failed after it
            self.logger.warning(
                "CUDA graph capture failed (eager for %s): %r (cause: %r)",
                key,
                e,
                cause,
            )
            for p in self.params:
                p.grad = None
            return None
        outputs, spec = tree_flatten(out)
        entry = _Graph(graph, static, outputs, spec)
        self.graphs[key] = entry
        if len(self.graphs) == 1:
            self.logger.info("CUDA graphs: captured the first graph")
        return entry


def from_config(
    config: Mapping[str, Any] | None,
    model: nn.Module,
    device: torch.device,
    logger: logging.Logger,
) -> ShapeGraphs | None:
    """:class:`ShapeGraphs` for ``train.cuda_graph`` (None: disabled or not supported).

    Keys: ``enabled`` (default false), ``warmup_steps`` (3), ``max_graphs`` (512),
    ``min_free_host_gb`` (4.0), ``min_free_gpu_gb`` (2.0) (see :class:`ShapeGraphs`);
    ``dev`` (true: the dev phase too, forward only) is read by train_acoustic.
    """
    if config is None or not config.get("enabled", False):
        return None
    reason = None
    if device.type != "cuda":
        reason = "no CUDA device"
    elif isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        reason = "DataParallel/DDP"
    elif torch.is_anomaly_enabled():
        reason = "anomaly detection"
    if reason is not None:
        logger.warning("train.cuda_graph is disabled (%s)", reason)
        return None
    logger.info("train.cuda_graph: replay the forward/backward of each batch shape")
    return ShapeGraphs(
        model.parameters(),
        warmup_steps=int(config.get("warmup_steps", 3)),
        max_graphs=int(config.get("max_graphs", 512)),
        logger=logger,
        min_free_host_gb=float(config.get("min_free_host_gb", 4.0)),
        min_free_gpu_gb=float(config.get("min_free_gpu_gb", 2.0)),
    )
