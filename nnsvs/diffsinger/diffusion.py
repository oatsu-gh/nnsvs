from collections import deque
from collections.abc import Callable, Sequence
from functools import partial

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from nnsvs.base import BaseModel, Lengths, PredictionType


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: tuple[int, ...]) -> torch.Tensor:
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def noise_like(
    shape: tuple[int, ...],
    noise_fn: Callable[..., torch.Tensor],
    device: torch.device,
    repeat: bool = False,
) -> torch.Tensor:
    if repeat:
        resid = [1] * (len(shape) - 1)
        shape_one = (1, *shape[1:])

        return noise_fn(*shape_one, device=device).repeat(shape[0], *resid)

    else:
        return noise_fn(*shape, device=device)


def linear_beta_schedule(
    timesteps: int, min_beta: float = 1e-4, max_beta: float = 0.06
) -> np.ndarray:
    """Linear schedule"""
    betas = np.linspace(min_beta, max_beta, timesteps)
    return betas


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> np.ndarray:
    """Cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, a_min=0, a_max=0.999)


beta_schedule = {
    "cosine": cosine_beta_schedule,
    "linear": linear_beta_schedule,
}


class GaussianDiffusion(BaseModel):
    # buffers registered in __init__
    betas: torch.Tensor
    alphas_cumprod: torch.Tensor
    alphas_cumprod_prev: torch.Tensor
    sqrt_alphas_cumprod: torch.Tensor
    sqrt_one_minus_alphas_cumprod: torch.Tensor
    log_one_minus_alphas_cumprod: torch.Tensor
    sqrt_recip_alphas_cumprod: torch.Tensor
    sqrt_recipm1_alphas_cumprod: torch.Tensor
    posterior_variance: torch.Tensor
    posterior_log_variance_clipped: torch.Tensor
    posterior_mean_coef1: torch.Tensor
    posterior_mean_coef2: torch.Tensor

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        denoise_fn: nn.Module,
        encoder: nn.Module | None = None,
        K_step: int = 100,
        betas: np.ndarray | torch.Tensor | None = None,
        schedule_type: str = "linear",
        scheduler_params: dict[str, float] | None = None,
        norm_scale: float = 10,
        pndm_speedup: int | None = None,
        clip_x0: float = 1.0,
        sigma_data: float | None = None,
        sample_steps: Sequence[int] | None = None,
    ) -> None:
        # clip_x0: bound of the x0 estimate at sampling, in the normalized space
        # (features / norm_scale): 1.0 = ±norm_scale std of standardized features
        # sigma_data: opt-in few-step sampling. The network estimates x0 directly with
        # the EDM preconditioning (https://arxiv.org/abs/2206.00364); the value is the
        # std of the data in the normalized space (0.1 for standardized features and
        # norm_scale=10). Weights trained to predict the noise can be fine-tuned
        # sample_steps: decreasing diffusion steps visited at sampling (sigma_data only).
        # Few steps flatten fine details: prefer 16 over 4 unless speed matters
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.denoise_fn = denoise_fn
        self.K_step = K_step
        self.pndm_speedup = pndm_speedup
        self.encoder = encoder
        self.norm_scale = norm_scale
        self.clip_x0 = clip_x0
        if scheduler_params is None:
            if schedule_type == "linear":
                scheduler_params = {"max_beta": 0.06}
            elif schedule_type == "cosine":
                scheduler_params = {"s": 0.008}

        if encoder is not None:
            assert encoder.in_dim == in_dim, (
                f"encoder.in_dim ({encoder.in_dim}) does not match in_dim ({in_dim})"
            )
        assert out_dim == denoise_fn.in_dim, (
            f"denoise_fn.in_dim ({denoise_fn.in_dim}) does not match out_dim ({out_dim})"
        )

        if pndm_speedup:
            raise NotImplementedError("pndm_speedup is not implemented yet")

        self.sigma_data = sigma_data
        self.sample_steps = [int(t) for t in sample_steps or []]
        if (sigma_data is None) != (not self.sample_steps):
            raise ValueError("sigma_data and sample_steps must be given together")
        if sigma_data is not None and sigma_data <= 0:
            raise ValueError(f"sigma_data must be positive: {sigma_data}")
        if self.sample_steps and (
            self.sample_steps != sorted(set(self.sample_steps), reverse=True)
            or self.sample_steps[0] >= K_step
            or self.sample_steps[-1] < 0
        ):
            raise ValueError(
                f"sample_steps must decrease within [0, {K_step}): {self.sample_steps}"
            )

        if betas is not None:
            betas = (
                betas.detach().cpu().numpy()
                if isinstance(betas, torch.Tensor)
                else betas
            )
        else:
            betas = beta_schedule[schedule_type](K_step, **(scheduler_params or {}))

        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])

        self.noise_list = deque(maxlen=4)

        to_torch = partial(torch.tensor, dtype=torch.float32)
        self.register_buffer("betas", to_torch(betas))
        self.register_buffer("alphas_cumprod", to_torch(alphas_cumprod))
        self.register_buffer("alphas_cumprod_prev", to_torch(alphas_cumprod_prev))

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer("sqrt_alphas_cumprod", to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", to_torch(np.sqrt(1.0 - alphas_cumprod))
        )
        self.register_buffer(
            "log_one_minus_alphas_cumprod", to_torch(np.log(1.0 - alphas_cumprod))
        )
        self.register_buffer(
            "sqrt_recip_alphas_cumprod", to_torch(np.sqrt(1.0 / alphas_cumprod))
        )
        self.register_buffer(
            "sqrt_recipm1_alphas_cumprod", to_torch(np.sqrt(1.0 / alphas_cumprod - 1))
        )

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)
        self.register_buffer("posterior_variance", to_torch(posterior_variance))
        # below: log calculation clipped because the posterior variance is 0
        # at the beginning of the diffusion chain
        self.register_buffer(
            "posterior_log_variance_clipped",
            to_torch(np.log(np.maximum(posterior_variance, 1e-20))),
        )
        self.register_buffer(
            "posterior_mean_coef1",
            to_torch(betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            to_torch(
                (1.0 - alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - alphas_cumprod)
            ),
        )

    # NOTE: since the original impl. assume the data is distributed in [-1, 1]
    # let us (roughly) convert N(0,1) noramlized to data to [-1, 1]
    def _norm(self, x: torch.Tensor, a_max: float = 10) -> torch.Tensor:
        return x / a_max

    def _denorm(self, x: torch.Tensor, a_max: float = 10) -> torch.Tensor:
        return x * a_max

    def prediction_type(self) -> PredictionType:
        return PredictionType.DIFFUSION

    def q_mean_variance(
        self, x_start: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
        variance = extract(1.0 - self.alphas_cumprod, t, x_start.shape)
        log_variance = extract(self.log_one_minus_alphas_cumprod, t, x_start.shape)
        return mean, variance, log_variance

    def predict_start_from_noise(
        self, x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def q_posterior(
        self, x_start: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(
        self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, clip_denoised: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        noise_pred = self.denoise_fn(x, t, cond=cond)
        x_recon = self.predict_start_from_noise(x, t=t, noise=noise_pred)

        if clip_denoised:
            x_recon.clamp_(-self.clip_x0, self.clip_x0)

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(
            x_start=x_recon, x_t=x, t=t
        )
        return model_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def p_sample(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        noise_fn: Callable[..., torch.Tensor] = torch.randn,
        clip_denoised: bool = True,
        repeat_noise: bool = False,
    ) -> torch.Tensor:
        b, *_, device = *x.shape, x.device
        model_mean, _, model_log_variance = self.p_mean_variance(
            x=x, t=t, cond=cond, clip_denoised=clip_denoised
        )
        noise = noise_like(x.shape, noise_fn, device, repeat_noise)
        # no noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise

    @torch.no_grad()
    def p_sample_plms(
        self, x: torch.Tensor, t: torch.Tensor, interval: int, cond: torch.Tensor
    ) -> torch.Tensor:
        """Use the PLMS method from Pseudo Numerical Methods for Diffusion Models on Manifolds
        https://arxiv.org/abs/2202.09778.
        """

        def get_x_pred(
            x: torch.Tensor, noise_t: torch.Tensor, t: torch.Tensor
        ) -> torch.Tensor:
            a_t = extract(self.alphas_cumprod, t, x.shape)
            a_prev = extract(
                self.alphas_cumprod,
                torch.max(t - interval, torch.zeros_like(t)),
                x.shape,
            )
            a_t_sq, a_prev_sq = a_t.sqrt(), a_prev.sqrt()

            x_delta = (a_prev - a_t) * (
                (1 / (a_t_sq * (a_t_sq + a_prev_sq))) * x
                - 1
                / (a_t_sq * (((1 - a_prev) * a_t).sqrt() + ((1 - a_t) * a_prev).sqrt()))
                * noise_t
            )
            x_pred = x + x_delta

            return x_pred

        noise_list = self.noise_list
        noise_pred = self.denoise_fn(x, t, cond=cond)

        if len(noise_list) == 0:
            x_pred = get_x_pred(x, noise_pred, t)
            # noise_pred_prev = self.denoise_fn(x_pred, max(t - interval, 0), cond=cond)
            noise_pred_prev = self.denoise_fn(
                x_pred, torch.max(t - interval, torch.zeros_like(t)), cond=cond
            )
            noise_pred_prime = (noise_pred + noise_pred_prev) / 2
        elif len(noise_list) == 1:
            noise_pred_prime = (3 * noise_pred - noise_list[-1]) / 2
        elif len(noise_list) == 2:
            noise_pred_prime = (
                23 * noise_pred - 16 * noise_list[-1] + 5 * noise_list[-2]
            ) / 12
        elif len(noise_list) >= 3:
            noise_pred_prime = (
                55 * noise_pred
                - 59 * noise_list[-1]
                + 37 * noise_list[-2]
                - 9 * noise_list[-3]
            ) / 24

        x_prev = get_x_pred(x, noise_pred_prime, t)
        noise_list.append(noise_pred)

        return x_prev

    def q_sample(
        self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def _edm_coefs(
        self, t: torch.Tensor, x_shape: tuple[int, ...]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(sigma, c_skip, c_out) of x0 = c_skip * (x0 + sigma * noise) + c_out * F"""
        assert self.sigma_data is not None
        sigma = extract(self.sqrt_recipm1_alphas_cumprod, t, x_shape)
        var = sigma**2 + self.sigma_data**2
        return sigma, self.sigma_data**2 / var, sigma * self.sigma_data / var.sqrt()

    def _random_steps(self, B: int, device: torch.device) -> torch.Tensor:
        """Diffusion steps whose noise level is uniform on a log scale"""
        level = self.sqrt_recipm1_alphas_cumprod[1:].log()
        u = level[0] + (level[-1] - level[0]) * torch.rand(B, 1, device=device)
        return (level[None] - u).abs().argmin(1) + 1

    def estimate_x0(
        self, h: torch.Tensor, y: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """Estimate y from its noisy version (``sigma_data`` only), for losses on y.

        Args:
            h (torch.Tensor): output of the encoder (B, T, C)
            y (torch.Tensor): features (B, T, out_dim)
            t (torch.Tensor): diffusion steps (B,)
            noise (torch.Tensor): unit noise (B, T, out_dim)

        Returns:
            torch.Tensor: (B, T, out_dim), in the scale of y
        """
        x = self._norm(y, self.norm_scale).transpose(1, 2)[:, None]
        noise = noise.transpose(1, 2)[:, None]
        sigma, c_skip, c_out = self._edm_coefs(t, x.shape)
        f = self.denoise_fn(self.q_sample(x, t, noise), t, h.transpose(1, 2))
        x0 = c_skip * (x + sigma * noise) - c_out * f
        return self._denorm(x0[:, 0].transpose(1, 2), self.norm_scale)

    def x0_scale(self, t: torch.Tensor) -> torch.Tensor:
        """Error scale (B, 1, 1) of :meth:`estimate_x0`: dividing the error by it gives
        the error of the training target"""
        return self._edm_coefs(t, (len(t), 1, 1))[2] * self.norm_scale

    def _sample_few_steps(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Deterministic sampling (probability flow ODE) from unit noise x"""
        steps = [
            torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
            for t in self.sample_steps
        ]
        x0 = x
        for i, t in enumerate(steps):
            sigma, c_skip, c_out = self._edm_coefs(t, x.shape)
            if i == 0:
                x = sigma * x
            # the network takes the variance-preserving scale, and its output has the
            # sign of the noise, as in noise prediction
            noisy = extract(self.sqrt_alphas_cumprod, t, x.shape) * x
            x0 = c_skip * x - c_out * self.denoise_fn(noisy, t, cond)
            x0 = x0.clamp(-self.clip_x0, self.clip_x0)
            if i + 1 < len(steps):
                sigma_next = self._edm_coefs(steps[i + 1], x.shape)[0]
                x = x0 + sigma_next / sigma * (x - x0)
        return x0

    def forward(
        self,
        cond: torch.Tensor,
        lengths: Lengths | None = None,
        y: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward step

        The returned pair is (target, prediction): the noise and its estimate, or the
        preconditioned target of the x0 estimate if ``sigma_data`` is given.

        Args:
            cond (torch.Tensor): conditioning features of shaep (B, T, encoder_hidden_dim)
            lengths (torch.Tensor): lengths of each sequence in the batch
            y (torch.Tensor): ground truth of shape (B, T, C)

        Returns:
            tuple of tensors (B, T, in_dim), (B, T, in_dim)

        """
        B = cond.shape[0]
        device = cond.device

        if self.encoder is not None:
            cond = self.encoder(cond, lengths)

        # (B, M, T)
        cond = cond.transpose(1, 2)

        assert y is not None, "y is required for training"
        few_step = self.sigma_data is not None
        if few_step:
            t = self._random_steps(B, device)
        else:
            t = torch.randint(0, self.K_step, (B,), device=device).long()
        x = self._norm(y, self.norm_scale)
        x = x.transpose(1, 2)[:, None, :, :]  # [B, 1, M, T]

        noise = torch.randn_like(x)
        x_noisy = self.q_sample(x_start=x, t=t, noise=noise)
        x_recon = self.denoise_fn(x_noisy, t, cond)
        if few_step:
            sigma, c_skip, c_out = self._edm_coefs(t, x.shape)
            noise = (c_skip * (x + sigma * noise) - x) / c_out

        noise = noise.squeeze(1).transpose(1, 2)
        x_recon = x_recon.squeeze(1).transpose(1, 2)

        return noise, x_recon

    def inference(
        self, cond: torch.Tensor, lengths: Lengths | None = None
    ) -> torch.Tensor:
        B = cond.shape[0]
        device = cond.device

        if self.encoder is not None:
            cond = self.encoder(cond, lengths)

        # (B, M, T)
        cond = cond.transpose(1, 2)

        t = self.K_step
        shape = (cond.shape[0], 1, self.out_dim, cond.shape[2])
        x = torch.randn(shape, device=device)

        if self.sample_steps:
            x = self._sample_few_steps(x, cond)
        elif self.pndm_speedup:
            self.noise_list = deque(maxlen=4)
            iteration_interval = int(self.pndm_speedup)
            for i in tqdm(
                reversed(range(0, t, iteration_interval)),
                desc="sample time step",
                total=t // iteration_interval,
                leave=False,
            ):
                x = self.p_sample_plms(
                    x,
                    torch.full((B,), i, device=device, dtype=torch.long),
                    iteration_interval,
                    cond,
                )
        else:
            for i in tqdm(
                reversed(range(0, t)), desc="sample time step", total=t, leave=False
            ):
                x = self.p_sample(
                    x, torch.full((B,), i, device=device, dtype=torch.long), cond
                )
        x = self._denorm(x[:, 0].transpose(1, 2), self.norm_scale)
        return x
