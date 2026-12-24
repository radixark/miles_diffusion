"""SDE step backend: scores a recorded (x_t -> x_{t+1}) transition for training.

Layered to mirror sgl-d's ``flow_sde_sampling`` stages, so the dynamics kernel
can eventually be shared with the rollout engine (SAMPLE mode draws noise
around the same mean; SCORE mode — this trainer — scores the recorded
residual):

  - ``prev_sample_mean_and_std``: the deterministic dynamics kernel
  - ``log_prob``: Gaussian scoring of ``prev_sample - prev_mean``
  - ``sde_step_logprob``: the SCORE-mode composition the trainer calls

Every transition carries the sigmas the engine stepped with (sigma, next_sigma,
sigma_max), so scoring needs neither a scheduler nor the timestep values.

Selected via ``--sde-step-backend-path`` (miles custom-function style); a
model family with its own dynamics overrides the two layers, not the trainer.
"""

from __future__ import annotations

import abc
import math
from collections.abc import Sequence
from typing import NamedTuple

import torch


def replay_sde_variance_noise(
    sample_shape: tuple[int, ...],
    rng_states: Sequence[torch.Tensor],
    rng_devices: Sequence[str],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Replay per-item SDE variance noise ``[B, *sample_shape]`` from snapshotted RNG states.

    Matches sglang-diffusion's ``FlowRolloutController._rollout_variance_noise``: each item draws
    shape ``(1, *sample_shape)`` in ``dtype`` (fp32) on its recorded ``generator_device``.
    """
    if len(rng_states) != len(rng_devices):
        raise ValueError(f"rng_states length {len(rng_states)} != rng_devices length {len(rng_devices)}")
    batch_size = len(rng_states)
    row_shape = (1, *sample_shape)
    out = torch.empty((batch_size, *sample_shape), device=device, dtype=dtype)
    for i, (state, gen_device) in enumerate(zip(rng_states, rng_devices, strict=True)):
        if gen_device not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported SDE RNG generator device {gen_device!r}; expected 'cpu' or 'cuda'")
        if gen_device == "cuda" and device.type != "cuda":
            raise ValueError(
                f"Cannot replay a CUDA SDE RNG state on non-CUDA device {device}; "
                "use --diffusion-generator-device cpu when training/testing on CPU"
            )
        generator = torch.Generator(device=device if gen_device == "cuda" else "cpu")
        # Clone to a fresh 0-offset CPU ByteTensor: PyTorch's Generator.set_state rejects or crashes
        # on views with a non-zero storage_offset.
        generator.set_state(state.detach().to(device="cpu", dtype=torch.uint8).contiguous().clone())
        row = out[i : i + 1]
        if generator.device.type == device.type:
            torch.randn(row_shape, out=row, generator=generator)
        else:
            row.copy_(
                torch.randn(
                    row_shape,
                    device=generator.device,
                    dtype=dtype,
                    generator=generator,
                )
            )
    return out


class SdeStepOutput(NamedTuple):
    """One SDE step: the sampled latent, its log-prob and the transition's mean and stds.

    The first four fields keep ``sde_step_with_logprob``'s order.
    """

    prev_sample: torch.Tensor
    log_prob: torch.Tensor
    prev_mean: torch.Tensor
    std_dev_t: torch.Tensor
    # the std log_prob scored against; flow-SDE keeps it distinct from std_dev_t
    noise_std: torch.Tensor


class SdeStepBackend(abc.ABC):
    @abc.abstractmethod
    def prev_sample_mean_and_std(
        self,
        model_output: torch.Tensor,
        sample: torch.Tensor,
        sigma: torch.Tensor,
        sigma_prev: torch.Tensor,
        *,
        sigma_max: torch.Tensor,
        noise_level: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(prev_mean, noise_std, std_dev_t)``.

        ``noise_std`` is the Gaussian std of the transition (drives log_prob);
        ``std_dev_t`` is the diffusion-scale factor reported to the trainer
        (KL denominator) — flow-SDE keeps them distinct, CPS has them equal.
        """

    def log_prob_from_residual(
        self,
        residual: torch.Tensor,
        noise_std: torch.Tensor,
    ) -> torch.Tensor:
        """Gaussian log-density of ``residual = prev_sample - prev_mean``, mean over non-batch dims."""
        log_prob = (
            -(residual**2) / (2 * noise_std**2)
            - torch.log(noise_std)
            - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
        )
        return log_prob.mean(dim=tuple(range(1, log_prob.ndim)))

    def log_prob(
        self,
        prev_sample: torch.Tensor,
        prev_mean: torch.Tensor,
        noise_std: torch.Tensor,
    ) -> torch.Tensor:
        """Gaussian log-density of the recorded transition, mean over non-batch dims."""
        return self.log_prob_from_residual(prev_sample.detach() - prev_mean, noise_std)

    def sde_step_logprob(
        self,
        model_output: torch.Tensor,
        sample: torch.Tensor,
        *,
        prev_sample: torch.Tensor,
        noise_level: float,
        sigmas: torch.Tensor,
        next_sigmas: torch.Tensor,
        sigma_max: torch.Tensor,
        variance_noise: torch.Tensor | None = None,
        anchor_prev_mean: torch.Tensor | None = None,
    ) -> SdeStepOutput:
        model_output = model_output.float()
        sample = sample.float()
        prev_sample = prev_sample.float()
        view = (-1, *([1] * (sample.ndim - 1)))
        prev_mean, noise_std, std_dev_t = self.prev_sample_mean_and_std(
            model_output,
            sample,
            sigmas.view(view),
            next_sigmas.view(view),
            sigma_max=sigma_max.view(view),
            noise_level=noise_level,
        )
        if variance_noise is None:
            log_prob = self.log_prob(prev_sample, prev_mean, noise_std)
        else:
            anchor = prev_mean.detach() if anchor_prev_mean is None else anchor_prev_mean.detach().float()
            weighted_noise = variance_noise.detach().float() * noise_std
            prev_sample = anchor + weighted_noise
            # Keep (anchor - prev_mean) grouped so step 0 (anchor == prev_mean.detach()) cancels to exact 0.0
            # instead of suffering floating-point cancellation against large prev_mean values.
            residual = (anchor - prev_mean) + weighted_noise
            uses_custom_log_prob = (
                type(self).log_prob is not SdeStepBackend.log_prob
                and type(self).log_prob_from_residual is SdeStepBackend.log_prob_from_residual
            )
            if uses_custom_log_prob:
                log_prob = self.log_prob(prev_sample, prev_mean, noise_std)
            else:
                log_prob = self.log_prob_from_residual(residual, noise_std)
        return SdeStepOutput(
            prev_sample=prev_sample,
            log_prob=log_prob,
            prev_mean=prev_mean,
            std_dev_t=std_dev_t,
            noise_std=noise_std,
        )


class FlowSdeStepBackend(SdeStepBackend):
    """Flow-matching SDE (matches sgl-d flow_sde_sampling rollout_sde_type="sde"); current default."""

    def prev_sample_mean_and_std(
        self,
        model_output: torch.Tensor,
        sample: torch.Tensor,
        sigma: torch.Tensor,
        sigma_prev: torch.Tensor,
        *,
        sigma_max: torch.Tensor,
        noise_level: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = sigma_prev - sigma

        # sigma_max (the rollout grid's second sigma, sigmas[1]) stands in near sigma == 1, where
        # sigma / (1 - sigma) diverges; isclose, not ==, is the engine's test.
        at_one = torch.isclose(sigma, sigma.new_tensor(1.0))
        std_dev_t = torch.sqrt(sigma / (1 - torch.where(at_one, sigma_max, sigma))) * noise_level
        prev_mean = (
            sample * (1 + std_dev_t**2 / (2 * sigma) * dt)
            + model_output * (1 + std_dev_t**2 * (1 - sigma) / (2 * sigma)) * dt
        )
        return prev_mean, std_dev_t * torch.sqrt(-1 * dt), std_dev_t


class CpsSdeStepBackend(SdeStepBackend):
    """CPS dynamics (matches sgl-d flow_sde_sampling rollout_sde_type="cps")."""

    def prev_sample_mean_and_std(
        self,
        model_output: torch.Tensor,
        sample: torch.Tensor,
        sigma: torch.Tensor,
        sigma_prev: torch.Tensor,
        *,
        sigma_max: torch.Tensor,
        noise_level: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        std_dev_t = sigma_prev * math.sin(noise_level * math.pi / 2)
        pred_original = sample - sigma * model_output
        noise_estimate = sample + model_output * (1.0 - sigma)
        prev_mean = pred_original * (1.0 - sigma_prev) + noise_estimate * torch.sqrt(
            torch.clamp(sigma_prev**2 - std_dev_t**2, min=1e-12)
        )
        return prev_mean, std_dev_t, std_dev_t

    def log_prob_from_residual(
        self,
        residual: torch.Tensor,
        noise_std: torch.Tensor,
    ) -> torch.Tensor:
        # Drops constants — pairs with rollout_log_prob_no_const=True on the engine side.
        log_prob = -(residual**2)
        return log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
