"""SDE step backend: samples and scores a (x_t -> x_{t+1}) transition.

Layered to mirror sgl-d's ``flow_sde_sampling`` stages so rollout sampling
(SAMPLE mode, used by trainer-side rollout) and training scoring (SCORE mode)
share the exact same dynamics and log-prob math:

  - ``prev_sample_mean_and_std``: the deterministic dynamics kernel
  - ``log_prob``: Gaussian scoring of ``prev_sample - prev_mean``
  - ``sample_step``: SAMPLE-mode composition (draws noise around prev_mean and scores it)
  - ``sde_step_logprob``: SCORE-mode composition the trainer calls

Every transition carries the sigmas the step runs on (sigma, next_sigma,
sigma_max), so both sampling and scoring need neither a scheduler nor the
timestep values.

Selected via ``--sde-step-backend-path`` (miles custom-function style); a
model family with its own dynamics overrides the two layers, not the trainer.
"""

from __future__ import annotations

import abc
import math
from typing import NamedTuple

import torch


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

    def log_prob(
        self,
        prev_sample: torch.Tensor,
        prev_mean: torch.Tensor,
        noise_std: torch.Tensor,
    ) -> torch.Tensor:
        """Gaussian log-density of the recorded transition, mean over non-batch dims."""
        log_prob = (
            -((prev_sample.detach() - prev_mean) ** 2) / (2 * noise_std**2)
            - torch.log(noise_std)
            - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
        )
        return log_prob.mean(dim=tuple(range(1, log_prob.ndim)))

    def sample_step(
        self,
        model_output: torch.Tensor,
        sample: torch.Tensor,
        *,
        noise_level: float,
        sigmas: torch.Tensor,
        next_sigmas: torch.Tensor,
        sigma_max: torch.Tensor,
        generator: torch.Generator | list[torch.Generator],
    ) -> tuple[SdeStepOutput, torch.Tensor]:
        """SAMPLE-mode step: draw variance noise around ``prev_mean`` and score via ``log_prob``.

        Returns ``(SdeStepOutput, variance_noise)`` using the exact same
        ``prev_sample_mean_and_std`` and ``log_prob`` as SCORE mode.
        """
        model_output = model_output.float()
        sample = sample.float()
        view = (-1, *([1] * (sample.ndim - 1)))
        prev_mean, noise_std, std_dev_t = self.prev_sample_mean_and_std(
            model_output,
            sample,
            sigmas.view(view),
            next_sigmas.view(view),
            sigma_max=sigma_max.view(view),
            noise_level=noise_level,
        )
        variance_noise = _draw_variance_noise(sample.shape, device=sample.device, generator=generator)
        prev_sample = prev_mean + variance_noise * noise_std
        return (
            SdeStepOutput(
                prev_sample=prev_sample,
                log_prob=self.log_prob(prev_sample, prev_mean, noise_std),
                prev_mean=prev_mean,
                std_dev_t=std_dev_t,
                noise_std=noise_std,
            ),
            variance_noise,
        )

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
        return SdeStepOutput(
            prev_sample=prev_sample,
            log_prob=self.log_prob(prev_sample, prev_mean, noise_std),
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

    def log_prob(
        self,
        prev_sample: torch.Tensor,
        prev_mean: torch.Tensor,
        noise_std: torch.Tensor,
    ) -> torch.Tensor:
        # Drops constants — pairs with rollout_log_prob_no_const=True on the engine side.
        log_prob = -((prev_sample.detach() - prev_mean) ** 2)
        return log_prob.mean(dim=tuple(range(1, log_prob.ndim)))


def _draw_variance_noise(
    shape: torch.Size | tuple[int, ...],
    *,
    device: torch.device,
    generator: torch.Generator | list[torch.Generator],
) -> torch.Tensor:
    """Draw standard normal noise of ``shape`` from one generator or one per batch item."""
    if isinstance(generator, torch.Generator):
        if generator.device.type == device.type:
            return torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
        return torch.randn(shape, device=generator.device, dtype=torch.float32, generator=generator).to(device)
    batch_size = shape[0]
    if len(generator) != batch_size:
        raise ValueError(f"Expected {batch_size} variance-noise generators, got {len(generator)}")
    row_shape = (1, *shape[1:])
    rows = [
        (
            torch.randn(row_shape, device=device, dtype=torch.float32, generator=gen)
            if gen.device.type == device.type
            else torch.randn(row_shape, device=gen.device, dtype=torch.float32, generator=gen).to(device)
        )
        for gen in generator
    ]
    return torch.cat(rows, dim=0)
