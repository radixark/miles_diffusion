"""Deterministic ODE step backends for trainer-side rollout sampling.

Mirror ``sde_step_backend.py`` without coupling deterministic ODE transitions to
stochastic SDE/log-prob contracts: an ODE step advances ``sample`` from
``sigmas`` to ``next_sigmas`` using only ``model_output``.
"""

from __future__ import annotations

import abc

import torch


class OdeStepBackend(abc.ABC):
    @abc.abstractmethod
    def step(
        self,
        model_output: torch.Tensor,
        sample: torch.Tensor,
        *,
        sigmas: torch.Tensor,
        next_sigmas: torch.Tensor,
    ) -> torch.Tensor:
        """Advance ``sample`` from ``sigmas`` to ``next_sigmas`` deterministically."""


class FlowEulerOdeStepBackend(OdeStepBackend):
    """First-order flow-matching Euler ODE step (matches sgl-d rollout_sde_type="ode")."""

    def step(
        self,
        model_output: torch.Tensor,
        sample: torch.Tensor,
        *,
        sigmas: torch.Tensor,
        next_sigmas: torch.Tensor,
    ) -> torch.Tensor:
        model_output = model_output.float()
        sample = sample.float()
        view = (-1, *([1] * (sample.ndim - 1)))
        dt = (next_sigmas - sigmas).view(view)
        return sample + dt * model_output
