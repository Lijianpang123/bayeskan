from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _open_uniform_knots(
    *,
    num_intervals: int,
    degree: int,
    low: float = -1.0,
    high: float = 1.0,
) -> torch.Tensor:
    internal = torch.linspace(low, high, num_intervals + 1)
    start = internal.new_full((degree,), low)
    end = internal.new_full((degree,), high)
    return torch.cat([start, internal, end], dim=0)


def bspline_basis(
    x: torch.Tensor,
    *,
    knots: torch.Tensor,
    degree: int,
) -> torch.Tensor:
    x = x.unsqueeze(-1)
    num_basis = knots.numel() - degree - 1
    basis = []
    for index in range(num_basis):
        left = knots[index]
        right = knots[index + 1]
        if index == num_basis - 1:
            values = ((x >= left) & (x <= right)).to(x.dtype)
        else:
            values = ((x >= left) & (x < right)).to(x.dtype)
        basis.append(values)
    result = torch.cat(basis, dim=-1)

    for current_degree in range(1, degree + 1):
        updated = []
        for index in range(num_basis):
            left_denom = knots[index + current_degree] - knots[index]
            right_denom = knots[index + current_degree + 1] - knots[index + 1]

            left_term = torch.zeros_like(result[..., index : index + 1])
            right_term = torch.zeros_like(result[..., index : index + 1])

            if float(left_denom) > 0.0:
                left_term = ((x - knots[index]) / left_denom) * result[..., index : index + 1]
            if index + 1 < num_basis and float(right_denom) > 0.0:
                right_term = (
                    (knots[index + current_degree + 1] - x) / right_denom
                ) * result[..., index + 1 : index + 2]

            updated.append(left_term + right_term)
        result = torch.cat(updated, dim=-1)
    return result


class VariationalParameter(nn.Module):
    def __init__(self, shape: tuple[int, ...], init_scale: float = 0.02) -> None:
        super().__init__()
        self.mu = nn.Parameter(torch.empty(shape).normal_(mean=0.0, std=init_scale))
        self.rho = nn.Parameter(torch.full(shape, -5.0))

    @property
    def sigma(self) -> torch.Tensor:
        return F.softplus(self.rho)

    def sample(self, stochastic: bool) -> torch.Tensor:
        if not stochastic:
            return self.mu
        epsilon = torch.randn_like(self.mu)
        return self.mu + self.sigma * epsilon

    def kl_divergence(self) -> torch.Tensor:
        variance = self.sigma.pow(2)
        return 0.5 * torch.sum(variance + self.mu.pow(2) - 1.0 - torch.log(variance + 1e-8))


class BayesKANLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        grid_size: int = 8,
        spline_order: int = 3,
        input_low: float = -1.0,
        input_high: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        knots = _open_uniform_knots(
            num_intervals=grid_size,
            degree=spline_order,
            low=input_low,
            high=input_high,
        )
        self.register_buffer("knots", knots)
        self.num_basis = knots.numel() - spline_order - 1

        self.base = VariationalParameter((out_features, in_features))
        self.spline = VariationalParameter((out_features, in_features, self.num_basis))

    def forward(self, x: torch.Tensor, *, stochastic: bool = True) -> torch.Tensor:
        x = torch.tanh(x)
        base_weight = self.base.sample(stochastic=stochastic)
        spline_weight = self.spline.sample(stochastic=stochastic)

        base_term = F.linear(F.silu(x), base_weight)
        basis = bspline_basis(x, knots=self.knots, degree=self.spline_order)
        spline_term = torch.einsum("bin,oin->bo", basis, spline_weight)
        return base_term + spline_term

    def kl_divergence(self) -> torch.Tensor:
        return self.base.kl_divergence() + self.spline.kl_divergence()


class BayesKANHead(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        *,
        grid_size: int = 8,
        spline_order: int = 3,
    ) -> None:
        super().__init__()
        self.layer1 = BayesKANLayer(
            in_features,
            hidden_features,
            grid_size=grid_size,
            spline_order=spline_order,
        )
        self.layer2 = BayesKANLayer(
            hidden_features,
            out_features,
            grid_size=grid_size,
            spline_order=spline_order,
        )

    def forward(self, x: torch.Tensor, *, stochastic: bool = True) -> torch.Tensor:
        hidden = self.layer1(x, stochastic=stochastic)
        return self.layer2(hidden, stochastic=stochastic)

    def kl_divergence(self) -> torch.Tensor:
        return self.layer1.kl_divergence() + self.layer2.kl_divergence()
