"""Данные двумерной задачи НИР со смешанными условиями Неймана и Робина."""

from typing import cast

import torch

from pinnstorch.api import Coordinates, Equation, Problem, TensorFields


def initial(c: Coordinates) -> TensorFields:
    return {"u": 1 + c.x + c.x.square() + c.y.mul(torch.pi).cos()}


def left_neumann(c: Coordinates) -> torch.Tensor:
    return cast(torch.Tensor, c.t.neg().exp().neg())


def right_robin(c: Coordinates) -> torch.Tensor:
    return cast(torch.Tensor, c.t.neg().exp() * (6 + c.y.mul(torch.pi).cos()))


def heat(e: Equation) -> torch.Tensor:
    c = e.coordinates
    source = c.t.neg().exp() * (
        -1.2 - c.x - c.x.square() + (0.1 * torch.pi**2 - 1) * c.y.mul(torch.pi).cos()
    )
    return cast(torch.Tensor, e.dt("u") - 0.1 * e.laplacian("u") - source)


problem = Problem(
    fields=("u",),
    equations={"heat": heat},
    initial=initial,
    boundary_values={"left_neumann": left_neumann, "right_robin": right_robin},
)
