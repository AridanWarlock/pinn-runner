"""Timed optimizer stages for a fixed PINN objective."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from pinnstorch.models.pinn_module import PINNModule
from pinnstorch.training.refinement import FixedObjective


@dataclass(frozen=True)
class TimedSnapshot:
    target_seconds: float
    training_seconds: float
    adam_steps: int
    lbfgs_steps: int
    lbfgs_closures: int


def train_equal_time(
    model: PINNModule,
    objective: FixedObjective,
    *,
    adam_seconds: float,
    total_seconds: float,
    marks: tuple[float, ...],
    save: Callable[[TimedSnapshot, dict[str, torch.Tensor]], None],
) -> None:
    """Save the last completed update at or before each requested mark.

    The clock accumulates synchronized optimizer work. Snapshot copies and
    publication run outside that clock. A step crossing the stage deadline
    is discarded, including any parameter changes made by line search.
    """
    if not (
        0 < adam_seconds < total_seconds
        and marks
        and marks[0] == 0
        and marks[-1] == total_seconds
        and adam_seconds in marks
        and all(a < b for a, b in zip(marks, marks[1:]))
    ):
        raise ValueError("Invalid training stages or snapshot marks")

    parameters = tuple(model.parameters())
    adam = torch.optim.Adam(parameters, lr=0.001)
    lbfgs = torch.optim.LBFGS(
        parameters,
        lr=1.0,
        history_size=50,
        tolerance_grad=1e-7,
        tolerance_change=1e-12,
        max_iter=1,
        line_search_fn="strong_wolfe",
    )
    adam_steps = lbfgs_steps = closures = 0
    elapsed = 0.0
    accepted_time = 0.0
    next_mark = 0

    def snapshot() -> dict[str, torch.Tensor]:
        return {key: value.detach().clone() for key, value in model.state_dict().items()}

    def synchronize() -> None:
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)

    def loss_and_gradient(optimizer: torch.optim.Optimizer) -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        loss, _ = model.model_step(objective.fresh())
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite training loss")
        model.backward(loss)
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in parameters):
            raise FloatingPointError("Nonfinite training gradient")
        return loss.detach()

    def closure() -> torch.Tensor:
        nonlocal closures
        closures += 1
        return loss_and_gradient(lbfgs)

    def publish_through(limit: float, state: dict[str, torch.Tensor]) -> None:
        nonlocal next_mark
        while next_mark < len(marks) and marks[next_mark] <= limit:
            save(
                TimedSnapshot(marks[next_mark], accepted_time, adam_steps, lbfgs_steps, closures),
                state,
            )
            next_mark += 1

    model.train()
    publish_through(0, snapshot())
    for deadline, is_adam in ((adam_seconds, True), (total_seconds, False)):
        while elapsed < deadline:
            before = snapshot()
            previous_closures = closures
            synchronize()
            started = time.perf_counter()
            if is_adam:
                loss_and_gradient(adam)
                adam.step()
            else:
                lbfgs.step(closure)
            synchronize()
            finished = elapsed + time.perf_counter() - started
            new_closures = closures
            closures = previous_closures
            if finished > deadline:
                publish_through(deadline, before)
                model.load_state_dict(before)
                elapsed = deadline
                break
            if next_mark < len(marks) and marks[next_mark] < finished:
                publish_through(math.nextafter(finished, elapsed), before)
            elapsed = finished
            accepted_time = finished
            closures = new_closures
            adam_steps += int(is_adam)
            lbfgs_steps += int(not is_adam)
            if next_mark < len(marks) and marks[next_mark] == elapsed:
                publish_through(elapsed, snapshot())
