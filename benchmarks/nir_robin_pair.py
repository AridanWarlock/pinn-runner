"""Prepare and train the paired NIR benchmark with a single interior point set."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch

from pinnstorch.runner.factory import SolverFactory
from pinnstorch.runner.problem import load_problem
from pinnstorch.runner.settings import TaskSettings
from pinnstorch.training.refinement import FixedObjective

from .cases import CASES
from .density import nested_points
from .equal_time import TimedSnapshot, train_equal_time
from .fingerprints import tensor_fingerprint

SOURCE = Path(__file__).parent / "problems/heat_nir_robin2d/functions.py"


def run_pair(
    output: Path,
    device: str,
    *,
    adam_seconds: float,
    total_seconds: float,
    marks: tuple[float, ...],
    point_count: int = 4096,
) -> None:
    output.mkdir(parents=True, exist_ok=False)
    config = CASES["heat_robin2d"].config(device, 2, 11)
    config["domain"]["time"]["interval"] = [0, 1]
    config["training"]["collocation"]["points"] = point_count
    config["boundaries"] = [
        dict(kind="neumann", field="u", axis="x", side="lower", value_function="left_neumann"),
        dict(
            kind="robin",
            field="u",
            axis="x",
            side="upper",
            value_function="right_robin",
            alpha=1,
            beta=1,
        ),
        *[
            dict(kind="neumann", field="u", axis="y", side=side, value=0)
            for side in ("lower", "upper")
        ],
    ]
    config["validation"] = False
    points = nested_points(11, point_count, [0, 0, 0], [1, 1, 1])
    points_hash = tensor_fingerprint({"interior": torch.from_numpy(points)})
    branches = []
    hashes = []
    for name, constraint in (("soft", "soft"), ("hard", "hard_initial_robin")):
        config["training"]["constraints"] = constraint
        settings = TaskSettings.read(config)
        directory = output / name
        directory.mkdir()
        settings.save(directory / "config.yaml")
        factory = SolverFactory(settings, load_problem(SOURCE), directory, SOURCE.parent)
        objects = factory.build(False)
        model = objects.model.to(torch.device(device))
        datasets = dict(zip(objects.data.condition_names, objects.data.train_datasets))
        datasets["equations"].store(points[:, :-1].copy(), points[:, -1:].copy(), {})
        model.function_mapping = {key: dataset.loss_fn for key, dataset in datasets.items()}
        objective = FixedObjective.capture(objects.data, torch.device(device))
        columns, clock, _ = objective.batches["equations"]
        actual = torch.cat([*columns, clock], dim=1).cpu()
        if tensor_fingerprint({"interior": actual}) != points_hash:
            raise ValueError("The fixed equation samples differ from the shared points")
        hashes.append(tensor_fingerprint(dict(model.named_parameters())))
        branches.append((directory, model, objective))
    if hashes[0] != hashes[1]:
        raise ValueError("Initial trainable weights differ between branches")
    torch.save(torch.from_numpy(points), output / "interior.pt")
    (output / "pair.json").write_text(
        json.dumps(
            {
                "initial_weights_sha256": hashes[0],
                "interior_sha256": points_hash,
                "adam_seconds": adam_seconds,
                "total_seconds": total_seconds,
                "marks": marks,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    for directory, model, objective in branches:

        def save(row: TimedSnapshot, state: dict[str, torch.Tensor]) -> None:
            torch.save(state, directory / f"snapshot-{row.target_seconds:g}.pt")
            with (directory / "snapshots.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(asdict(row)) + "\n")

        train_equal_time(
            model,
            objective,
            adam_seconds=adam_seconds,
            total_seconds=total_seconds,
            marks=marks,
            save=save,
        )
