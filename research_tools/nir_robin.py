"""Fixed protocol for one sequential NIR soft/hard pair."""

import re

from .schema import Json

MARKS = (0, 300, 600, 900, 1200, 1500, 1800)


def validate(manifest: Json) -> Json:
    if (
        set(manifest) - {"adam_seconds"} != {"contract", "kind", "registration", "revision"}
        or manifest.get("adam_seconds", 600) not in (600, 1200)
        or type(manifest.get("adam_seconds", 600)) is not int
        or manifest["contract"] != 9
        or manifest["kind"] != "nir-robin-equal-time"
        or manifest["registration"] != "prospective"
        or not isinstance(manifest["revision"], str)
        or not re.fullmatch("[0-9a-f]{40}", manifest["revision"])
    ):
        raise ValueError("Expected fixed NIR Robin protocol")
    return manifest


def plan(manifest: Json) -> Json:
    return {
        **validate(manifest),
        "trials": 2,
        "branches": ["soft", "hard"],
        "adam_seconds": manifest.get("adam_seconds", 600),
        "total_seconds_per_branch": 1800,
        "marks": list(MARKS),
        "interior_points": 4096,
        "seed": 11,
    }
