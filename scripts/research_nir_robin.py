"""Execute the registered NIR experiment inside the Windows queue snapshot."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from benchmarks.nir_robin_pair import run_pair  # noqa: E402
from research_tools.nir_robin import MARKS, plan  # noqa: E402
from research_tools.schema import read_object  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = plan(read_object(args.manifest))
    if not torch.cuda.is_available():
        raise RuntimeError("The registered pair requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_default_dtype(torch.float32)
    run_pair(
        args.output,
        "cuda",
        adam_seconds=protocol["adam_seconds"],
        total_seconds=1800,
        marks=MARKS,
        point_count=protocol["interior_points"],
    )


if __name__ == "__main__":
    main()
