"""torch.reshape results for every preset and extra shape -> golden.json (checked by reshape.test.ts)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from simref import config, dump, reshape_case  # noqa: E402

cfg = config("reshape")
shapes = [p["shape"] for p in cfg["presets"]] + cfg["extraCases"]
dump({"n": cfg["n"], "cases": [reshape_case(shape, cfg["n"]) for shape in shapes]})
