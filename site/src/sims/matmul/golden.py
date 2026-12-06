"""`a @ b` from real torch for every preset and extra shape pair -> golden.json (checked by matmul.test.ts)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from simref import config, dump, filled, matmul_case  # noqa: E402

cfg = config("matmul")
cases = [matmul_case(p["a"], p["b"]) for p in cfg["presets"]]
cases += [matmul_case(filled(sa), filled(sb)) for sa, sb in cfg["extraShapes"]]
dump({"cases": cases})
