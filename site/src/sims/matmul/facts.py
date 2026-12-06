"""Facts the matmul narration relies on, computed with torch's `@` -> facts.json.

This script only COMPUTES. The claims are declared in config.json and checked by
scripts/test_snippets.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from simref import config, dump, filled, matmul_case  # noqa: E402

cfg = config("matmul")
presets = {p["id"]: matmul_case(p["a"], p["b"]) for p in cfg["presets"]}
cases = list(presets.values()) + [matmul_case(filled(sa), filled(sb)) for sa, sb in cfg["extraShapes"]]

pizza = next(p for p in cfg["presets"] if p["id"] == "pizza")
distances = pizza["a"]["values"][0::2]  # column 0 of the (4, 2) table; column 1 is all ones
bad = next(p for p in cfg["presets"] if p["id"] == "bad")

dump({
    "presets": presets,
    "cases": cases,
    "pizzaByHand": [cfg["pizza"]["w"] * d + cfg["pizza"]["b"] for d in distances],
    "pizzaDeliveries": len(distances),
    "badErrorText": "mat1 and mat2 shapes cannot be multiplied ({}x{} and {}x{})".format(*bad["a"]["shape"], *bad["b"]["shape"]),
})
