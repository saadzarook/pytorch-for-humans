"""Facts the broadcasting narration relies on, computed with real torch -> facts.json.

This script only COMPUTES. The claims are declared in config.json and checked by
scripts/test_snippets.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from simref import broadcast_case, config, dump, filled  # noqa: E402

cfg = config("broadcast")
presets = {p["id"]: broadcast_case(p["a"], p["b"], p["op"]) for p in cfg["presets"]}
cases = list(presets.values()) + [broadcast_case(filled(sa), filled(sb), "*") for sa, sb in cfg["extraShapes"]]

# The trap: what the reader meant (3 differences, one per pair) vs what broadcasting gives (9).
trap = next(p for p in cfg["presets"] if p["id"] == "trap")
intended = [x - y for x, y in zip(trap["a"]["values"], trap["b"]["values"])]
got = presets["trap"]["values"]


def mean_square(values: list[float]) -> float:
    return sum(v * v for v in values) / len(values)


bad = next(p for p in cfg["presets"] if p["id"] == "bad")
dump({
    "presets": presets,
    "cases": cases,
    "trapIntended": {"count": len(intended), "values": intended, "meanSquare": mean_square(intended)},
    "trapGot": {"count": len(got), "meanSquare": mean_square(got)},
    "badErrorText": (
        f"The size of tensor a ({bad['a']['shape'][-1]}) must match the size of tensor b "
        f"({bad['b']['shape'][-1]}) at non-singleton dimension {len(bad['a']['shape']) - 1}"
    ),
})
