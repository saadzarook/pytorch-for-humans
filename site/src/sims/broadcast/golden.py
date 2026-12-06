"""Broadcast results from real torch for every preset and extra shape pair -> golden.json."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from simref import broadcast_case, config, dump, filled  # noqa: E402

cfg = config("broadcast")
cases = [broadcast_case(p["a"], p["b"], p["op"]) | {"values_a": p["a"]["values"], "values_b": p["b"]["values"]} for p in cfg["presets"]]
for sa, sb in cfg["extraShapes"]:
    a, b = filled(sa), filled(sb)
    cases.append(broadcast_case(a, b, "*") | {"values_a": a["values"], "values_b": b["values"]})
dump({"cases": cases})
