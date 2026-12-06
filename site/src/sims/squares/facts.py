"""Facts the squares narration relies on, computed with real torch -> facts.json.

This script only COMPUTES. The claims are declared in config.json and checked by
scripts/test_snippets.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from simref import config, dump, line_best_fit, line_run, squares_data  # noqa: E402

cfg = config("squares")
presets = {}
for preset in cfg["presets"]:
    x, y = squares_data(cfg, preset)
    best = line_best_fit(x, y)
    changed = [int(i) for i in preset["changes"]]
    presets[preset["id"]] = {
        "best": {"w": best["w"], "b": best["b"]},
        "bestText": {"w": f"{best['w']:.2f}", "b": f"{best['b']:.2f}"},
        "loss": best["loss"],
        "largestIndex": best["largestIndex"],
        "largestShare": best["largestShare"],
        "largestSharePercent": f"{best['largestShare'] * 100:.0f}",
        "predictionAt": [best["w"] * xi + best["b"] for xi in x],
        "predictionAtOutlier": best["w"] * x[changed[0]] + best["b"] if changed else None,
        "run": line_run(x, y, cfg["lr"], cfg["start"], cfg["maxSteps"]),
    }

dump({"presets": presets, "points": len(cfg["x"])})
