"""Best-fit lines and gradient-descent steps from real torch -> golden.json (checked by squares.test.ts)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from simref import config, dump, line_best_fit, line_sgd_states, squares_data  # noqa: E402

cfg = config("squares")
out = {}
for preset in cfg["presets"]:
    x, y = squares_data(cfg, preset)
    out[preset["id"]] = {
        "best": line_best_fit(x, y),
        "states": line_sgd_states(x, y, cfg["lr"], cfg["start"], cfg["golden"]["steps"]),
    }
dump(out)
