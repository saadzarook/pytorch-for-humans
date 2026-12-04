"""Facts the backprop narration relies on, computed with torch autograd -> facts.json.

This script only COMPUTES. The claims are declared in config.json and checked by
scripts/test_snippets.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from simref import backprop_round, backprop_shared_round, config, dump  # noqa: E402

cfg = config("backprop")
w, b = cfg["start"]["w"], cfg["start"]["b"]
first = backprop_round(w, b, cfg)
losses = []
for _ in range(cfg["skipRounds"] * 3):
    r = backprop_round(w, b, cfg)
    losses.append(r["loss"])
    w, b = r["w2"], r["b2"]

# The "one knob, used twice" graph: every round up to and including the one shown after "Skip".
sh = cfg["shared"]
shared_rounds = []
sw = sh["start"]["w"]
for _ in range(cfg["skipRounds"] + 1):
    r = backprop_shared_round(sw, cfg)
    shared_rounds.append(r)
    sw = r["w2"]
# Best possible w for L = sum (w*x - y)^2 is sum(x*y) / sum(x*x); the loss there is the floor.
best_w = sum(x * y for x, y in zip(sh["x"], sh["y"])) / sum(x * x for x in sh["x"])

dump({
    "shared": {
        "rounds": shared_rounds,
        "afterSkip": shared_rounds[-1],
        "bestW": best_w,
        "minLoss": backprop_shared_round(best_w, cfg)["loss"],
        "startGrad": f"{shared_rounds[0]['w_grad']:.2f}",
        "startBlames": [f"{v:.2f}" for v in shared_rounds[0]["blames"]],
    },
    "startLoss": f"{first['loss']:.2f}",
    "lossRatioPerRound": f"{losses[1] / losses[0]:.2f}",
    "startError": first["w"] * cfg["x"] + first["b"] - cfg["y"],
    "startGrads": {"w": first["w_grad"], "b": first["b_grad"]},
    "lossByRound": losses,
})
