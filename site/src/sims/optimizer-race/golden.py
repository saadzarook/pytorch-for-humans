"""Reference optimizer runs from real torch.optim -> golden.json (checked by optimizer-race.test.ts).

`states[i]` is the optimizer's full state before update i+1 (position, plus the
momentum buffer or Adam's moments), so the test can check every single update in
isolation as well as the whole path.

A run that diverges is chaotic: last-bit differences between maths libraries grow
about 10x per step, so the same torch code gives visibly different numbers on
Windows and Linux a few steps before it blows up. Those runs are therefore stored
only up to CHAOS_MARGIN steps before the divergence step. The divergence step itself
(in "outcomes") is the same everywhere, and is what the learner sees.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from simref import OPT_NAMES, config, dump, race, race_states  # noqa: E402

cfg = config("optimizer-race")
steps = cfg["golden"]["steps"]
CHAOS_MARGIN = 5  # optimizer-race.test.ts compares diverging paths up to the same point

outcomes = {str(lr): race(lr, cfg) for lr in cfg["golden"]["lrs"]}


def states(name: str, lr: float) -> list[dict]:
    diverged = outcomes[str(lr)][name]["diverged"]
    kept = steps if diverged is None else min(steps, diverged - CHAOS_MARGIN)
    return race_states(name, lr, kept, cfg)


dump({
    "start": cfg["start"],
    "runs": {str(lr): {name: states(name, lr) for name in OPT_NAMES} for lr in cfg["golden"]["lrs"]},
    "outcomes": outcomes,
})
