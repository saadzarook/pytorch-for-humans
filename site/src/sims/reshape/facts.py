"""Facts the reshape narration relies on, computed with torch.reshape -> facts.json.

This script only COMPUTES. The claims are declared in config.json and checked by
scripts/test_snippets.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from simref import config, dump, reshape_case  # noqa: E402

cfg = config("reshape")
n = cfg["n"]
presets = {p["id"]: reshape_case(p["shape"], n) for p in cfg["presets"]}
cases = list(presets.values()) + [reshape_case(shape, n) for shape in cfg["extraCases"]]
bad = presets["bad"]["requested"]

dump({
    "n": n,
    "base": list(range(n)),
    "presets": presets,
    "valid": [c for c in cases if c["ok"]],
    "invalid": [c for c in cases if not c["ok"]],
    "inferred": presets["infer"].get("resolved"),
    "badErrorText": f"shape '[{', '.join(str(d) for d in bad)}]' is invalid for input of size {n}",
})
