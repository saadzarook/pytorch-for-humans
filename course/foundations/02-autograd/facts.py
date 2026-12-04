"""Derives every number this lesson quotes, plus the evidence its claims need. Prints JSON.

Run by scripts/test_snippets.py, which compares the output with facts.json
(`--update` rewrites it). lesson.mdx imports facts.json, and the notebook build
fills {{facts.*}} placeholders from it, so prose and code can't drift apart.

This script only COMPUTES. Whether the lesson's prose is true is declared as
"claims" in data.json and checked automatically by scripts/test_snippets.py.
"""

import contextlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from lessonkit import check_copies, load_json  # noqa: E402

data = load_json(HERE / "data.json")
NUMBER = r"-?\d+(?:\.\d+)?"


def output(folder: str, name: str) -> str:
    return (HERE / "snippets" / "outputs" / folder / f"{name}.txt").read_text(encoding="utf-8")


def numbers(text: str) -> list[float]:
    return [float(v) for v in re.findall(NUMBER, text)]


def line_starting(text: str, prefix: str) -> str:
    return next(line for line in text.splitlines() if line.startswith(prefix))


# 1. The pizza data: every hard-coded copy vs data.json, and data.json vs lesson 1.
copies = sorted(HERE.glob("snippets/*/*.py")) + [HERE / "notebook.py"]
lesson1 = HERE.parent / "01-gradient-descent"
lesson1_data = load_json(lesson1 / "data.json")

# 2. Both sims' own facts (real torch autograd): the numbers this lesson's code must reproduce.
sim = load_json(ROOT / "site" / "src" / "sims" / "backprop" / "facts.json")
sim_cfg = load_json(ROOT / "site" / "src" / "sims" / "backprop" / "config.json")
shared_start = sim["shared"]["rounds"][0]

# 3. Section 1: the bill for nudging.
nudging_out = output("browser", "01_nudging_cost")
bill = numbers(line_starting(nudging_out, "3 knobs"))

# 4. Section 2: the chain rule by hand.
chain_out = output("browser", "02_chain_rule")

# 5. Section 4: the Value class. Also replay it with the "overwrite instead of add" bug the
#    lesson invites readers to try (`+=` -> `=` inside __mul__).
value_src = (HERE / "snippets" / "browser" / "03_value.py").read_text(encoding="utf-8")
value_out = output("browser", "03_value")
start = value_src.index("    def __mul__")
end = value_src.index("    def __pow__")
buggy_src = value_src[:start] + value_src[start:end].replace("+=", "=") + value_src[end:]
namespace: dict = {}
buggy_stdout = io.StringIO()
with contextlib.redirect_stdout(buggy_stdout):
    exec(compile(buggy_src, "03_value.py (with the overwrite bug)", "exec"), namespace)  # noqa: S102
overwrite_grad = namespace["w"].grad
overwrite_one_neuron_line = buggy_stdout.getvalue().splitlines()[0]

# 6. Section 4: training on Values must print exactly what lesson 1's hand-written loop printed.
train_out = output("browser", "04_train")
lesson1_out = (lesson1 / "snippets" / "outputs" / "browser" / "03_descent.txt").read_text(encoding="utf-8")
train_steps = [line for line in train_out.splitlines() if line.startswith("step")]
w_best, b_best = np.polyfit(np.array(data["delivery"]["x"]), np.array(data["delivery"]["y"]), 1)

# 7. Section 5: PyTorch.
any_model = numbers(output("pytorch", "torch_any_model").replace("slope for", ""))
nudged = numbers("\n".join(line for line in nudging_out.splitlines() if line.startswith("slope for")).replace("slope for", ""))
graph_trail = output("pytorch", "torch_graph").split("\n\n")[0].split()
accumulate = [numbers(line.split("w.grad =")[1])[0] for line in output("pytorch", "torch_accumulate").splitlines()]

# 8. Section 6: every quoted error message must appear in a real run.
error_sources = {
    "backwardTwice": "bug_backward_twice",
    "noGradFn": "bug_no_grad_fn",
    "numpy": "bug_numpy",
    "nonLeaf": "bug_nonleaf_grad",
}
errors_missing = [key for key, name in error_sources.items() if data["errors"][key] not in output("pytorch", name)]
lesson_text = (HERE / "lesson.mdx").read_text(encoding="utf-8")
# The nonLeaf phrase is the warning PyTorch prints; the lesson shows it in the generated output only.
errors_not_quoted = [key for key in ("backwardTwice", "noGradFn", "numpy") if data["errors"][key] not in lesson_text]


def g(v: float) -> str:
    return f"{v:g}"


facts = {
    "sim": {
        "x": g(sim_cfg["x"]),
        "y": g(sim_cfg["y"]),
        "loss": sim["startLoss"],
        "wGrad": g(sim["startGrads"]["w"]),
        "bGrad": g(sim["startGrads"]["b"]),
        "sharedLoss": g(shared_start["loss"]),
        "sharedGrad": g(shared_start["w_grad"]),
        "blames": [g(v) for v in shared_start["blames"]],
        "blame1": g(shared_start["blames"][0]),
        "blame2": g(shared_start["blames"][1]),
        "sharedFloor": f"{sim['shared']['minLoss']:.2f}",
        "sharedBestW": g(sim["shared"]["bestW"]),
        # Raw values, for the claims:
        "lossValue": float(sim["startLoss"]),
        "wGradValue": sim["startGrads"]["w"],
        "bGradValue": sim["startGrads"]["b"],
        "sharedLossValue": shared_start["loss"],
        "sharedGradValue": shared_start["w_grad"],
        "blameValues": shared_start["blames"],
    },
    "nudging": {"knobs": g(bill[0]), "calls": g(bill[1])},
    "overwriteGrad": g(overwrite_grad),
    "bestFit": {"w": f"{w_best:.2f}", "b": f"{b_best:.2f}"},
    "deliveries": str(len(data["delivery"]["x"])),
    # Inputs for the claims declared in data.json (not quoted by the prose):
    "evidence": {
        "dataCopyProblems": check_copies(data["delivery"], copies),
        "deliveryMatchesLesson1": data["delivery"] == lesson1_data["delivery"],
        "nudgingKnobs": bill[0],
        "nudgingCalls": bill[1],
        "chainRule": numbers(line_starting(chain_out, "chain rule:").split(":", 1)[1]),
        "chainNudging": numbers(line_starting(chain_out, "nudging:").split(":", 1)[1]),
        "valueLines": value_out.splitlines(),
        "valueOneNeuron": numbers(line_starting(value_out, "one neuron:")),
        "valueUsedTwice": numbers(line_starting(value_out, "used twice:")),
        "overwriteGradValue": overwrite_grad,
        "overwriteKeepsOneNeuron": overwrite_one_neuron_line == value_out.splitlines()[0],
        "trainStepLines": len(train_steps),
        "trainLinesMissingFromLesson1": [line for line in train_steps if line not in lesson1_out],
        "trainLearnedLine": line_starting(train_out, "Learned:"),
        "torchSameNumbers": output("pytorch", "torch_same_numbers").splitlines(),
        "graphTrail": graph_trail,
        "anyModelMaxDiff": max(abs(a - b) for a, b in zip(any_model, nudged, strict=True)),
        "accumulate": accumulate,
        "errorPhrasesMissing": errors_missing,
        "errorPhrasesNotInLesson": errors_not_quoted,
        "nonLeafGradIsNone": "p.grad = None" in output("pytorch", "bug_nonleaf_grad"),
    },
}
print(json.dumps(facts, indent=2, ensure_ascii=False, sort_keys=True))
