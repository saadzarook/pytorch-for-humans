"""Derives every number this lesson quotes, plus the evidence its claims need. Prints JSON.

Run by scripts/test_snippets.py, which compares the output with facts.json
(`--update` rewrites it). lesson.mdx imports facts.json, and the notebook build
fills {{facts.*}} placeholders from it, so prose and code can't drift apart.

This script only COMPUTES. Whether the lesson's prose is true is declared as
"claims" in data.json and checked automatically by scripts/test_snippets.py.
"""

import ast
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
from lessonkit import load_json  # noqa: E402

data = load_json(HERE / "data.json")
week = data["week"]
NUMBER = r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?"


def output(folder: str, name: str) -> str:
    return (HERE / "snippets" / "outputs" / folder / f"{name}.txt").read_text(encoding="utf-8")


def numbers(text: str) -> list[float]:
    return [float(v) for v in re.findall(NUMBER, text)]


def line(text: str, prefix: str) -> str:
    return next(l for l in text.splitlines() if l.startswith(prefix))


def literal(path: Path, name: str):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name:
            # The first list literal inside the value: np.array([...]) or torch.tensor([...]).reshape(-1, 1).
            lists = [n for n in ast.walk(node.value) if isinstance(n, ast.List)]
            try:
                return ast.literal_eval(lists[0]) if lists else None
            except ValueError:
                return None
    return None


# 1. Data copies: every snippet that defines `deliveries` / `minutes` must match data.json.
rows = [[float(m), float(p)] for m, p in zip(week["metres"], week["pizzas"])]
copy_problems = []
for path in sorted(HERE.glob("snippets/*/*.py")):
    found_rows, found_minutes = literal(path, "deliveries"), literal(path, "minutes")
    if found_rows is not None and found_rows != rows:
        copy_problems.append(f"{path.name}: `deliveries` differs from data.json")
    if found_minutes is not None and found_minutes != week["minutes"]:
        copy_problems.append(f"{path.name}: `minutes` differs from data.json")
lesson1 = HERE.parent / "01-gradient-descent"
lesson1_facts = load_json(lesson1 / "facts.json")

# 2. The exact least-squares answer for this week's deliveries.
X = np.array(rows)
y = np.array(week["minutes"])
table = np.column_stack([X, np.ones(len(y))])
per_metre, per_pizza, base = np.linalg.lstsq(table, y, rcond=None)[0]
exact_loss = float(np.mean((table @ np.array([per_metre, per_pizza, base]) - y) ** 2))
exact_line = f"{base:.2f} min + {per_metre * 1000:.2f} min per km + {per_pizza:.2f} min per pizza"
new = data["newDelivery"]
exact_prediction = float(per_metre * new["metres"] + per_pizza * new["pizzas"] + base)
# Gradient descent on the raw table diverges once lr * (largest curvature) > 2.
max_safe_lr = 2 / np.linalg.eigvalsh(2 * table.T @ table / len(y))[-1]

# 3. Lesson 1's valley, before and after rescaling the distances (the two contour sims).
km = np.array(data["delivery"]["x"])
minutes1 = np.array(data["delivery"]["y"])
scaled_x = (km - km.mean()) / km.std()


def curvature_ratio(x: np.ndarray) -> float:
    lo, hi = np.linalg.eigvalsh(2 * np.array([[np.mean(x**2), np.mean(x)], [np.mean(x), 1.0]]))
    return hi / lo


def max_lr(x: np.ndarray) -> float:
    return 2 / np.linalg.eigvalsh(2 * np.array([[np.mean(x**2), np.mean(x)], [np.mean(x), 1.0]]))[-1]


cfg = data["scaledContour"]


def run(lr: float) -> tuple[str, int]:
    """Replay a contour-sim preset exactly as the sim does (site/src/sims/contour/math.ts)."""
    w, b = float(cfg["start"]["w"]), float(cfg["start"]["b"])
    for step in range(1, cfg["maxSteps"] + 1):
        e = w * scaled_x + b - minutes1
        nw, nb = w - lr * np.mean(2 * e * scaled_x), b - lr * np.mean(2 * e)
        loss = np.mean((nw * scaled_x + nb - minutes1) ** 2)
        if not np.isfinite(loss) or loss > 1e8:
            return "exploded", step
        if np.hypot(nw - w, nb - b) < 1e-4:
            return "converged", step
        w, b = nw, nb
    return "gave up", cfg["maxSteps"]


outcomes = {p["id"]: run(p["lr"]) for p in cfg["presets"]}
w_scaled_best, b_scaled_best = np.polyfit(scaled_x, minutes1, 1)

# 4. The squares sim's own facts (real torch).
squares = load_json(ROOT / "site" / "src" / "sims" / "squares" / "facts.json")

# 5. Snippet outputs.
explode = output("browser", "02_explodes")
crawl = output("browser", "03_crawls")
scaled_out = output("browser", "04_scaled")
train = output("pytorch", "torch_train")
predict = output("pytorch", "torch_predict")
unscaled = output("pytorch", "bug_unscaled")
target = output("pytorch", "bug_target_shape")
forgot = output("pytorch", "bug_predict_unscaled")
crawl_src = (HERE / "snippets" / "browser" / "03_crawls.py").read_text(encoding="utf-8")

error_sources = {"dtype": "bug_dtype", "targetSize": "bug_target_shape"}
lesson_text = (HERE / "lesson.mdx").read_text(encoding="utf-8")
# Run the challenge's reference solution (one namespace, output discarded) to get its prediction.
challenge_ns: dict = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile((HERE / "snippets" / "browser" / "challenge_solution.py").read_text(encoding="utf-8"), "challenge_solution.py", "exec"), challenge_ns)  # noqa: S102

# "loss: A at the start, B after 10 steps, C after N" -> [A, B, 10, C, N]
crawl_losses = numbers(line(crawl, "loss:"))
scaled_losses = numbers(line(scaled_out, "loss:"))
explode_losses = [numbers(l)[1] for l in explode.splitlines()]

facts = {
    "deliveries": str(len(y)),
    "exact": {"base": f"{base:.2f}", "perKm": f"{per_metre * 1000:.2f}", "perPizza": f"{per_pizza:.2f}", "loss": f"{exact_loss:.2f}"},
    "exactLine": exact_line,
    "exactLossValue": exact_loss,
    "exactPredictionValue": exact_prediction,
    "prediction": f"{exact_prediction:.1f}",
    "maxSafeLr": f"{max_safe_lr:.7f}",
    "maxSafeLrValue": float(max_safe_lr),
    "explode": {"steps": str(len(explode_losses) - 1), "digits": str(int(np.log10(explode_losses[-1])) + 1)},
    "crawl": {"steps": "5000", "after10": f"{crawl_losses[1]:.2f}", "final": f"{crawl_losses[3]:.2f}"},
    "scaledLoss": {"after10": f"{scaled_losses[1]:.2f}", "final": f"{scaled_losses[3]:.2f}"},
    "torchFinalLoss": f"{numbers(line(train, 'final'))[0]:.3f}",
    "unscaledPrediction": f"{numbers(line(forgot, 'forgot to scale'))[0]:,.0f}",
    "meanMinutes": f"{y.mean():.2f}",
    "valley": {"before": f"{curvature_ratio(km):.0f}", "after": f"{curvature_ratio(scaled_x):.0f}", "maxLrBefore": f"{max_lr(km):.3f}", "maxLrAfter": f"{max_lr(scaled_x):g}"},
    "lesson1Ratio": lesson1_facts["valley"]["ratio"],
    "scaled": {
        "x": [float(v) for v in scaled_x],
        "mean": f"{km.mean():.2f}",
        "spread": f"{km.std():.2f}",
        "bestW": f"{w_scaled_best:.2f}",
        "bestB": f"{b_scaled_best:.2f}",
    },
    "presetSteps": {pid: str(steps) for pid, (_, steps) in outcomes.items()},
    "presetOutcomes": {pid: f"{kind} after {steps} steps" for pid, (kind, steps) in outcomes.items()},
    "presets": {p["id"]: f"{p['lr']:g}" for p in cfg["presets"]},
    "lesson1": {"goodSteps": lesson1_facts["presetSteps"]["good"], "goodLr": lesson1_facts["presets"]["good"], "maxLr": lesson1_facts["valley"]["maxLr"]},
    "squares": {
        "share": squares["presets"]["middle"]["largestSharePercent"],
        "normalW": squares["presets"]["normal"]["bestText"]["w"],
        "farW": squares["presets"]["far"]["bestText"]["w"],
    },
    # Inputs for the claims declared in data.json (not quoted by the prose):
    "evidence": {
        "dataCopyProblems": copy_problems,
        "metresAreLesson1Km": [m / 1000 for m in week["metres"]] == data["delivery"]["x"] and data["delivery"] == load_json(lesson1 / "data.json")["delivery"],
        "explodeLosses": explode_losses,
        "torchUnscaledEndsInf": unscaled.strip().splitlines()[-1].endswith("inf"),
        "crawlLr": float(re.search(r"lr=([\d.]+)", crawl_src).group(1)),
        "crawlPizzaKnob": abs(numbers(line(crawl, "knob for pizzas"))[0]),
        "crawlBias": abs(numbers(line(crawl, "bias"))[0]),
        "crawlFinalLoss": crawl_losses[3],
        "scaledLearnedLine": line(scaled_out, "Learned:"),
        "scaledExactLine": line(scaled_out, "Exact:"),
        "torchLearnedLine": line(predict, "Learned:"),
        "torchFinalLoss": numbers(line(train, "final"))[0],
        "torchShapesLine": line(train, "weight"),
        "torchPrediction": numbers(line(predict, "prediction has shape"))[-1],
        "challengePrediction": float(challenge_ns["predicted"]),
        "unscaledPrediction": numbers(line(forgot, "forgot to scale"))[0],
        "targetBugWeights": numbers(line(target, "after training").split("[")[1].split("]")[0]),
        "targetBugPrediction": numbers(line(target, "after training"))[-1],
        "meanMinutes": float(y.mean()),
        "ratioAfterValue": float(curvature_ratio(scaled_x)),
        "maxLrAfterValue": float(max_lr(scaled_x)),
        "contourKind": {pid: kind for pid, (kind, _) in outcomes.items()},
        "contourSteps": {pid: steps for pid, (_, steps) in outcomes.items()},
        "lesson1GoodSteps": int(lesson1_facts["presetSteps"]["good"]),
        "errorPhrasesMissing": [k for k, name in error_sources.items() if data["errors"][k] not in output("pytorch", name)],
        "errorPhrasesNotInLesson": [k for k in error_sources if data["errors"][k] not in lesson_text],
    },
}
print(json.dumps(facts, indent=2, ensure_ascii=False, sort_keys=True))
