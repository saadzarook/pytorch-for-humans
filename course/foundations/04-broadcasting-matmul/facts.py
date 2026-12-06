"""Derives every number this lesson quotes, plus the evidence its claims need. Prints JSON.

Run by scripts/test_snippets.py, which compares the output with facts.json
(`--update` rewrites it). lesson.mdx imports facts.json, and the notebook build
fills {{facts.*}} placeholders from it, so prose and code can't drift apart.

This script only COMPUTES. Whether the lesson's prose is true is declared as
"claims" in data.json and checked automatically by scripts/test_snippets.py.
"""

import ast
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from lessonkit import check_copies, load_json  # noqa: E402

data = load_json(HERE / "data.json")
delivery, menu = data["delivery"], data["menu"]
NUMBER = r"-?\d+(?:\.\d+)?"


def output(folder: str, name: str) -> str:
    return (HERE / "snippets" / "outputs" / folder / f"{name}.txt").read_text(encoding="utf-8")


def numbers(text: str) -> list[float]:
    return [float(v) for v in re.findall(NUMBER, text)]


def line(text: str, prefix: str) -> str:
    return next(l for l in text.splitlines() if l.startswith(prefix))


def literal(path: Path, name: str):
    """The literal assigned to `name` (possibly wrapped in np.array(...) / torch.tensor(...))."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name:
            value = node.value.args[0] if isinstance(node.value, ast.Call) and node.value.args else node.value
            try:
                return ast.literal_eval(value)
            except ValueError:
                return None
    return None


def shape_text(shape: list[int]) -> str:
    return f"({shape[0]},)" if len(shape) == 1 else "(" + ", ".join(str(d) for d in shape) + ")"


# 1. Data copies: the pizza lists, and the menu (orders / prices / fee) wherever a snippet defines them.
snippets = sorted(HERE.glob("snippets/*/*.py"))
lesson1 = HERE.parent / "01-gradient-descent"
menu_problems = []
for path in snippets:
    for name, expected in (("orders", menu["orders"]), ("prices", menu["prices"]), ("fee", menu["fee"])):
        found = literal(path, name)
        if found is not None and found != expected:
            menu_problems.append(f"{path.name}: `{name}` differs from data.json")
totals_by_hand = [sum(c * p for c, p in zip(row, menu["prices"])) for row in menu["orders"]]

# 2. The sims' own facts (real torch).
bc = load_json(ROOT / "site" / "src" / "sims" / "broadcast" / "facts.json")
mm = load_json(ROOT / "site" / "src" / "sims" / "matmul" / "facts.json")
bc_cfg = load_json(ROOT / "site" / "src" / "sims" / "broadcast" / "config.json")

# 3. Snippet outputs.
one_line = output("browser", "01_one_line")
rule = output("browser", "02_rule")
menu_out = output("browser", "03_menu")
loops = output("browser", "04_matmul_loops")
bill = output("browser", "05_bill")
torch_mm = output("pytorch", "torch_matmul")
pizza = output("pytorch", "torch_pizza")
linear = output("pytorch", "torch_linear")
scaled = output("pytorch", "torch_standardise")
silent = output("pytorch", "bug_silent_loss")
keepdim = output("pytorch", "bug_keepdim")
star = output("pytorch", "bug_star_vs_at")
lesson1_descent = (lesson1 / "snippets" / "outputs" / "browser" / "03_descent.txt").read_text(encoding="utf-8")

# Our rule vs NumPy, line by line: "(2, 3)  with (3,)   -> (2, 3)   NumPy says: (2, 3)".
rule_rows = [re.match(r"(.*?) with (.*?) -> (.*?)\s+NumPy says: (.*)", l).groups() for l in rule.splitlines()]
rule_disagreements = [r[:2] for r in rule_rows if (r[2].startswith("no")) != (r[3] == "refused") or (not r[2].startswith("no") and r[2] != r[3])]
sim_shapes = [shape_text(bc["presets"][p["id"]]["shape"]) if bc["presets"][p["id"]]["ok"] else "refused" for p in bc_cfg["presets"]]

loop_result = json.loads(line(loops, "three loops:").split(":", 1)[1])
at_result = json.loads(line(loops, "NumPy's @:").split(":", 1)[1])
torch_at = [v for row in json.loads(re.search(r"a @ b\s+(\[\[.*?\]\])", torch_mm).group(1)) for v in row]

error_sources = {"matmul": "bug_matmul_shapes", "broadcast": "bug_broadcast_shapes"}
lesson_text = (HERE / "lesson.mdx").read_text(encoding="utf-8")
wrong_loss, right_loss = numbers(line(silent, "wrong loss"))[0], numbers(line(silent, "right loss"))[0]

facts = {
    "deliveries": str(len(delivery["x"])),
    "customers": str(len(menu["orders"])),
    "items": str(len(menu["prices"])),
    "totals": ", ".join(f"{t:g}" for t in totals_by_hand),
    "pizzaLoss": f"{numbers(line(pizza, 'loss:'))[0]:.3f}",
    "silent": {"numbers": str(int(numbers(line(silent, 'diff has shape'))[2])), "wrong": f"{wrong_loss:.3f}", "right": f"{right_loss:.3f}"},
    "sim": {
        "trapCount": bc["trapGot"]["count"],
        "trapCountText": str(bc["trapGot"]["count"]),
        "trapWrongMean": bc["trapGot"]["meanSquare"],
        "trapRightMean": bc["trapIntended"]["meanSquare"],
        "matmulBasic": mm["presets"]["basic"]["values"],
        "firstCell": f"{mm['presets']['basic']['values'][0]:g}",
        "pizzaDeliveries": str(mm["pizzaDeliveries"]),
    },
    # Inputs for the claims declared in data.json (not quoted by the prose):
    "evidence": {
        "dataCopyProblems": check_copies(delivery, snippets + [HERE / "notebook.py"]),
        "deliveryMatchesLesson1": delivery == load_json(lesson1 / "data.json")["delivery"],
        "menuCopyProblems": menu_problems,
        "oneLineSameAsLoop": "same answers as the loop? True" in one_line,
        "rulePairs": len(rule_rows),
        "ruleDisagreements": rule_disagreements,
        "ruleShapes": [r[3] for r in rule_rows],
        "simPresetShapes": sim_shapes,
        "totalsBroadcast": numbers(line(menu_out, "each customer's total:")),
        "totalsMatmul": numbers(line(bill, "totals:")),
        "totalsByHand": totals_by_hand,
        "loopsEqualAt": loop_result == at_result,
        "loopResult": [float(v) for row in loop_result for v in row],
        "torchMatmul": torch_at,
        "numpyLineSame": "same as w * distance + b? True" in bill,
        "torchLineSame": "same as w * distance + b? True" in pizza,
        "pizzaLoss": f"{numbers(line(pizza, 'loss:'))[0]:.3f}",
        "lesson1FinalLoss": re.findall(r"loss\s+([\d.]+)", lesson1_descent)[-1],
        "linearSame": "x @ W.T + b? True" in linear,
        "linearWeightShape": re.search(r"weight (\(.*?\))", linear).group(1),
        "scaledMeans": numbers(line(scaled, "column means after:")),
        "scaledSpreads": numbers(line(scaled, "column spreads after:")),
        "silentNumbers": int(numbers(line(silent, "diff has shape"))[2]),
        "wrongLoss": wrong_loss,
        "rightLoss": right_loss,
        "keepdimWrong": numbers(line(keepdim, "without keepdim")),
        "keepdimRight": numbers(line(keepdim, "with keepdim")),
        "starVsAt": re.findall(r"\[\[.*?\]\]", star),
        "errorPhrasesMissing": [k for k, name in error_sources.items() if data["errors"][k] not in output("pytorch", name)],
        "errorPhrasesNotInLesson": [k for k in error_sources if data["errors"][k] not in lesson_text],
        "simMatmulErrorIsLessonError": mm["badErrorText"] == data["errors"]["matmul"],
    },
}
print(json.dumps(facts, indent=2, ensure_ascii=False, sort_keys=True))
