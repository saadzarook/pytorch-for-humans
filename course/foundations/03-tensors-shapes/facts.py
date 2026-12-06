"""Derives every number this lesson quotes, plus the evidence its claims need. Prints JSON.

Run by scripts/test_snippets.py, which compares the output with facts.json
(`--update` rewrites it). lesson.mdx imports facts.json, and the notebook build
fills {{facts.*}} placeholders from it, so prose and code can't drift apart.

This script only COMPUTES. Whether the lesson's prose is true is declared as
"claims" in data.json and checked automatically by scripts/test_snippets.py.
"""

import ast
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from lessonkit import check_copies, load_json  # noqa: E402

data = load_json(HERE / "data.json")
delivery = data["delivery"]


def output(folder: str, name: str) -> str:
    return (HERE / "snippets" / "outputs" / folder / f"{name}.txt").read_text(encoding="utf-8")


def shape_text(shape: list[int]) -> str:
    return f"({shape[0]},)" if len(shape) == 1 else "(" + ", ".join(str(d) for d in shape) + ")"


def strides(shape: list[int]) -> list[int]:
    return [math.prod(shape[i + 1:]) for i in range(len(shape))]


def unravel(position: int, shape: list[int]) -> list[int]:
    out = []
    for jump in strides(shape):
        out.append(position // jump)
        position %= jump
    return out


def literal_table(path: Path, name: str) -> list[list[float]] | None:
    """The 2-D literal assigned to `name` (possibly wrapped in np.array(...) / torch.tensor(...))."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name:
            value = node.value.args[0] if isinstance(node.value, ast.Call) else node.value
            return ast.literal_eval(value)
    return None


# 1. The pizza data: flat copies, the 12 x 2 table copies, and lesson 1's own data.json.
copies = sorted(HERE.glob("snippets/*/*.py")) + [HERE / "notebook.py"]
lesson1 = HERE.parent / "01-gradient-descent"
expected_table = [[x, y] for x, y in zip(delivery["x"], delivery["y"])]
tables = [literal_table(HERE / "snippets" / folder / name, "deliveries")
          for folder, name in (("browser", "01_shapes.py"), ("pytorch", "torch_index.py"))]

# 2. The running example: where memory position 7 sits in each shape.
position = data["example"]["position"]
shapes = data["example"]["shapes"]
indices = [unravel(position, s) for s in shapes]

# 3. The sim's own facts (real torch.reshape).
sim = load_json(ROOT / "site" / "src" / "sims" / "reshape" / "facts.json")
sim_torch_strides = {tuple(c["resolved"]): c["strides"] for c in sim["valid"]}

# 4. Snippet outputs.
shapes_out = output("browser", "01_shapes")
index_math_out = output("browser", "02_index_math")
mini_out = output("browser", "03_mini_tensor")
numpy_index_out = output("browser", "04_indexing")
torch_index_out = output("pytorch", "torch_index")
shares_out = output("pytorch", "torch_shares_memory")
versus_out = output("pytorch", "bug_reshape_vs_transpose")
lesson1_descent = (lesson1 / "snippets" / "outputs" / "browser" / "03_descent.txt").read_text(encoding="utf-8")

mini_strides = [json.loads(m) for m in re.findall(r"with strides (\[[\d, ]+\])", mini_out)]
mini_error = next(line for line in mini_out.splitlines() if line.startswith("ValueError: ")).removeprefix("ValueError: ")


def after_arrow(text: str, label: str) -> str:
    """The value printed after `->` on the line starting with `label` (digits only, so repr style doesn't matter)."""
    line = next(l for l in text.splitlines() if l.startswith(label))
    return " ".join(re.findall(r"-?\d+", line.split("->", 1)[1].split("shape")[0].split("(still")[0]))


index_labels = ["t[1, 3]", "t[1] ", "t[:, 0]", "t[0:2, 1:3]"]

# 5. Section 6: every quoted error message must appear in a real run, and in the lesson.
error_sources = {"shape": "bug_shape", "view": "bug_view", "dtype": "bug_dtype", "index": "bug_index", "scalar": "bug_scalar_backward"}
lesson_text = (HERE / "lesson.mdx").read_text(encoding="utf-8")

facts = {
    "n": str(sim["n"]),
    "position": str(position),
    "example": {
        name: {
            "shape": shape_text(s),
            "index": "[" + ", ".join(str(i) for i in idx) + "]",
            "strides": "[" + ", ".join(str(j) for j in strides(s)) + "]",
        }
        for name, s, idx in zip(data["example"]["names"], shapes, indices)
    },
    "sim": {
        "inferred": shape_text(sim["inferred"]),
        "inferredSize": str(sim["inferred"][1]),
        "badNeeds": str(sim["presets"]["bad"]["product"]),
        "error": sim["badErrorText"],
    },
    "tableLoss": re.search(r"loss \(\) = ([\d.]+)", torch_index_out).group(1),
    "deliveries": str(len(delivery["x"])),
    # Inputs for the claims declared in data.json (not quoted by the prose):
    "evidence": {
        "dataCopyProblems": check_copies(delivery, copies),
        "deliveryMatchesLesson1": delivery == load_json(lesson1 / "data.json")["delivery"],
        "tablesMatch": all(t == expected_table for t in tables),
        "shapesPrinted": re.findall(r"shape (\(.*?\))", shapes_out),
        "indices": indices,
        "indexMathSays7": index_math_out.count(f"is {position} "),
        "miniTensorSays7": mini_out.split("after t.data")[0].count(f"= {position}"),
        "miniStrides": mini_strides,
        "torchStrides": [sim_torch_strides[tuple(s)] for s in shapes],
        "miniErrorMatchesTorch": mini_error == sim["badErrorText"],
        "miniSharedLine": next(line for line in mini_out.splitlines() if line.startswith("after t.data")),
        "numpyIndexValues": [after_arrow(numpy_index_out, label) for label in index_labels],
        "torchIndexValues": [after_arrow(torch_index_out, label) for label in index_labels],
        "tableLoss": re.search(r"loss \(\) = ([\d.]+)", torch_index_out).group(1),
        "lesson1FinalLoss": re.findall(r"loss\s+([\d.]+)", lesson1_descent)[-1],
        "sharesMemory": [int(v) for v in re.findall(r"(-?\d+)$", shares_out, flags=re.M)],
        "simErrorIsLessonError": sim["badErrorText"] == data["errors"]["shape"],
        "reshapeVsTranspose": [json.loads(m) for m in re.findall(r": (\[\[.*?\]\])", versus_out)],
        "errorPhrasesMissing": [k for k, name in error_sources.items() if data["errors"][k] not in output("pytorch", name)],
        "errorPhrasesNotInLesson": [k for k in error_sources if data["errors"][k] not in lesson_text],
    },
}
print(json.dumps(facts, indent=2, ensure_ascii=False, sort_keys=True))
