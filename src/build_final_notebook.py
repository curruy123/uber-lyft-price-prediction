# Run src/final_analysis.py cell by cell (Colab-export format: top-level """...""" blocks are markdown)
# and save notebooks/final_analysis.ipynb with the real printed output and figures embedded.
# Usage, from the repository root:  DATA_DIR=data OUT_DIR=outputs/final python src/build_final_notebook.py
import base64, contextlib, io, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lines = open(os.path.join(root, "src", "final_analysis.py"), encoding="utf-8").read().splitlines()
if lines and lines[0].startswith("# -*- coding"):
    lines = lines[1:]

cells, buf, mode = [], [], "code"
def flush(kind):
    text = "\n".join(buf).strip("\n")
    if text.strip():
        cells.append((kind, text))
    buf.clear()
for line in lines:
    if mode == "code" and line.startswith('"""'):
        flush("code"); body = line[3:]
        if len(body) >= 3 and body.endswith('"""'):
            buf.append(body[:-3]); flush("markdown")
        else:
            mode = "md"; buf.append(body)
    elif mode == "md" and line.rstrip().endswith('"""'):
        buf.append(line.rstrip()[:-3]); flush("markdown"); mode = "code"
    else:
        buf.append(line)
flush("code" if mode == "code" else "markdown")

def src_lines(text):
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]

ns, nb_cells, log, n = {"__name__": "__main__"}, [], [], 0
for kind, text in cells:
    if kind == "markdown":
        nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": src_lines(text)})
        continue
    n += 1
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(text, f"cell{n}", "exec"), ns)
    outputs = []
    if out.getvalue():
        outputs.append({"output_type": "stream", "name": "stdout", "text": out.getvalue()})
        log.append(out.getvalue())
    for num in plt.get_fignums():
        png = io.BytesIO(); plt.figure(num).savefig(png, format="png", dpi=110, bbox_inches="tight")
        outputs.append({"output_type": "display_data", "metadata": {},
                        "data": {"image/png": base64.b64encode(png.getvalue()).decode()}})
    plt.close("all")
    nb_cells.append({"cell_type": "code", "execution_count": n, "metadata": {}, "source": src_lines(text), "outputs": outputs})

nb = {"nbformat": 4, "nbformat_minor": 5, "cells": nb_cells,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}}
json.dump(nb, open(os.path.join(root, "notebooks", "final_analysis.ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
open(os.path.join(ns["OUT"], "run_log.txt"), "w").write("".join(log))
print(f"cells: {len(nb_cells)} ({n} code)")
