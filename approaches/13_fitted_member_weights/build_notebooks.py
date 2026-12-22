"""Attempt 13: the 0.757 notebook (attempt 10, unchanged code) with re-fitted reader weights.

Evidence (not ours; credited to PiKa919, github.com/PiKa919/kaggle-name-that-llm, findings.md §15-16):
the six LoRA/encoder readers of this pipeline (q14v5, q8v5, ll8v5, n14b, q25_14, deb + two Gaussian
heads) still carry weights that were never fitted. PiKa919 scored every member on 1,500 held-out
Open Pool passages (dense, and natural density at 1.27 passages per prompt), fitted the weights
with log-loss on 2 prompt folds and scored the 3rd:
    natural density 0.6106 -> 0.6448 (+0.034), dense 0.7286 -> 0.7567 (+0.028).
Their shipped vector (v22, rescaled so the total weight is unchanged) is used here. It was never
scored on the LB (their run ran out of RAM for unrelated reasons), so this is a hypothesis.

13a = the fitted vector. 13b = geometric midpoint between the current and the fitted weights
(a half step, in case the pool eval set over-states the shift).
Everything else is attempt 10's code; both carry the time guard from attempt 11b.

Usage: python build_notebooks.py <matterhorn V1 .ipynb> <out dir>
"""
import copy
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "11b_flashgate_peer_timeguard"))
from build_notebook import add_time_guard, src, code  # noqa: E402

CURRENT = {"q14v5": 3.0, "q14v5_gauss": 0.70, "q8v5": 2.0, "q8v5_gauss": 0.44, "ll8v5": 1.0,
           "n14b_clean": 2.5, "q25_14": 1.0, "deb": 1.0}
FITTED = {"q14v5": 3.668, "q14v5_gauss": 0.914, "q8v5": 1.863, "q8v5_gauss": 0.599, "ll8v5": 3.602,
          "n14b_clean": 0.332, "q25_14": 0.246, "deb": 0.344}
HALF = {k: round(math.sqrt(CURRENT[k] * FITTED[k]), 3) for k in CURRENT}


def reweight(cell_text, weights):
    """Rewrite the `w` / `gauss` scalars of each member inside the MODELS list of the base cell."""
    lines = cell_text.split("\n")
    member = None
    seen = set()
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith('"name": "') or s.startswith('{"name": "'):
            member = s.split('"name": "')[1].split('"')[0]
        if member is None:
            continue
        if s.startswith('"w": ') and member in weights:
            lines[i] = line.split('"w": ')[0] + f'"w": {weights[member]},'
            seen.add(member)
        if s.startswith('"gauss": ') and member + "_gauss" in weights:
            lines[i] = line.split('"gauss": ')[0] + f'"gauss": {weights[member + "_gauss"]},'
            seen.add(member + "_gauss")
        if s.startswith('{"name": "deb"') and "deb" in weights:
            lines[i] = line.replace('"w": 1.0}', f'"w": {weights["deb"]}}}')
            seen.add("deb")
    assert seen == set(weights), sorted(set(weights) - seen)
    return "\n".join(lines)


def build(base_path, out_dir):
    base = json.load(open(base_path))
    variants = {"13a": (FITTED, "fitted"), "13b": (HALF, "half-step")}
    for tag, (weights, label) in variants.items():
        nb = copy.deepcopy(base)
        cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        i = next(k for k, c in enumerate(cells) if 'raise RuntimeError(f"Base ensemble returned {status}")' in src(c))
        cells[i] = code(reweight(src(cells[i]), weights))
        cells = add_time_guard(cells)
        last = next(k for k, c in enumerate(cells) if "variant-proof.json" in src(c))
        cells[last] = code(src(cells[last]).replace("variant='support-flashgate'", f"variant='reader-weights-{label}'"))
        md = (f"# Name That LLM — 0.757 line with re-fitted reader weights ({label})\n\n"
              "**Base:** matterhorn3838 *Name THAT LLM V1* (lightningv08's 0.756 line + evereschen's Flash "
              "Morphology Gate), unchanged code. Our team scored it at 0.757.\n\n"
              "**Change:** only the `w` / `gauss` scalars of the six LoRA/encoder readers:\n\n"
              "| member | before | now |\n|---|---:|---:|\n"
              + "".join(f"| {k} | {CURRENT[k]} | {weights[k]} |\n" for k in CURRENT)
              + "\n**Why:** PiKa919 (github.com/PiKa919/kaggle-name-that-llm) fitted these weights "
              "on held-out Open Pool passages with prompt-grouped cross-validation: +0.034 BA at natural "
              "density, +0.028 dense. 13b is a half step towards that vector.\n\n"
              "**Safety:** hard time guard (stop at 495 min, late optional stages skipped, CPU fallback if "
              "the base fails).\n\n"
              "Credits: PiKa919 (weight fit), matterhorn3838, lightningv08, evereschen, kozykappa, wellkilo, "
              "dhruvtibarewal (v5 adapters), nishantdahal, nuridudak, Paysis, nischaydnk, siddhantrajhans and "
              "all input authors.\n")
        nb["cells"] = [{"cell_type": "markdown", "metadata": {}, "source": md.splitlines(True)}] + cells
        d = Path(out_dir) / tag
        d.mkdir(parents=True, exist_ok=True)
        json.dump(nb, open(d / "notebook.ipynb", "w"), indent=1)
        print(tag, label, weights)


if __name__ == "__main__":
    build(*sys.argv[1:3])
