"""Rebuild attempt 11 from the two public notebooks it combines.

    kaggle kernels pull matterhorn3838/name-that-llm-v1 -p pub/m -m
    kaggle kernels pull kozykappa/lb-0-757-ntl-probe-calibration-family-atlas -p pub/k -m
    python build_notebook.py pub/m/name-that-llm-v1.ipynb pub/k/lb-0-757-ntl-probe-calibration-family-atlas.ipynb notebook.ipynb

Base: matterhorn3838 V1 (lightningv08 0.756 line + evereschen Flash Morphology Gate).
Ported from kozykappa 0.757: the infer.py that saves both prompt groupings, and the
peer-consistency cell. Our change: the peer step runs after the Flash gate and may not
touch (or lean on) any row the gate moved.
"""
import copy
import json
import sys


def src(cell):
    return "".join(cell["source"])


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(True)}


def build(base_path, peer_path, out_path):
    base = json.load(open(base_path))
    peer_nb = json.load(open(peer_path))
    bc = [c for c in base["cells"] if c["cell_type"] == "code"]
    pc = [c for c in peer_nb["cells"] if c["cell_type"] == "code"]

    # infer.py: identical except that kozykappa's version also saves the prompt groups.
    assert src(bc[11]).startswith("%%writefile infer.py") and src(pc[11]).startswith("%%writefile infer.py")
    cells = [copy.deepcopy(c) for c in bc]
    cells[11] = copy.deepcopy(pc[11])

    # Flash gate: remember which rows it moved.
    gate = src(bc[43])
    assert "_FLASH_PAIR_ARCHIVE" in gate
    head = "if not FAST_COMMIT:\n    import numpy as np,pandas as pd,os\n"
    diff = "    _diff=_answer!=_prior\n"
    assert gate.count(head) == 1 and gate.count(diff) == 1
    gate = gate.replace(head, "_flash_moved=None\n" + head).replace(diff, diff + "    _flash_moved=_diff.copy()\n")
    cells[43] = code(gate)

    # Peer consistency, after the gate, never touching gate-moved rows.
    peer = next(src(c) for c in pc if src(c).startswith("# Revisit residual duplicates"))
    stable = "        stable &= current == refined_lp.argmax(1)\n"
    assert peer.count(stable) == 1
    peer = peer.replace(stable, stable +
                        "        # Never revisit a row the Flash gate moved, nor use one as the confident peer.\n"
                        "        if _flash_moved is not None:\n"
                        "            stable &= ~_flash_moved\n")
    cells.insert(44, code(peer))

    last = src(cells[-1])
    assert "variant='support-flashgate'" in last
    cells[-1] = code(last.replace("variant='support-flashgate'", "variant='flashgate-peer'"))
    for c in cells:
        c["outputs"], c["execution_count"] = [], None
    base["cells"] = cells
    json.dump(base, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    build(*sys.argv[1:4])
