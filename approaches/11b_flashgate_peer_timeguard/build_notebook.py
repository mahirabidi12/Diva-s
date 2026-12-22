"""Attempt 11b: attempt 11 (Flash gate + peer consistency) with a hard wall-clock guard.

Why: attempt 11's hidden rerun hit Kaggle's 9 h limit ("Notebook Timeout"). The matterhorn V1
line it forks has no time guard: every stage receives the start time but none of them stops,
so one slow GPU stage kills the whole run with no output. (wellkilo's 0.755 notebook ran the
pipeline under a 525-minute stop; that guard was lost further down the fork chain.)

add_time_guard() works on any notebook of this line (cell layout of matterhorn3838 V1):
  1. Watchdog thread: from HARD_STOP_MIN after the first cell, every child process of the
     kernel (model workers, ntl-segrun, ATLAS/Kimi/GPT readers) is killed, then any new one
     is killed within 2 s. Each optional stage already catches a failed worker and keeps the
     last validated submission, so a late stage is dropped instead of the whole run.
  2. Optional stages are not started without enough time left (V1 likelihood, Kimi, GPT
     reader, ATLAS), using the notebook's own switches.
  3. If the base ensemble itself fails or is killed, the notebook switches to its built-in
     CPU classifier path, so a valid submission.parquet is always written.
  4. In the 3-row preview the guard tests itself: a sleeping child must be killed.

Usage:
    python build_notebook.py <matterhorn V1 .ipynb> <kozykappa 0.757 .ipynb> notebook.ipynb
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "11_flashgate_peer_consistency"))
import build_notebook as attempt11  # noqa: E402

HARD_STOP_MIN = 495          # Kaggle's limit is 540 min; leaves ~45 min for CPU-only steps and saving.
STAGE_NEEDS_MIN = {          # do not start a stage with less time than this before the hard stop
    "v1": 90, "kimi": 50, "clm": 30, "atlas": 40,
}

GUARD_CELL = f'''# --- Time guard (our addition; see the notebook description) ---------------------------
import os, signal, threading, time
HARD_STOP_MIN = {HARD_STOP_MIN}
HARD_STOP = NOTEBOOK_STARTED + HARD_STOP_MIN * 60
BASE_FAILED = False


def minutes_left():
    return (HARD_STOP - time.monotonic()) / 60


def _children():
    try:
        import psutil
        return psutil.Process().children(recursive=True)
    except Exception:
        return []


def stop_children(reason):
    procs = _children()
    for p in procs:
        try:
            p.send_signal(signal.SIGTERM)
        except Exception:
            pass
    time.sleep(3)
    for p in procs:
        try:
            if p.is_running():
                p.kill()
        except Exception:
            pass
    if procs:
        print(f"[time guard] {{reason}}: stopped {{len(procs)}} worker process(es)", flush=True)
    return len(procs)


def _watchdog():
    while True:
        wait = HARD_STOP - time.monotonic()
        if wait > 0:
            time.sleep(min(wait, 30))
            continue
        stop_children(f"{{HARD_STOP_MIN}} min budget reached")
        time.sleep(2)


def stage_allowed(name, need_min):
    ok = minutes_left() >= need_min
    print(f"[time guard] {{name}}: {{minutes_left():.0f}} min left, needs {{need_min}} -> "
          f"{{'run' if ok else 'SKIP'}}", flush=True)
    return ok


threading.Thread(target=_watchdog, name="ntl-time-guard", daemon=True).start()

if FAST_COMMIT:
    # Self-test on the preview: an overdue child must be stopped.
    import subprocess, psutil
    _probe = subprocess.Popen(["sleep", "120"])
    assert stop_children("self-test") >= 1 and _probe.wait(timeout=10) is not None
    print("[time guard] self-test passed", flush=True)
print(f"[time guard] hard stop at {{HARD_STOP_MIN}} min, {{minutes_left():.0f}} min left", flush=True)
'''


def src(cell):
    return "".join(cell["source"])


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(True)}


def _find(cells, start):
    hits = [i for i, c in enumerate(cells) if src(c).startswith(start)]
    assert len(hits) == 1, (start, hits)
    return hits[0]


def _find_has(cells, needle):
    hits = [i for i, c in enumerate(cells) if needle in src(c)]
    assert len(hits) == 1, (needle, hits)
    return hits[0]


def add_time_guard(cells):
    cells = [copy.deepcopy(c) for c in cells]
    # 1. guard right after the config cell (which defines NOTEBOOK_STARTED and FAST_COMMIT)
    cfg = _find_has(cells, "NOTEBOOK_STARTED = time.monotonic()")
    cells.insert(cfg + 1, code(GUARD_CELL))

    # 2. base ensemble: on failure switch to the notebook's CPU path instead of crashing
    i = _find_has(cells, 'raise RuntimeError(f"Base ensemble returned {status}")')
    body = src(cells[i])
    head = "if not FAST_COMMIT:\n"
    assert body.startswith(head)
    inner = body[len(head):]
    inner = "".join(("    " + l if l.strip() else l) for l in inner.splitlines(True))
    cells[i] = code(head + "    try:\n" + inner.rstrip("\n") + "\n"
                    "    except Exception as _base_error:\n"
                    "        print('[time guard] base ensemble failed, using the CPU classifier:',"
                    " repr(_base_error)[:300], flush=True)\n"
                    "        stop_children('base ensemble failed')\n"
                    "        BASE_FAILED = True\n"
                    "        FAST_COMMIT = True  # every later stage skips; the CPU cell writes the file\n")

    # 3. optional stages only start with enough time left
    gates = [
        ("_s10_s = time.time() - NB_T0", "if not FAST_COMMIT and not stage_allowed('V1 likelihood', {v1}):\n    V1_ENABLED = False\n"),
        ("from kimi_apply import run as run_kimi", "if not FAST_COMMIT and not stage_allowed('Kimi probe', {kimi}):\n    USE_KIMI = False\n"),
        ("_clm_report = _clm_member(", "if not FAST_COMMIT and not stage_allowed('GPT class reader', {clm}):\n    CLM_W = 0\n"),
        ("from duel_apply import run as compare_final_pairs", "if not FAST_COMMIT and not stage_allowed('ATLAS', {atlas}):\n    USE_ATLAS = False\n"),
    ]
    for needle, prefix in gates:
        j = _find_has(cells, needle)
        cells[j] = code(prefix.format(**STAGE_NEEDS_MIN) + src(cells[j]))

    # 4. record the guard in the audit file
    last = _find_has(cells, "variant-proof.json")
    cells[last] = code(src(cells[last]).replace(
        "visible_preview=bool(FAST_COMMIT),",
        "visible_preview=bool(FAST_COMMIT),base_failed=bool(BASE_FAILED),"
        "minutes_left=round(minutes_left(),1),"))
    return cells


def build(base_path, peer_path, out_path):
    attempt11.build(base_path, peer_path, out_path)
    nb = json.load(open(out_path))
    nb["cells"] = add_time_guard(nb["cells"])
    last = _find_has(nb["cells"], "variant-proof.json")
    nb["cells"][last] = code(src(nb["cells"][last]).replace(
        "variant='flashgate-peer'", "variant='flashgate-peer-timeguard'"))
    json.dump(nb, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    build(*sys.argv[1:4])
