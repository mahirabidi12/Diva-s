"""Apply a single optional vote only after its IDs, labels and scope are verified."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd

import kimi_plan as plan


def apply_vote(path, frame, labels, scores, locked, previous, reference):
    """Check both the request and reply. A changed row must be in the planned queue."""
    q, paired = plan.candidates(scores, labels, previous, locked, reference)
    with np.load(path, allow_pickle=False) as z:
        idx = z["rows"]
        if (
            idx.dtype.kind not in "iu"
            or idx.ndim != 1
            or len(idx) == 0
            or np.any(idx < 0)
            or np.any(idx >= len(frame))
            or z["ids"].tolist() != frame.id.iloc[idx].tolist()
            or z["labels"].tolist() != list(labels)
            or not np.isin(idx, q).all()
        ):
            raise ValueError("Kimi row or label alignment failed")
        compare = z["contrast"]
        if compare.dtype != bool or compare.shape != (len(idx),) or np.any(compare & ~paired[idx]):
            raise ValueError("Unmatched Kimi contrast")
        pred = plan.update(
            frame, labels, scores, previous, locked, idx, z["probe"], z["shift"], compare
        )
        hint = (tuple(frame.id), tuple(labels), previous.copy(), idx.copy(), z["probe"].copy())
    changed = pred != previous
    if np.any(changed & locked):
        raise ValueError("A protected decision was changed")
    return pred, dict(read=len(idx), paired=int(compare.sum()), changed=int(changed.sum())), hint


def run(
    test,
    output,
    labels,
    base,
    refined,
    posterior,
    started,
    validate,
    root=Path("/kaggle/input"),
    scratch=Path("/kaggle/temp"),
):
    """Replace the file only after checking the complete vote."""
    plan.PAIR_HINT = None
    report = {"status": "skipped"}
    start = time.monotonic()
    try:
        plan.verify_inputs(root)
        frame = pd.read_csv(test, dtype={"id": str})
        frame["text"] = frame.text.fillna("").astype(str)
        baseline = validate(output)
        if baseline.id.tolist() != frame.id.tolist():
            raise ValueError("Test order changed")
        current = np.array([labels.index(n) for n in baseline.model])
        scores, locked = plan.decision_scores(refined, base, labels, posterior)
        cache = scratch / "v1-work/kimi_reference.npz"
        ref = plan.load_reference(cache, frame)
        queue, _ = plan.candidates(scores, labels, current, locked, ref)
        if len(queue) < 24:
            raise ValueError("Too few close calls for a Kimi pass")
        with TemporaryDirectory(dir=scratch, prefix="kimi-") as wd:
            tmp = Path(wd)
            source = tmp / "plan.npz"
            result = tmp / "result.npz"
            np.savez(
                source,
                ids=frame.id.to_numpy(dtype=str),
                labels=np.asarray(labels, dtype=str),
                scores=scores,
                current=current,
                locked=locked,
            )
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).with_name("kimi_worker.py")),
                "--test",
                str(test),
                "--request",
                str(source),
                "--reference",
                str(cache),
                "--output",
                str(result),
                "--root",
                str(root),
            ]
            subprocess.run(
                cmd,
                check=True,
                env=dict(
                    os.environ,
                    OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    TOKENIZERS_PARALLELISM="false",
                ),
            )
            chosen, counts, hint = apply_vote(result, frame, labels, scores, locked, current, ref)
            candidate = baseline.copy()
            candidate["model"] = np.asarray(labels)[chosen]
            file = Path(output).with_name(".kimi_candidate.parquet")
            try:
                candidate.to_parquet(file, index=False)
                verified = validate(file)
                if (
                    verified.model.tolist() != candidate.model.tolist()
                    or verified.id.tolist() != frame.id.tolist()
                ):
                    raise ValueError("Kimi candidate changed on readback")
                os.replace(file, output)
            finally:
                file.unlink(missing_ok=True)
            plan.PAIR_HINT = hint
            report.update(status="applied", **counts)
    except Exception as exc:
        report["reason"] = repr(exc)[:260]
    report["seconds"] = round(time.monotonic() - start, 1)
    print("Kimi", report, flush=True)
    return report
