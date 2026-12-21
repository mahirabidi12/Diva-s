"""An optional final comparison. Require both workers and preserve the validated file on failure."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import atlas_rules as rules
import kimi_plan
import numpy as np
import pandas as pd

MAX_POSITIONS = 500_000


def folders(root):
    """Find only the two expected public mounts."""
    slug = "ntl-atlas-bundle"
    adapter = next(
        p for p in (root / "datasets/harshitakumari256" / slug, root / slug) if (p / "atlas_config.json").is_file()
    )
    for name, expected in (
        ("atlas_config.json", "7fc2a48025875946756bac4936221ea05440b6a107b445db94a4540412f43adc"),
        ("oof_all.parquet", "59088858785c577abc4d8f4f0a007cc3576521ccb9bfd41c22797e6373236798"),
    ):
        if hashlib.sha256((adapter / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unrecognized ATLAS asset {name}")
    if (adapter / "atlas_trainable.safetensors").stat().st_size != 518202304:
        raise ValueError("Missing full adapter")
    backbone = root / "models/qwen-lm/qwen-3/transformers/4b-base/1"
    if not (backbone / "tokenizer.json").is_file():
        backbone = root / "qwen-3/transformers/4b-base/1"
    if not (backbone / "tokenizer.json").is_file():
        raise FileNotFoundError(backbone)
    return backbone, adapter


def sizes(tokenizer, frame):
    raw = tokenizer.encode_batch(frame.text.tolist(), add_special_tokens=False)
    return np.array([min(len(obj.ids) + 1, 384) for obj in raw], dtype=np.int64)


def partition(lengths):
    """Give the next longest pair to the device with fewer positions so far."""
    totals = [0, 0]
    groups = [[], []]
    for i in np.argsort(-lengths, kind="stable"):
        device = int(totals[0] > totals[1])
        groups[device].append(int(i))
        totals[device] += 2 * (int(lengths[i]) + 8)
    return [np.asarray(block, dtype=np.int64) for block in groups]


def collect(path, requested):
    with np.load(path, allow_pickle=False) as result:
        for tag, column in (
            ("ids", "id"),
            ("a", "first_label"),
            ("b", "second_label"),
            ("n", "n_tokens"),
        ):
            if result[tag].tolist() != requested[column].tolist():
                raise ValueError(f"Unexpected ATLAS reply for {column}")
        values = result["values"]
        if (
            values.shape != (len(requested), 2)
            or values.dtype.kind != "f"
            or not np.isfinite(values).all()
            or values.max() > 1e-4
        ):
            raise ValueError("Expected two finite mean log probabilities per passage")
        return values


def run_both(request, base, adapter, scratch):
    groups = partition(request.n_tokens.to_numpy())
    scores = np.full((len(request), 2), np.nan)
    with TemporaryDirectory(dir=scratch, prefix="pairs-") as folder:
        workers = []
        try:
            for device, rows in enumerate(groups):
                src = Path(folder) / f"rows_{device}.parquet"
                dst = Path(folder) / f"part_{device}.npz"
                request.iloc[rows].to_parquet(src, index=False)
                cmd = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).with_name("duel_worker.py")),
                    "--base",
                    str(base),
                    "--adapter",
                    str(adapter),
                    "--request",
                    str(src),
                    "--output",
                    str(dst),
                    "--device",
                    str(device),
                ]
                process = subprocess.Popen(
                    cmd,
                    env={
                        **os.environ,
                        "OMP_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                    },
                )
                workers.append((process, dst, rows))
            for process, dst, rows in workers:
                if process.wait() != 0:
                    raise RuntimeError("ATLAS worker failed")
                scores[rows] = collect(dst, request.iloc[rows])
        finally:
            for process, _, _ in workers:
                process.wait()
    return scores


PAIR_FUSION = True

def fuse_pair(frame, labels, logits, current, locked, keep_kimi):
    hint = getattr(kimi_plan, "PAIR_HINT", None)
    if not PAIR_FUSION or not keep_kimi or hint is None or kimi_plan.PROBE_WEIGHT == 0:
        return logits
    ids, names, previous, rows, probe = hint
    if ids != tuple(frame.id) or names != tuple(labels):
        return logits
    merged = logits.copy()
    ranks = np.argsort(-logits[rows], axis=1, kind="stable")[:, :2]
    for r, i in enumerate(rows):
        a, b = ranks[r]
        if locked[i] or previous[i] != a or current[i] not in (a,b):
            continue
        if any(labels[j].startswith(("kimi-", "gpt-", "glm-")) for j in (a,b)):
            continue
        margin = logits[i,a] - logits[i,b] + kimi_plan.PROBE_WEIGHT * (
            float(probe[r,a]) - float(probe[r,b]))
        if not np.isfinite(margin) or abs(margin) < 1e-7:
            continue
        if current[i] != (a if margin > 0 else b):
            continue
        # Keep third place below both candidates, including after a reversal.
        merged[i,current[i]] = logits[i,b] + abs(margin)
        merged[i,b if margin > 0 else a] = logits[i,b]
    return merged


def propose(frame, baseline, labels, logits, locked, moments, tokenizer, keep_kimi, read, captured):
    current = np.array([labels.index(x) for x in baseline.model])
    logits = fuse_pair(frame, labels, logits, current, locked, keep_kimi)
    rows, pairs, gap = rules.request(frame, logits, current, locked, labels, keep_kimi)
    if len(rows) < 48:
        raise ValueError("Too few close pairs")
    lengths = sizes(tokenizer, frame.iloc[rows])
    cumulative = np.cumsum(2 * (lengths + 8))
    n = int((cumulative <= MAX_POSITIONS).sum())
    rows, pairs, gap, lengths = rows[:n], pairs[:n], gap[:n], lengths[:n]
    if n < 48:
        raise ValueError("Too few pairs fit")
    request = frame.iloc[rows][["id", "text"]].copy().reset_index(drop=True)
    request["first_label"] = np.asarray(labels)[pairs[:, 0]]
    request["second_label"] = np.asarray(labels)[pairs[:, 1]]
    request["n_tokens"] = lengths
    values = read(request)
    delta = rules.compare(moments, pairs, lengths, values)
    captured.extend((rows, pairs, gap, lengths, values, delta))
    replace = rules.WEIGHT * delta > gap
    changes = int(replace.sum())
    if changes > 0.25 * n or changes > 0.08 * len(frame):
        raise ValueError("ATLAS changed too many answers")
    predicted = current.copy()
    predicted[rows[replace]] = pairs[replace, 1]
    if (predicted[locked] != current[locked]).any() or np.sum(predicted != current) != changes:
        raise ValueError("Unexpected change outside the pair queue")
    result = baseline.copy()
    result["model"] = np.asarray(labels)[predicted]
    return result, {"read": n, "positions": int(cumulative[n - 1]), "changed": changes}


def run(
    test,
    output,
    labels,
    base,
    refined,
    posterior,
    keep_kimi,
    started,
    validate,
    root=Path("/kaggle/input"),
    scratch=Path("/kaggle/temp"),
):
    report = {"status": "skipped"}
    begin = time.monotonic()
    try:
        from tokenizers import Tokenizer

        backbone, adapter = folders(root)
        cfg = json.loads((adapter / "atlas_config.json").read_text())
        tokenizer = Tokenizer.from_file(str(backbone / "tokenizer.json"))
        tr, ll, target = rules.read_train(
            Path(test).with_name("train.csv"), adapter / "oof_all.parquet", labels, cfg["labels"]
        )
        training_lengths = sizes(tokenizer, tr)
        moments = rules.fit_pairs(ll, target, training_lengths)
        frame = pd.read_csv(test, dtype={"id": str})
        frame["text"] = frame.text.fillna("").astype(str)
        prior = validate(output)
        if not frame.id.is_unique or prior.id.tolist() != frame.id.tolist():
            raise ValueError("Unexpected test order")
        logits, locked = kimi_plan.decision_scores(refined, base, labels, posterior)

        def read(request):
            return run_both(request, backbone, adapter, scratch)

        captured = []
        candidate, counts = propose(
            frame, prior, labels, logits, locked, moments, tokenizer, keep_kimi, read, captured
        )
        temporary = Path(output).with_name(".paired_candidate.parquet")
        try:
            candidate.to_parquet(temporary, index=False)
            verified = validate(temporary)
            if (
                verified.id.tolist() != frame.id.tolist()
                or verified.model.tolist() != candidate.model.tolist()
            ):
                raise ValueError("Pair result changed during serialization")
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
        report.update(status="applied", **counts)
        try:
            from sibling_variant import choose
            rows, pairs, gaps, lengths, values, votes = captured
            old = rules.WEIGHT * votes > gaps
            new = choose(tr, ll, target, training_lengths, labels, pairs, gaps, lengths, values, votes)
            changed = old != new
            count = int(changed.sum())
            report["proposed"] = count
            report["accepted"] = 0
            if 0 < count <= len(frame) // 100:
                before = candidate.model.to_numpy(dtype=object, copy=True)
                expected = np.asarray(labels)[pairs[np.arange(len(rows)), old.astype(int)]]
                if not np.array_equal(before[rows], expected) or locked[rows[changed]].any():
                    raise ValueError("Reference predictions or protected rows changed")
                before[rows[changed]] = np.asarray(labels)[pairs[changed, new[changed].astype(int)]]
                alternate = candidate.copy()
                alternate["model"] = before
                with TemporaryDirectory(dir=Path(output).parent) as folder:
                    trial = Path(folder) / "submission.parquet"
                    alternate.to_parquet(trial, index=False)
                    saved = validate(trial)
                    if saved.id.tolist() != frame.id.tolist() or saved.model.tolist() != before.tolist():
                        raise ValueError("Unexpected serialization")
                    os.replace(trial, output)
                    report["accepted"] = count
        except Exception as exc:
            report["review_error"] = repr(exc)[:200]
    # A failure in this optional pass must leave the already validated file usable.
    except Exception as exc:  # noqa: BLE001
        report["reason"] = repr(exc)[:200]
    report["seconds"] = round(time.monotonic() - begin, 1)
    print("ATLAS", report, flush=True)
    return report
