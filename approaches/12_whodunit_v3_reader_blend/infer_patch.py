

# ===== Whodunit reader blend (our team's addition) =====
# Same form as the native stage above: log P + w * log Q, with an agreement gate. Skipped silently if absent or failing,
# in which case the outputs already written above stay exactly as they were.
_wd_path = os.environ.get("WHODUNIT_LP", "")
if _wd_path and os.path.exists(_wd_path):
    try:
        _cur = probs if "probs" in globals() else P
        _wz = np.load(_wd_path, allow_pickle=False)
        assert _wz["ids"].astype(str).tolist() == test["id"].astype(str).tolist(), "whodunit row order differs"
        _wl = _wz["labels"].astype(str).tolist()
        _Q = _wz["lp"][:, [_wl.index(l) for l in LABELS]].astype(np.float64)
        assert np.isfinite(_Q).all()
        _agree = float((_Q.argmax(1) == _cur.argmax(1)).mean())
        if _agree < 0.30:
            raise RuntimeError(f"whodunit agreement {_agree:.3f} below 0.30")
        _w = float(os.environ.get("WHODUNIT_W", "0.2"))
        _new = rowsoftmax(np.log(np.maximum(_cur, 1e-15)) + _w * _Q)
        _changed = int((_new.argmax(1) != _cur.argmax(1)).sum())
        write_pred(_new.argmax(1), "final blend with whodunit reader")
        save_final_logits(np.log(np.maximum(_new, 1e-15)))
        log(f"whodunit reader at weight {_w}: agreement {_agree:.3f}, {_changed}/{len(test)} decisions changed")
    except Exception as _e:
        log("WHODUNIT SKIPPED (base outputs kept):", repr(_e))
