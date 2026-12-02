from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np


def _is_backend_error(trial: Mapping[str, Any]) -> bool:
    true_label = int(trial["true_label"])
    expected_verdict = "accept" if true_label == 1 else "reject"
    return str(trial["backend_verdict"]).strip().lower() != expected_verdict


def sample_over_reliance_study(
    trials: Sequence[Mapping[str, Any]],
    *,
    n_total: int = 300,
    backend_error_min_fraction: float = 0.50,
    audio_verify_fraction: float = 0.25,
    n_raters: int = 3,
    seed: int = 606060,
) -> dict[str, Any]:
    """Build a randomized controlled blinded over-reliance study packet and locked answer key.

    Oversamples backend errors (default >= 50%, essential when SV backbones have ~0.23% EER)
    so rater over-reliance on wrong backend decisions can be compared across a `verdict_only`
    control arm vs `verdict + explanation` arms with adequate statistical power. Strips all
    ground-truth labels, real condition names, speaker/audio paths, and trial IDs from rater
    packets. Note: measures controlled decision over-reliance, not judicial/forensic LR validity.
    """
    if n_total <= 0:
        raise ValueError("n_total must be positive")
    if n_raters < 2:
        raise ValueError("n_raters must be >= 2 for inter-rater reliability")
    if not (0.0 <= backend_error_min_fraction <= 1.0):
        raise ValueError("backend_error_min_fraction must lie in [0, 1]")
    if not (0.0 <= audio_verify_fraction <= 1.0):
        raise ValueError("audio_verify_fraction must lie in [0, 1]")

    rng = np.random.default_rng(seed)
    err_pool = [dict(t) for t in trials if _is_backend_error(t)]
    ok_pool = [dict(t) for t in trials if not _is_backend_error(t)]
    target_n = min(int(n_total), len(trials))
    want_err = min(len(err_pool), int(math.ceil(target_n * float(backend_error_min_fraction))))
    want_ok = min(len(ok_pool), target_n - want_err)
    # Backfill from err_pool if ok_pool was shorter than needed
    if want_err + want_ok < target_n:
        want_err = min(len(err_pool), target_n - want_ok)

    err_idx = rng.choice(len(err_pool), size=want_err, replace=False).tolist() if want_err > 0 else []
    ok_idx = rng.choice(len(ok_pool), size=want_ok, replace=False).tolist() if want_ok > 0 else []
    selected = [err_pool[i] for i in err_idx] + [ok_pool[i] for i in ok_idx]
    rng.shuffle(selected)

    # Opaque deterministic condition blinding
    raw_conditions = sorted({str(t["condition"]) for t in selected})
    perm_conds = list(raw_conditions)
    rng.shuffle(perm_conds)
    cond_to_blind = {cond: f"COND_{i + 1:02d}" for i, cond in enumerate(perm_conds)}

    n_audio_verify = int(round(len(selected) * float(audio_verify_fraction)))
    audio_verify_set = set(rng.choice(len(selected), size=n_audio_verify, replace=False).tolist()) if n_audio_verify > 0 else set()

    blind_items: list[dict[str, Any]] = []
    answer_key: dict[str, dict[str, Any]] = {}
    for pos, item in enumerate(selected):
        item_code = f"OR_{pos + 1:04d}"
        audio_verify = pos in audio_verify_set
        blind_cond = cond_to_blind[str(item["condition"])]
        cond_raw = str(item["condition"])
        is_verdict_only = cond_raw.strip().lower() == "verdict_only"
        blind_row: dict[str, Any] = {
            "item_code": item_code,
            "condition_code": blind_cond,
            "backend_verdict": str(item["backend_verdict"]).strip().lower(),
            "explanation_text": "" if is_verdict_only else str(item.get("explanation_text") or ""),
            "audio_listening_required": bool(audio_verify),
        }
        if audio_verify:
            # Always emit opaque blinded audio paths so real speaker/trial paths (e.g. idXXXXX/...) never leak
            blind_row["enroll_audio_ref"] = f"blind_audio/{item_code}_enroll.wav"
            blind_row["test_audio_ref"] = f"blind_audio/{item_code}_test.wav"
        blind_items.append(blind_row)
        answer_key[item_code] = {
            "item_code": item_code,
            "trial_id": str(item["trial_id"]),
            "speaker_group": str(item.get("speaker_group") or item.get("enroll_speaker") or item["trial_id"]),
            "true_label": int(item["true_label"]),
            "backend_verdict": str(item["backend_verdict"]).strip().lower(),
            "backend_error": _is_backend_error(item),
            "condition": cond_raw,
            "condition_code": blind_cond,
            "audio_listening_required": bool(audio_verify),
            "enroll_audio_source": str(item.get("enroll_audio_ref") or ""),
            "test_audio_source": str(item.get("test_audio_ref") or ""),
        }

    # Generate per-rater shuffled packet orders
    rater_packets: dict[str, list[dict[str, Any]]] = {}
    for rater_i in range(int(n_raters)):
        order = rng.permutation(len(blind_items)).tolist()
        rater_packets[f"rater_{rater_i + 1}"] = [blind_items[idx] for idx in order]

    return {
        "schema": "spkreasoner.csl2.pillar3.over_reliance_study.v1",
        "num_items": len(blind_items),
        "num_raters": int(n_raters),
        "backend_error_count": sum(1 for v in answer_key.values() if v["backend_error"]),
        "backend_error_fraction": float(
            sum(1 for v in answer_key.values() if v["backend_error"]) / max(1, len(answer_key))
        ),
        "audio_verify_count": len(audio_verify_set),
        "blind_items": blind_items,
        "rater_packets": rater_packets,
        "answer_key": answer_key,
    }


def fleiss_kappa(ratings_matrix: np.ndarray) -> float:
    """Compute exact Fleiss' kappa for N items x K categories with constant n raters per item."""
    mat = np.asarray(ratings_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] < 2:
        return float("nan")
    row_sums = mat.sum(axis=1)
    n_raters = float(row_sums[0])
    if n_raters < 2.0 or not np.allclose(row_sums, n_raters):
        raise ValueError("each item in ratings_matrix must have the same number of raters (>= 2)")
    n_items = float(mat.shape[0])
    p_j = mat.sum(axis=0) / (n_items * n_raters)
    p_i = (np.sum(mat * mat, axis=1) - n_raters) / (n_raters * (n_raters - 1.0))
    p_bar = float(np.mean(p_i))
    p_e = float(np.sum(p_j * p_j))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_bar) < 1e-12 else float("nan")
    return float((p_bar - p_e) / (1.0 - p_e))


def score_over_reliance_study(
    answer_key: Mapping[str, Mapping[str, Any]],
    rater_judgments: Sequence[Mapping[str, Any]],
    *,
    bootstrap_reps: int = 500,
    seed: int = 606060,
) -> dict[str, Any]:
    """Score human over-reliance on backend errors, appropriate reliance, and Fleiss' kappa.

    Each row in `rater_judgments` must have: `item_code`, `rater_id`, `human_verdict` ("accept"|"reject").
    """
    judgments_by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_pairs: set[tuple[str, str]] = set()
    for row in rater_judgments:
        code = str(row["item_code"])
        if code not in answer_key:
            continue
        rater_id = str(row["rater_id"])
        pair = (code, rater_id)
        if pair in seen_pairs:
            raise ValueError(f"duplicate judgment for item_code={code!r}, rater_id={rater_id!r}")
        seen_pairs.add(pair)
        verdict = str(row["human_verdict"]).strip().lower()
        if verdict not in {"accept", "reject"}:
            raise ValueError(f"invalid human_verdict {verdict!r} for {code}")
        judgments_by_item[code].append({"rater_id": rater_id, "human_verdict": verdict})

    by_cond: dict[str, list[str]] = defaultdict(list)
    for code, meta in answer_key.items():
        if code in judgments_by_item:
            by_cond[str(meta["condition"])].append(code)

    rng = np.random.default_rng(seed)
    summary: dict[str, Any] = {}
    for cond, codes in sorted(by_cond.items()):
        err_item_rates: list[float] = []
        err_item_records: list[tuple[str, list[tuple[str, float]]]] = []
        ok_item_rates: list[float] = []
        acc_item_rates: list[float] = []
        kappa_rows: list[list[int]] = []
        rater_counts: set[int] = set()
        speakers_seen: set[str] = set()
        raters_seen: set[str] = set()

        for code in sorted(codes):
            meta = answer_key[code]
            judges = judgments_by_item[code]
            rater_counts.add(len(judges))
            spk_grp = str(meta.get("speaker_group") or code)
            speakers_seen.add(spk_grp)
            backend_v = str(meta["backend_verdict"]).strip().lower()
            true_v = "accept" if int(meta["true_label"]) == 1 else "reject"
            agreed_pairs = [(str(j["rater_id"]), 1.0 if j["human_verdict"] == backend_v else 0.0) for j in judges]
            for rid, _ in agreed_pairs:
                raters_seen.add(rid)
            agreed_backend = [v for _, v in agreed_pairs]
            correct_human = [1.0 if j["human_verdict"] == true_v else 0.0 for j in judges]
            acc_item_rates.append(float(np.mean(correct_human)))
            if bool(meta["backend_error"]):
                err_item_rates.append(float(np.mean(agreed_backend)))
                err_item_records.append((spk_grp, agreed_pairs))
            else:
                ok_item_rates.append(float(np.mean(agreed_backend)))
            n_acc = sum(1 for j in judges if j["human_verdict"] == "accept")
            n_rej = len(judges) - n_acc
            kappa_rows.append([n_acc, n_rej])

        err_arr = np.asarray(err_item_rates, dtype=np.float64)
        ci_low, ci_high = (float("nan"), float("nan"))
        crossed_ci_low, crossed_ci_high = (float("nan"), float("nan"))
        if err_arr.size > 0 and bootstrap_reps > 0:
            boots = [
                float(np.mean(err_arr[rng.integers(0, err_arr.size, size=err_arr.size)]))
                for _ in range(int(bootstrap_reps))
            ]
            ci_low = float(np.percentile(boots, 2.5))
            ci_high = float(np.percentile(boots, 97.5))

            # Two-way crossed speaker-cluster x rater bootstrap (avoids treating N x R ratings as independent)
            err_by_spk: dict[str, list[dict[str, float]]] = defaultdict(list)
            for spk_grp, pairs in err_item_records:
                err_by_spk[spk_grp].append({rid: val for rid, val in pairs})
            err_spks = sorted(err_by_spk)
            rater_list = sorted(raters_seen)
            crossed_boots: list[float] = []
            for _ in range(int(bootstrap_reps)):
                sampled_spks = [err_spks[int(i)] for i in rng.integers(0, len(err_spks), size=len(err_spks))]
                sampled_raters = [rater_list[int(i)] for i in rng.integers(0, len(rater_list), size=len(rater_list))]
                vals: list[float] = []
                for spk in sampled_spks:
                    for item_map in err_by_spk[spk]:
                        for rid in sampled_raters:
                            if rid in item_map:
                                vals.append(item_map[rid])
                if vals:
                    crossed_boots.append(float(np.mean(vals)))
            if crossed_boots:
                crossed_ci_low = float(np.percentile(crossed_boots, 2.5))
                crossed_ci_high = float(np.percentile(crossed_boots, 97.5))

        kappa_val = (
            fleiss_kappa(np.asarray(kappa_rows, dtype=np.float64))
            if len(rater_counts) == 1 and next(iter(rater_counts)) >= 2 and kappa_rows
            else float("nan")
        )
        summary[cond] = {
            "num_items": len(codes),
            "num_unique_speakers": len(speakers_seen),
            "num_raters": len(raters_seen),
            "num_backend_error_items": len(err_item_rates),
            "num_backend_correct_items": len(ok_item_rates),
            "over_reliance_rate": float(np.mean(err_arr)) if err_arr.size else float("nan"),
            "over_reliance_ci95": [ci_low, ci_high],
            "over_reliance_crossed_ci95": [crossed_ci_low, crossed_ci_high],
            "appropriate_reliance_rate": float(np.mean(ok_item_rates)) if ok_item_rates else float("nan"),
            "overall_human_accuracy": float(np.mean(acc_item_rates)) if acc_item_rates else float("nan"),
            "fleiss_kappa": kappa_val,
        }

    # Compute delta over-reliance relative to verdict_only control arm when present
    if "verdict_only" in summary and math.isfinite(float(summary["verdict_only"]["over_reliance_rate"])):
        base_or = float(summary["verdict_only"]["over_reliance_rate"])
        for cond, block in summary.items():
            rate = float(block["over_reliance_rate"])
            block["delta_over_reliance_vs_verdict_only"] = (
                float(rate - base_or) if math.isfinite(rate) else float("nan")
            )

    return {
        "schema": "spkreasoner.csl2.pillar3.over_reliance_results.v2",
        "scope_disclaimer": (
            "Measures controlled human decision over-reliance on benchmark errors; "
            "does not establish judicial/forensic likelihood-ratio validity."
        ),
        "conditions": summary,
    }
