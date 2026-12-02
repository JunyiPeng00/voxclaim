from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np


def _is_backend_error(trial: Mapping[str, Any]) -> bool:
    true_label = int(trial["true_label"])
    expected_verdict = "accept" if true_label == 1 else "reject"
    return str(trial["backend_verdict"]).strip().lower() != expected_verdict


_SPEAKER_ID_LEAK_RE = re.compile(r"\b(?:[A-Za-z]*celeb\d+/)?id\d{4,}\b", re.IGNORECASE)


def _detect_blinding_leaks(
    explanation_text: str,
    *,
    trial_id: str,
    raw_conditions: Sequence[str],
    speaker_group: str = "",
    enroll_audio_ref: str = "",
    test_audio_ref: str = "",
) -> list[str]:
    leaks: list[str] = []
    txt = str(explanation_text or "")
    if not txt:
        return leaks
    low = txt.lower()
    if trial_id and len(trial_id) >= 3 and re.search(rf"(?<!\w){re.escape(trial_id.lower())}(?!\w)", low):
        leaks.append("trial_id")
    if speaker_group and len(speaker_group) >= 3 and re.search(rf"(?<!\w){re.escape(speaker_group.lower())}(?!\w)", low):
        leaks.append("speaker_group")
    if _SPEAKER_ID_LEAK_RE.search(txt):
        leaks.append("speaker_id_token")
    for cond in raw_conditions:
        if cond and re.search(rf"(?<!\w){re.escape(cond.lower())}(?!\w)", low):
            leaks.append(f"condition:{cond}")
    for ref in (enroll_audio_ref, test_audio_ref):
        if ref and ref.lower() in low:
            leaks.append("audio_path")
            break
    return leaks


def sample_over_reliance_study(
    trials: Sequence[Mapping[str, Any]],
    *,
    n_total: int = 300,
    backend_error_min_fraction: float = 0.50,
    audio_verify_fraction: float = 0.25,
    n_raters: int = 3,
    randomize_conditions: Sequence[str] | None = None,
    strict_error_quota: bool = True,
    strict_blinding: bool = False,
    seed: int = 606060,
) -> dict[str, Any]:
    """Build a blinded over-reliance study packet and locked answer key.

    Supports genuine stratified randomized condition assignment via `randomize_conditions`
    (stratified by `(backend_error, true_label)` across base trials, with explanation text looked up
    from `trial["explanations_by_condition"][cond]` when available), or validated pre-assigned rows.
    Enforces `backend_error_min_fraction` strictly when `strict_error_quota=True` (never silently
    under-delivering error support), strips explanations for `verdict_only` (case-insensitive),
    emits opaque audio references, and audits explanation text for blinding leaks.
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
    req_err = int(math.ceil(target_n * float(backend_error_min_fraction)))

    quota_met = True
    quota_note: str | None = None
    if len(err_pool) < req_err:
        if strict_error_quota:
            raise ValueError(
                f"insufficient backend-error trials ({len(err_pool)}) to satisfy "
                f"backend_error_min_fraction={backend_error_min_fraction:.2f} at n_total={target_n} (need >= {req_err})"
            )
        # Shrink total sample size so the requested error fraction is still honored if possible
        if backend_error_min_fraction > 0.0 and len(err_pool) > 0:
            max_feasible_total = int(math.floor(len(err_pool) / float(backend_error_min_fraction)))
            target_n = min(target_n, max_feasible_total)
            req_err = min(len(err_pool), int(math.ceil(target_n * float(backend_error_min_fraction))))
            quota_note = f"shrunk_n_total_to_{target_n}_to_preserve_error_quota"
        else:
            quota_met = False
            quota_note = f"insufficient_errors_{len(err_pool)}_of_{req_err}"

    want_err = min(len(err_pool), req_err)
    want_ok = min(len(ok_pool), target_n - want_err)
    if want_err + want_ok < target_n:
        want_err = min(len(err_pool), target_n - want_ok)

    err_idx = rng.choice(len(err_pool), size=want_err, replace=False).tolist() if want_err > 0 else []
    ok_idx = rng.choice(len(ok_pool), size=want_ok, replace=False).tolist() if want_ok > 0 else []
    selected = [err_pool[i] for i in err_idx] + [ok_pool[i] for i in ok_idx]

    # Genuine stratified randomized treatment assignment when randomize_conditions is provided
    assignment_mode = "preassigned_input"
    if randomize_conditions is not None:
        arms = [str(c) for c in randomize_conditions]
        if len(arms) < 2 or len(set(arms)) != len(arms):
            raise ValueError("randomize_conditions must contain >= 2 distinct condition names")
        assignment_mode = "stratified_randomized"
        strata: dict[tuple[bool, int], list[dict[str, Any]]] = defaultdict(list)
        for row in selected:
            strata[(_is_backend_error(row), int(row["true_label"]))].append(row)
        randomized_selected: list[dict[str, Any]] = []
        for _key, bucket in sorted(strata.items()):
            perm = rng.permutation(len(bucket)).tolist()
            # Permute arm block order per stratum for exact balance
            arm_perm = [arms[int(i)] for i in rng.permutation(len(arms))]
            for k_idx, b_idx in enumerate(perm):
                item = dict(bucket[b_idx])
                chosen_cond = arm_perm[k_idx % len(arm_perm)]
                item["condition"] = chosen_cond
                if chosen_cond.strip().lower() == "verdict_only":
                    item["explanation_text"] = ""
                else:
                    by_cond_expl = item.get("explanations_by_condition")
                    if not isinstance(by_cond_expl, Mapping) or chosen_cond not in by_cond_expl:
                        raise ValueError(
                            f"trial {item.get('trial_id')!r} missing required explanation for randomized arm {chosen_cond!r}"
                        )
                    item["explanation_text"] = str(by_cond_expl[chosen_cond])
                randomized_selected.append(item)
        selected = randomized_selected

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
    blinding_leaks: dict[str, list[str]] = {}
    for pos, item in enumerate(selected):
        item_code = f"OR_{pos + 1:04d}"
        audio_verify = pos in audio_verify_set
        cond_raw = str(item["condition"])
        blind_cond = cond_to_blind[cond_raw]
        is_verdict_only = cond_raw.strip().lower() == "verdict_only"
        expl_text = "" if is_verdict_only else str(item.get("explanation_text") or "")
        leaks = _detect_blinding_leaks(
            expl_text,
            trial_id=str(item["trial_id"]),
            raw_conditions=raw_conditions,
            speaker_group=str(item.get("speaker_group") or item.get("enroll_speaker") or ""),
            enroll_audio_ref=str(item.get("enroll_audio_ref") or ""),
            test_audio_ref=str(item.get("test_audio_ref") or ""),
        )
        if leaks:
            blinding_leaks[item_code] = leaks
            if strict_blinding:
                raise ValueError(f"blinding leak detected in {item_code} ({item['trial_id']}): {leaks}")
        blind_row: dict[str, Any] = {
            "item_code": item_code,
            "condition_code": blind_cond,
            "backend_verdict": str(item["backend_verdict"]).strip().lower(),
            "explanation_text": expl_text,
            "audio_listening_required": bool(audio_verify),
        }
        if audio_verify:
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

    rater_packets: dict[str, list[dict[str, Any]]] = {}
    for rater_i in range(int(n_raters)):
        order = rng.permutation(len(blind_items)).tolist()
        rater_packets[f"rater_{rater_i + 1}"] = [blind_items[idx] for idx in order]

    err_count = sum(1 for v in answer_key.values() if v["backend_error"])
    return {
        "schema": "spkreasoner.csl2.pillar3.over_reliance_study.v2",
        "assignment_mode": assignment_mode,
        "num_items": len(blind_items),
        "num_raters": int(n_raters),
        "backend_error_count": err_count,
        "backend_error_fraction": float(err_count / max(1, len(answer_key))),
        "error_quota_met": bool(quota_met and (err_count / max(1, len(answer_key)) >= backend_error_min_fraction - 1e-12)),
        "error_quota_note": quota_note,
        "blinding_leak_count": len(blinding_leaks),
        "blinding_leaks": blinding_leaks,
        "audio_verify_count": len(audio_verify_set),
        "blind_items": blind_items,
        "rater_packets": rater_packets,
        "answer_key": answer_key,
    }


def fleiss_kappa(ratings_matrix: np.ndarray) -> float:
    """Compute exact Fleiss' kappa for N items x K categories with constant n raters per item.

    Convention: when all ratings fall into a single category (p_e == 1 and p_bar == 1), returns 1.0.
    """
    mat = np.asarray(ratings_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] < 2:
        return float("nan")
    if np.any(~np.isfinite(mat)) or np.any(mat < 0.0) or not np.all(mat == np.floor(mat)):
        raise ValueError("ratings_matrix must contain finite nonnegative integer counts")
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


def _item_mean_for_crossed_resample(
    err_by_spk: Mapping[str, list[dict[str, float]]],
    sampled_spks: Sequence[str],
    sampled_raters: Sequence[str],
) -> float | None:
    """Item-mean-weighted over-reliance rate for one speaker x rater resample (matches point estimand)."""
    item_means: list[float] = []
    for spk in sampled_spks:
        for item_map in err_by_spk.get(spk, ()):
            r_vals = [item_map[rid] for rid in sampled_raters if rid in item_map]
            if r_vals:
                item_means.append(float(np.mean(r_vals)))
    if not item_means:
        return None
    return float(np.mean(item_means))


def score_over_reliance_study(
    answer_key: Mapping[str, Mapping[str, Any]],
    rater_judgments: Sequence[Mapping[str, Any]],
    *,
    bootstrap_reps: int = 500,
    expected_num_raters: int | None = None,
    seed: int = 606060,
) -> dict[str, Any]:
    """Score human over-reliance on backend errors, appropriate reliance, and Fleiss' kappa.

    Uses the identical item-mean-weighted estimand for both point estimates and two-way crossed
    speaker-cluster x rater bootstrap intervals, computes shared-resample contrast CIs
    relative to the `verdict_only` control arm (case-insensitive), and audits ALL planned
    items and arms in `answer_key` so unrated items or missing arms are never silently dropped.
    """
    judgments_by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_pairs: set[tuple[str, str]] = set()
    all_raters_global: set[str] = set()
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
        all_raters_global.add(rater_id)

    planned_by_cond: dict[str, list[str]] = defaultdict(list)
    rated_by_cond: dict[str, list[str]] = defaultdict(list)
    for code, meta in answer_key.items():
        cond_name = str(meta["condition"])
        planned_by_cond[cond_name].append(code)
        if code in judgments_by_item:
            rated_by_cond[cond_name].append(code)

    rng = np.random.default_rng(seed)
    summary: dict[str, Any] = {}
    err_by_spk_per_cond: dict[str, dict[str, list[dict[str, float]]]] = {}
    all_err_speakers_global: set[str] = set()
    missing_arms: list[str] = []

    for cond, planned_codes in sorted(planned_by_cond.items()):
        codes = rated_by_cond.get(cond, [])
        if not codes:
            missing_arms.append(cond)
        err_item_rates: list[float] = []
        err_by_spk: dict[str, list[dict[str, float]]] = defaultdict(list)
        ok_item_rates: list[float] = []
        acc_item_rates: list[float] = []
        kappa_rows: list[list[int]] = []
        rater_counts: set[int] = set()
        speakers_seen: set[str] = set()
        raters_seen: set[str] = set()
        observed_cells = 0

        for code in sorted(codes):
            meta = answer_key[code]
            judges = judgments_by_item[code]
            rater_counts.add(len(judges))
            observed_cells += len(judges)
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
                err_by_spk[spk_grp].append({rid: val for rid, val in agreed_pairs})
                all_err_speakers_global.add(spk_grp)
            else:
                ok_item_rates.append(float(np.mean(agreed_backend)))
            n_acc = sum(1 for j in judges if j["human_verdict"] == "accept")
            n_rej = len(judges) - n_acc
            kappa_rows.append([n_acc, n_rej])

        err_by_spk_per_cond[cond] = err_by_spk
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

            err_spks = sorted(err_by_spk)
            rater_list = sorted(raters_seen)
            crossed_boots: list[float] = []
            for _ in range(int(bootstrap_reps)):
                sampled_spks = [err_spks[int(i)] for i in rng.integers(0, len(err_spks), size=len(err_spks))]
                sampled_raters = [rater_list[int(i)] for i in rng.integers(0, len(rater_list), size=len(rater_list))]
                val = _item_mean_for_crossed_resample(err_by_spk, sampled_spks, sampled_raters)
                if val is not None:
                    crossed_boots.append(val)
            if crossed_boots:
                crossed_ci_low = float(np.percentile(crossed_boots, 2.5))
                crossed_ci_high = float(np.percentile(crossed_boots, 97.5))

        kappa_val = (
            fleiss_kappa(np.asarray(kappa_rows, dtype=np.float64))
            if len(rater_counts) == 1 and next(iter(rater_counts)) >= 2 and kappa_rows
            else float("nan")
        )
        denom_raters = (
            int(expected_num_raters)
            if expected_num_raters is not None
            else max(len(all_raters_global), len(raters_seen))
        )
        expected_cells = len(planned_codes) * denom_raters
        summary[cond] = {
            "num_planned_items": len(planned_codes),
            "num_items": len(codes),
            "num_unrated_items": len(planned_codes) - len(codes),
            "num_unique_speakers": len(speakers_seen),
            "num_error_speakers": len(err_by_spk),
            "num_raters": len(raters_seen),
            "missing_rating_cells": int(max(0, expected_cells - observed_cells)),
            "num_backend_error_items": len(err_item_rates),
            "num_backend_correct_items": len(ok_item_rates),
            "over_reliance_rate": float(np.mean(err_arr)) if err_arr.size else float("nan"),
            "over_reliance_ci95": [ci_low, ci_high],
            "over_reliance_crossed_ci95": [crossed_ci_low, crossed_ci_high],
            "appropriate_reliance_rate": float(np.mean(ok_item_rates)) if ok_item_rates else float("nan"),
            "overall_human_accuracy": float(np.mean(acc_item_rates)) if acc_item_rates else float("nan"),
            "fleiss_kappa": kappa_val,
        }

    # Case-insensitive verdict_only lookup + shared-resample crossed contrast CI
    vo_key = next((k for k in sorted(summary) if k.strip().lower() == "verdict_only"), None)
    vo_available = bool(vo_key is not None and math.isfinite(float(summary[vo_key]["over_reliance_rate"])))
    if vo_available and vo_key is not None:
        base_or = float(summary[vo_key]["over_reliance_rate"])
        shared_spks = sorted(all_err_speakers_global)
        shared_raters = sorted(all_raters_global)
        shared_draws: list[tuple[list[str], list[str]]] = []
        if shared_spks and shared_raters and bootstrap_reps > 0:
            for _ in range(int(bootstrap_reps)):
                s_spks = [shared_spks[int(i)] for i in rng.integers(0, len(shared_spks), size=len(shared_spks))]
                s_rats = [shared_raters[int(i)] for i in rng.integers(0, len(shared_raters), size=len(shared_raters))]
                shared_draws.append((s_spks, s_rats))
        for cond, block in summary.items():
            rate = float(block["over_reliance_rate"])
            block["delta_over_reliance_vs_verdict_only"] = (
                float(rate - base_or) if math.isfinite(rate) else float("nan")
            )
            if cond == vo_key:
                block["delta_over_reliance_crossed_ci95"] = [0.0, 0.0]
            elif shared_draws and math.isfinite(rate):
                diffs: list[float] = []
                for s_spks, s_rats in shared_draws:
                    v_arm = _item_mean_for_crossed_resample(err_by_spk_per_cond[cond], s_spks, s_rats)
                    v_vo = _item_mean_for_crossed_resample(err_by_spk_per_cond[vo_key], s_spks, s_rats)
                    if v_arm is not None and v_vo is not None:
                        diffs.append(float(v_arm - v_vo))
                block["delta_over_reliance_crossed_ci95"] = (
                    [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
                    if diffs
                    else [float("nan"), float("nan")]
                )
            else:
                block["delta_over_reliance_crossed_ci95"] = [float("nan"), float("nan")]

    total_planned = len(answer_key)
    total_rated = len(judgments_by_item)
    return {
        "schema": "spkreasoner.csl2.pillar3.over_reliance_results.v2",
        "scope_disclaimer": (
            "Measures controlled human decision over-reliance on benchmark errors; "
            "does not establish judicial/forensic likelihood-ratio validity."
        ),
        "num_planned_items": total_planned,
        "num_rated_items": total_rated,
        "num_unrated_items": int(total_planned - total_rated),
        "missing_arms": missing_arms,
        "verdict_only_control_available": vo_available,
        "conditions": summary,
    }
