from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from vim2.hallucination import suppress_repetition_hallucinations
from vim2.paths import AppPaths
from vim2.polish import (
    LlamaServerManager,
    LocalLlmPolisher,
    PolishDevice,
    PolishMode,
    PolishModelId,
    PolishOutcome,
    _ASSISTANT_REPLY_PREFIXES,
    _BROAD_NEGATION_MARKERS,
    _DIGIT_SEQUENCE_RE,
    _NEGATION_MARKERS,
    _POLISH_CHUNK_MAX_CHARS,
    _split_long_polish_chunks,
    build_polish_messages,
    load_polish_prompt,
)

_ASCII_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9_./-]{1,}")


@dataclass(frozen=True, slots=True)
class VramSnapshot:
    total_mib: int | None
    used_mib: int | None
    free_mib: int | None


def query_gpu_vram() -> VramSnapshot:
    creationflags = (
        getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        if sys.platform == "win32"
        else 0
    )
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
            creationflags=creationflags,
        )
    except (OSError, subprocess.SubprocessError):
        return VramSnapshot(None, None, None)
    if completed.returncode != 0:
        return VramSnapshot(None, None, None)
    for line in completed.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            try:
                return VramSnapshot(
                    total_mib=int(float(parts[0])),
                    used_mib=int(float(parts[1])),
                    free_mib=int(float(parts[2])),
                )
            except ValueError:
                continue
    return VramSnapshot(None, None, None)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def check_faithfulness(original: str, output: str) -> dict[str, bool]:
    orig_digits = set(_DIGIT_SEQUENCE_RE.findall(original))
    out_digits = set(_DIGIT_SEQUENCE_RE.findall(output))
    digits_ok = orig_digits.issubset(out_digits)

    orig_terms = {t.lower() for t in _ASCII_TERM_RE.findall(original) if len(t) >= 3}
    out_lower = output.lower()
    if orig_terms:
        kept = sum(1 for term in orig_terms if term in out_lower)
        terms_ok = (kept / len(orig_terms)) >= 0.8
    else:
        terms_ok = True

    orig_has_neg = any(m in original for m in _NEGATION_MARKERS)
    negation_ok = (
        any(m in output for m in _BROAD_NEGATION_MARKERS)
        if orig_has_neg
        else True
    )

    orig_stripped = original.lstrip()
    no_assistant_reply = not any(
        output.startswith(prefix) and not orig_stripped.startswith(prefix)
        for prefix in _ASSISTANT_REPLY_PREFIXES
    )

    orig_r = original.rstrip()
    out_r = output.rstrip()
    if orig_r.endswith(("?", "？")):
        question_ok = out_r.endswith(("?", "？"))
    else:
        question_ok = True

    return {
        "digits_ok": digits_ok,
        "terms_ok": terms_ok,
        "negation_ok": negation_ok,
        "no_assistant_reply": no_assistant_reply,
        "question_ok": question_ok,
        "all_ok": (
            digits_ok
            and terms_ok
            and negation_ok
            and no_assistant_reply
            and question_ok
        ),
    }


def evaluate_stage2(cases: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    total_suppressed_chars = 0
    case_results: list[dict[str, Any]] = []
    for case in cases:
        raw = (case.get("raw_text") or "").strip()
        expected = bool(case.get("expect_hallucination", False))
        res = suppress_repetition_hallucinations(raw, log_event=False)
        if res.detected and expected:
            tp += 1
        elif res.detected and not expected:
            fp += 1
        elif not res.detected and expected:
            fn += 1
        else:
            tn += 1
        total_suppressed_chars += res.suppressed_chars
        case_results.append(
            {
                "id": case["id"],
                "expected_hallucination": expected,
                "detected": res.detected,
                "original_length": res.original_length,
                "output_length": res.output_length,
                "suppressed_chars": res.suppressed_chars,
                "spans": [asdict(s) for s in res.spans],
            }
        )
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    return {
        "total_cases": len(cases),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "total_suppressed_chars": total_suppressed_chars,
        "cases": case_results,
    }


def _run_legacy_baseline_polish(
    polisher: LocalLlmPolisher,
    raw_text: str,
    reference_text: str,
) -> tuple[str, PolishOutcome]:
    """Simulate pre-Phase-1 polish: no Stage 2 suppression, 240-char chunking dropping reference_text."""
    stripped = raw_text.strip()
    server = polisher._server
    if not server.base_url or not server.is_running or len(stripped) < 4:
        return raw_text, PolishOutcome(
            status="unchanged",
            elapsed_seconds=0.0,
            original_length=len(stripped),
            output_length=len(stripped),
            device=server.device,
            mode=PolishMode.FAITHFUL,
        )

    prompt = load_polish_prompt(polisher._prompt_path, mode=PolishMode.FAITHFUL)
    chunks = _split_long_polish_chunks(stripped, max_chars=240)
    timeout_s = max(0.5, polisher._timeout_ms / 1000.0)
    started_at = time.monotonic()

    if len(chunks) > 1:
        results: list[str] = []
        fallback_chunks = 0
        for chunk in chunks:
            # Legacy behavior: reference_candidates dropped on multi-chunk calls
            out, fell_back, _reason = polisher._polish_single_chunk(
                chunk,
                base_url=server.base_url,
                hotwords=(),
                reference_candidates=[],
                system_prompt_template=prompt,
                timeout_seconds=timeout_s,
                mode=PolishMode.FAITHFUL,
            )
            results.append(out)
            if fell_back:
                fallback_chunks += 1
        polished = "".join(results)
        elapsed = time.monotonic() - started_at
        if fallback_chunks == len(chunks):
            status = "fallback"
        elif fallback_chunks > 0:
            status = "partial_fallback"
        elif polished == stripped:
            status = "unchanged"
        else:
            status = "modified"
        return polished, PolishOutcome(
            status=status,
            elapsed_seconds=elapsed,
            original_length=len(stripped),
            output_length=len(polished),
            device=server.device,
            mode=PolishMode.FAITHFUL,
            chunk_count=len(chunks),
            fallback_chunks=fallback_chunks,
        )

    output = polisher.process_with_reference(
        stripped,
        reference_text=reference_text,
        mode=PolishMode.FAITHFUL,
    )
    outcome = polisher.last_outcome or PolishOutcome(
        status="unchanged",
        elapsed_seconds=time.monotonic() - started_at,
        original_length=len(stripped),
        output_length=len(output),
        device=server.device,
        mode=PolishMode.FAITHFUL,
    )
    return output, outcome


def evaluate_stage3_mode(
    polisher: LocalLlmPolisher,
    cases: list[dict[str, Any]],
    *,
    mode: PolishMode,
    baseline: bool = False,
) -> dict[str, Any]:
    outcomes_count: dict[str, int] = {
        "modified": 0,
        "unchanged": 0,
        "partial_fallback": 0,
        "fallback": 0,
    }
    latencies: list[float] = []
    length_ratios: list[float] = []
    long_length_ratios: list[float] = []
    faithfulness_pass = 0
    check_totals = {
        "digits_ok": 0,
        "terms_ok": 0,
        "negation_ok": 0,
        "no_assistant_reply": 0,
        "question_ok": 0,
    }
    fallback_reasons: dict[str, int] = {}
    peak_vram_used: int | None = None
    case_details: list[dict[str, Any]] = []

    for case in cases:
        raw = (case.get("raw_text") or "").strip()
        ref = (case.get("reference_text") or "").strip()
        if not raw:
            continue

        if baseline:
            input_text = raw
            output, outcome = _run_legacy_baseline_polish(polisher, input_text, ref)
        else:
            stage2 = suppress_repetition_hallucinations(raw, log_event=False)
            input_text = stage2.text
            output = polisher.process_with_reference(
                input_text,
                reference_text=ref,
                mode=mode,
            )
            outcome = polisher.last_outcome or PolishOutcome(
                status="unchanged",
                elapsed_seconds=0.0,
                original_length=len(input_text),
                output_length=len(output),
                device=polisher._server.device,
                mode=mode,
            )

        snap = query_gpu_vram()
        if snap.used_mib is not None:
            peak_vram_used = (
                snap.used_mib
                if peak_vram_used is None
                else max(peak_vram_used, snap.used_mib)
            )

        outcomes_count[outcome.status] = outcomes_count.get(outcome.status, 0) + 1
        if outcome.reason:
            fallback_reasons[outcome.reason] = (
                fallback_reasons.get(outcome.reason, 0) + 1
            )
        latencies.append(outcome.elapsed_seconds)
        ratio = len(output) / len(input_text) if input_text else 1.0
        length_ratios.append(ratio)
        if len(input_text) >= 80:
            long_length_ratios.append(ratio)

        checks = check_faithfulness(input_text, output)
        if checks["all_ok"]:
            faithfulness_pass += 1
        for key in check_totals:
            if checks[key]:
                check_totals[key] += 1

        case_details.append(
            {
                "id": case["id"],
                "category": case.get("category", ""),
                "input_len": len(input_text),
                "output_len": len(output),
                "length_ratio": round(ratio, 3),
                "status": outcome.status,
                "reason": outcome.reason,
                "chunks": outcome.chunk_count,
                "fallback_chunks": outcome.fallback_chunks,
                "elapsed_s": round(outcome.elapsed_seconds, 3),
                "faithfulness": checks,
            }
        )

    n = len(case_details)
    return {
        "mode": "baseline_legacy" if baseline else mode.value,
        "case_count": n,
        "outcomes": outcomes_count,
        "fallback_reasons": fallback_reasons,
        "length_ratio_mean": round(statistics.mean(length_ratios), 3) if length_ratios else 0.0,
        "length_ratio_p50": round(percentile(length_ratios, 50), 3),
        "long_case_length_ratio_mean": (
            round(statistics.mean(long_length_ratios), 3)
            if long_length_ratios
            else 0.0
        ),
        "faithfulness_all_ok_rate": round(faithfulness_pass / n, 4) if n else 1.0,
        "faithfulness_checks": {
            k: round(v / n, 4) if n else 1.0 for k, v in check_totals.items()
        },
        "latency_mean_s": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "latency_p50_s": round(percentile(latencies, 50), 3),
        "latency_p95_s": round(percentile(latencies, 95), 3),
        "latency_max_s": round(max(latencies), 3) if latencies else 0.0,
        "peak_vram_used_mib": peak_vram_used,
        "cases": case_details,
    }


def load_cases(dataset_path: Path | None, debug_dir: Path | None) -> list[dict[str, Any]]:
    if dataset_path is not None and dataset_path.is_file():
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        return list(data.get("cases", []))
    if debug_dir is not None and debug_dir.is_dir():
        cases: list[dict[str, Any]] = []
        for meta in sorted(debug_dir.glob("*-meta.json")):
            m = json.loads(meta.read_text(encoding="utf-8"))
            raw = (m.get("raw_text") or "").strip()
            if not raw:
                continue
            cases.append(
                {
                    "id": meta.name[:22],
                    "category": "debug_recording",
                    "raw_text": raw,
                    "reference_text": (m.get("reference_text") or "").strip(),
                    "expect_hallucination": False,
                }
            )
        return cases
    raise FileNotFoundError(
        f"No dataset found at {dataset_path} or debug dir {debug_dir}"
    )


def print_summary(report: dict[str, Any]) -> None:
    s2 = report["stage2"]
    print("\n=== Stage 2: ASR Repetition Hallucination Suppression ===")
    print(
        f"Cases: {s2['total_cases']} | TP={s2['true_positives']} FP={s2['false_positives']} "
        f"FN={s2['false_negatives']} TN={s2['true_negatives']} | "
        f"Precision={s2['precision']:.1%} Recall={s2['recall']:.1%} | "
        f"Suppressed chars={s2['total_suppressed_chars']}"
    )

    hw = report["hardware"]
    print("\n=== Hardware & Model ===")
    print(
        f"Device={hw['device']} | Model={hw['model']} | GPU layers={hw['active_gpu_layers']} | "
        f"VRAM before={hw['vram_before_mib']} MiB | after load={hw['vram_after_load_mib']} MiB | "
        f"total={hw['vram_total_mib']} MiB"
    )

    print("\n=== Stage 3: Multi-Mode Polish Evaluation ===")
    header = (
        f"{'Mode':16s} | {'Mod':>3s} {'Unc':>3s} {'PFl':>3s} {'Fbk':>3s} | "
        f"{'LenR':>5s} {'LongR':>5s} | {'Faith':>6s} | "
        f"{'P50s':>5s} {'P95s':>5s} {'Maxs':>5s} | {'PeakVRAM':>8s}"
    )
    print(header)
    print("-" * len(header))
    for res in report["stage3"]:
        oc = res["outcomes"]
        vram = f"{res['peak_vram_used_mib']}MiB" if res["peak_vram_used_mib"] else "N/A"
        print(
            f"{res['mode']:16s} | "
            f"{oc.get('modified', 0):3d} {oc.get('unchanged', 0):3d} "
            f"{oc.get('partial_fallback', 0):3d} {oc.get('fallback', 0):3d} | "
            f"{res['length_ratio_mean']:5.3f} {res['long_case_length_ratio_mean']:5.3f} | "
            f"{res['faithfulness_all_ok_rate']:6.1%} | "
            f"{res['latency_p50_s']:5.2f} {res['latency_p95_s']:5.2f} {res['latency_max_s']:5.2f} | "
            f"{vram:>8s}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate VIM2 Stage 2 hallucination suppression and Stage 3 multi-mode polish."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path.home() / ".vim2" / "golden-eval" / "dataset.json",
        help="Path to local Golden Eval Set JSON file.",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Optional fallback directory of debug-recordings *-meta.json files.",
    )
    parser.add_argument(
        "--device",
        choices=("gpu", "cpu"),
        default="gpu",
    )
    parser.add_argument(
        "--model",
        choices=[m.value for m in PolishModelId],
        default=PolishModelId.QWEN3_1_7B.value,
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("faithful", "ai_prompt", "readable", "all"),
        default=["all"],
    )
    parser.add_argument(
        "--include-baseline",
        action="store_true",
        help="Also run pre-Phase-1 legacy baseline for before/after comparison.",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=15_000,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output report path (keep outside Git!).",
    )
    args = parser.parse_args()

    cases = load_cases(args.dataset, args.debug_dir)
    stage2_report = evaluate_stage2(cases)

    modes = (
        [PolishMode.FAITHFUL, PolishMode.AI_PROMPT, PolishMode.READABLE]
        if "all" in args.modes
        else [PolishMode(m) for m in args.modes]
    )

    paths = AppPaths.from_root(ROOT)
    device = PolishDevice(args.device)
    model_id = PolishModelId(args.model)

    vram_before = query_gpu_vram()
    server = LlamaServerManager(paths)
    stage3_reports: list[dict[str, Any]] = []
    vram_after_load = VramSnapshot(None, None, None)
    active_layers: int | None = None

    try:
        server.configure(device, model_id)
        active_layers = server.active_gpu_layers
        vram_after_load = query_gpu_vram()
        polisher = LocalLlmPolisher(
            server,
            prompt_path=paths.polish_prompt_file,
            timeout_ms=args.timeout_ms,
        )
        # Warm up 1 tiny request so first-token compilation overhead doesn't skew case #1
        polisher.process_with_reference("测试一下预热。", mode=PolishMode.FAITHFUL)

        if args.include_baseline:
            stage3_reports.append(
                evaluate_stage3_mode(
                    polisher, cases, mode=PolishMode.FAITHFUL, baseline=True
                )
            )
        for mode in modes:
            stage3_reports.append(
                evaluate_stage3_mode(polisher, cases, mode=mode, baseline=False)
            )
    finally:
        server.stop()

    report = {
        "schema_version": 1,
        "dataset": str(args.dataset),
        "case_count": len(cases),
        "hardware": {
            "device": device.value,
            "model": model_id.value,
            "active_gpu_layers": active_layers,
            "vram_total_mib": vram_before.total_mib,
            "vram_before_mib": vram_before.used_mib,
            "vram_after_load_mib": vram_after_load.used_mib,
            "vram_delta_mib": (
                (vram_after_load.used_mib - vram_before.used_mib)
                if (
                    vram_after_load.used_mib is not None
                    and vram_before.used_mib is not None
                )
                else None
            ),
        },
        "stage2": stage2_report,
        "stage3": stage3_reports,
    }
    print_summary(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved full JSON report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
