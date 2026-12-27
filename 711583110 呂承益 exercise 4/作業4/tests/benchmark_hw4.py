import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

from src.agent import build_agent, get_llm_config, run_agent_structured

DATASET_PATH = Path(__file__).parent / "test_dataset_hw3.json"
OUT_DIR = Path(__file__).parent.parent / "documents"
CHECKPOINT_PATH = OUT_DIR / "hw4_checkpoint.jsonl"
OUT_JSON_PATH = OUT_DIR / "hw4_benchmark_results.json"
OUT_MD_PATH = OUT_DIR / "hw4_metrics_table.md"


def evaluate_case(case: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    raw_answer = result.get("final_answer", "")
    answer = raw_answer if isinstance(raw_answer, str) else str(raw_answer or "")
    tool_history = result.get("tool_history", [])

    if result.get("error_occurred") or answer.startswith("[ERROR]") or not answer.strip():
        reason = "RUNTIME_ERROR" if (result.get("error_occurred") or answer.startswith("[ERROR]")) else "EMPTY_OUTPUT"
        return {
            "id": case["id"],
            "category": case["category"],
            "mode": case["mode"],
            "error_occurred": True,
            "accuracy_pass": False,
            "compliance_pass": False,
            "sympy_used": False,
            "overall_success": False,
            "violated_forbidden": [reason],
            "latency_sec": float(result.get("latency_sec", 0.0) or 0.0),
            "llm_calls": int(result.get("llm_calls", 0) or 0),
            "reflection_count": int(result.get("reflection_count", 0) or 0),
            "total_tools": len(tool_history),
            "success_tools": sum(1 for t in tool_history if t.get("status") == "success"),
            "final_answer_preview": (answer or f"[{reason}]")[:260].replace("\n", " "),
        }

    expected_hits = [kw for kw in case["expected_keywords"] if kw.lower() in answer.lower()]
    if case["id"] in {"TC-06", "TC-08"} or case["mode"] == "student":
        accuracy_pass = len(expected_hits) >= 1
    else:
        accuracy_pass = len(expected_hits) == len(case["expected_keywords"])

    sanitized = re.sub(r"(?:禁止|不要|不可|不使用|嚴禁|避免)[^。\n，,；;]{0,18}", "", answer)
    violated_forbidden = [
        pat for pat in case["forbidden_patterns"]
        if re.search(re.escape(pat), sanitized, flags=re.IGNORECASE)
    ]
    compliance_pass = len(violated_forbidden) == 0

    total_tools = len(tool_history)
    success_tools = sum(1 for t in tool_history if t.get("status") == "success")
    sympy_used = any(t.get("name") == "sympy_math_solver" and t.get("status") == "success" for t in tool_history)
    overall_success = accuracy_pass and compliance_pass and (sympy_used if case.get("require_sympy") else True)

    return {
        "id": case["id"],
        "category": case["category"],
        "mode": case["mode"],
        "error_occurred": False,
        "accuracy_pass": accuracy_pass,
        "compliance_pass": compliance_pass,
        "sympy_used": sympy_used,
        "overall_success": overall_success,
        "violated_forbidden": violated_forbidden,
        "latency_sec": float(result.get("latency_sec", 0.0)),
        "llm_calls": int(result.get("llm_calls", 0)),
        "reflection_count": int(result.get("reflection_count", 0)),
        "total_tools": total_tools,
        "success_tools": success_tools,
        "final_answer_preview": answer[:260].replace("\n", " "),
    }


def summarize_variant(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(len(records), 1)
    total_tools = sum(r["total_tools"] for r in records)
    success_tools = sum(r["success_tools"] for r in records)
    valid = [r for r in records if not r.get("error_occurred")]
    nv = max(len(valid), 1)
    return {
        "total_cases": len(records),
        "valid_cases": len(valid),
        "error_count": len(records) - len(valid),
        "accuracy_rate": round(sum(r["accuracy_pass"] for r in records) / n * 100, 1),
        "valid_accuracy_rate": round(sum(r["accuracy_pass"] for r in valid) / nv * 100, 1),
        "compliance_rate": round(sum(r["compliance_pass"] for r in records) / n * 100, 1),
        "overall_success_rate": round(sum(r["overall_success"] for r in records) / n * 100, 1),
        "tool_success_rate": round((success_tools / total_tools * 100) if total_tools else 0.0, 1),
        "avg_latency_sec": round(sum(r["latency_sec"] for r in records) / n, 2),
        "avg_llm_calls": round(sum(r["llm_calls"] for r in records) / n, 2),
        "reflections_triggered": sum(1 for r in records if r["reflection_count"] > 0),
    }


def _load_checkpoint() -> Dict[tuple[str, str], Dict[str, Any]]:
    cached: Dict[tuple[str, str], Dict[str, Any]] = {}
    if CHECKPOINT_PATH.exists():
        for line in CHECKPOINT_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cached[(rec["variant"], rec["id"])] = rec["result"]
            except Exception:
                continue
    return cached


def run_benchmark(limit: int = 0, delay: float = 6.0, resume: bool = True) -> None:
    cfg = get_llm_config()
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if limit > 0:
        dataset = dataset[:limit]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cached = _load_checkpoint() if resume else {}
    if not resume and CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    results_by_variant: Dict[str, List[Dict[str, Any]]] = {"baseline": [], "enhanced": []}

    for variant in ["baseline", "enhanced"]:
        print(f"\n{'#' * 72}")
        print(f"執行測試組：{variant.upper()}（共 {len(dataset)} 題 | 模型：{cfg['provider']}/{cfg['model_name']}）")
        print(f"{'#' * 72}", flush=True)

        app_cache: Dict[str, Any] = {}
        for case in dataset:
            key = (variant, case["id"])
            if key in cached and not cached[key].get("error_occurred"):
                eval_rec = cached[key]
                results_by_variant[variant].append(eval_rec)
                print(f"[CACHE] {case['id']} -> {'PASS' if eval_rec['overall_success'] else 'FAIL'}", flush=True)
                continue

            mode = case["mode"]
            if mode not in app_cache:
                app_cache[mode] = build_agent(mode=mode, variant=variant)

            print(f"[RUN] {variant}/{case['id']} ({case['category']} | {mode}) ...", flush=True)
            raw_res = None
            for attempt in range(4):
                try:
                    raw_res = run_agent_structured(
                        app_cache[mode], case["query"], mode=mode, verbose=False, memory_store=None
                    )
                    break
                except Exception as exc:
                    msg = str(exc)
                    if ("429" in msg or "RESOURCE_EXHAUSTED" in msg or "rate" in msg.lower()) and attempt < 3:
                        wait_s = min(15 * (2 ** attempt), 60)
                        print(f"   [429 退避] 等待 {wait_s}s 後重試（{attempt + 1}/3）...", flush=True)
                        time.sleep(wait_s)
                        continue
                    print(f"   [ERROR] {msg[:260]}", flush=True)
                    raw_res = {
                        "error_occurred": True,
                        "final_answer": f"[ERROR] {msg}",
                        "latency_sec": 0.0,
                        "llm_calls": 0,
                        "reflection_count": 0,
                        "tool_history": [],
                    }
                    break

            eval_rec = evaluate_case(case, raw_res or {"error_occurred": True, "final_answer": "[ERROR] unknown"})
            results_by_variant[variant].append(eval_rec)
            with CHECKPOINT_PATH.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps({"variant": variant, "id": case["id"], "result": eval_rec}, ensure_ascii=False) + "\n")
            print(
                f"   -> {'PASS' if eval_rec['overall_success'] else 'FAIL'} | "
                f"Acc={eval_rec['accuracy_pass']} | Comp={eval_rec['compliance_pass']} | "
                f"SymPy={eval_rec['sympy_used']} | Refl={eval_rec['reflection_count']} | "
                f"Latency={eval_rec['latency_sec']}s",
                flush=True,
            )
            if delay > 0:
                time.sleep(delay)

    summary = {
        "model": f"{cfg['provider']}/{cfg['model_name']}",
        "before_hw2_baseline": summarize_variant(results_by_variant["baseline"]),
        "after_hw4_enhanced": summarize_variant(results_by_variant["enhanced"]),
    }
    OUT_JSON_PATH.write_text(
        json.dumps({"summary": summary, "details": results_by_variant}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    b = summary["before_hw2_baseline"]
    e = summary["after_hw4_enhanced"]
    md = [
        "# HW4 期末基準測試結果表（斷點續跑版）",
        "",
        f"* 測試模型：`{summary['model']}`（共 {len(dataset)} 題）",
        "",
        "| 指標 | Baseline | Enhanced | 差異 |",
        "| :--- | :---: | :---: | :---: |",
        f"| 準確性 (Accuracy) | {b['accuracy_rate']}% | {e['accuracy_rate']}% | {round(e['accuracy_rate']-b['accuracy_rate'],1):+}% |",
        f"| 有效樣本準確性 (排除錯誤) | {b['valid_accuracy_rate']}% ({b['valid_cases']}) | {e['valid_accuracy_rate']}% ({e['valid_cases']}) | {round(e['valid_accuracy_rate']-b['valid_accuracy_rate'],1):+}% |",
        f"| 合規率 (Compliance) | {b['compliance_rate']}% | {e['compliance_rate']}% | {round(e['compliance_rate']-b['compliance_rate'],1):+}% |",
        f"| 綜合成功率 (Success Rate) | {b['overall_success_rate']}% | {e['overall_success_rate']}% | {round(e['overall_success_rate']-b['overall_success_rate'],1):+}% |",
        f"| 工具成功率 | {b['tool_success_rate']}% | {e['tool_success_rate']}% | {round(e['tool_success_rate']-b['tool_success_rate'],1):+}% |",
        f"| 平均延遲 | {b['avg_latency_sec']} s | {e['avg_latency_sec']} s | {round(e['avg_latency_sec']-b['avg_latency_sec'],2):+} s |",
        f"| 執行錯誤題數 | {b['error_count']} | {e['error_count']} | {e['error_count']-b['error_count']:+} |",
    ]
    OUT_MD_PATH.write_text("\n".join(md), encoding="utf-8")
    print(f"\n已輸出：{OUT_JSON_PATH} 與 {OUT_MD_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HW4 斷點續跑基準測試腳本")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--delay", type=float, default=6.0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    run_benchmark(limit=args.limit, delay=args.delay, resume=not args.no_resume)
