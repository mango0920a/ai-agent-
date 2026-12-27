import json
import multiprocessing
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import sympy as sp
from langchain_core.tools import tool

# 禁止在數學運算字串中出現的危險關鍵字（基礎防護，配合 Podman Rootless 隔離）
FORBIDDEN_TOKENS = [
    "__",
    "import",
    "open(",
    "exec(",
    "eval(",
    "os.",
    "sys.",
    "subprocess",
    "lambda",
    "compile(",
    "globals(",
    "locals(",
]

CURRICULUM_PATH = Path(__file__).parent / "curriculum.json"


def _sympy_worker(mode: str, expression: str, variable: str, result_queue: multiprocessing.Queue) -> None:
    """在獨立子行程中執行 SymPy 運算，以支援超時中斷與錯誤隔離。"""
    try:
        local_symbols: Dict[str, Any] = {
            name: sp.Symbol(name, real=True)
            for name in ["x", "y", "z", "t", "v", "a", "m", "M", "V", "D", "B", "W", "I", "R", "P", "n", "h", "s", "S"]
        }
        safe_namespace: Dict[str, Any] = {
            **local_symbols,
            "Eq": sp.Eq,
            "sqrt": sp.sqrt,
            "Rational": sp.Rational,
            "pi": sp.pi,
            "Abs": sp.Abs,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
        }

        if mode == "evaluate":
            parsed = sp.sympify(expression, locals=safe_namespace)
            exact = sp.simplify(parsed)
            if exact.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
                raise ZeroDivisionError("計算結果出現無窮大或未定義數值（可能發生除以零）。")
            numeric = float(exact.evalf()) if exact.is_number else str(exact)
            result_queue.put({
                "status": "success",
                "mode": mode,
                "input": expression,
                "exact_result": str(exact),
                "numeric_result": round(numeric, 6) if isinstance(numeric, float) else numeric,
            })

        elif mode == "solve":
            target_var = sp.Symbol(variable.strip() or "x", real=True)
            safe_namespace[target_var.name] = target_var

            if "=" in expression and "Eq(" not in expression:
                parts = expression.split("=")
                if len(parts) != 2:
                    raise SyntaxError("方程式格式錯誤：僅允許單一等號 '='，或請使用 Eq(左式, 右式)。")
                lhs = sp.sympify(parts[0], locals=safe_namespace)
                rhs = sp.sympify(parts[1], locals=safe_namespace)
                equation = sp.Eq(lhs, rhs)
            else:
                equation = sp.sympify(expression, locals=safe_namespace)

            solutions = sp.solve(equation, target_var)
            exact_sols = [str(s) for s in solutions]
            numeric_sols = [round(float(s.evalf()), 6) if s.is_number else str(s) for s in solutions]
            result_queue.put({
                "status": "success",
                "mode": mode,
                "input": expression,
                "variable": target_var.name,
                "exact_solutions": exact_sols,
                "numeric_solutions": numeric_sols,
            })

        elif mode == "simplify":
            parsed = sp.sympify(expression, locals=safe_namespace)
            simplified = sp.simplify(parsed)
            factored = sp.factor(parsed)
            result_queue.put({
                "status": "success",
                "mode": mode,
                "input": expression,
                "simplified": str(simplified),
                "factored": str(factored),
            })

        else:
            result_queue.put({
                "status": "error",
                "error_type": "InvalidModeError",
                "message": f"不支援的 mode='{mode}'。請使用 'evaluate'、'solve' 或 'simplify'。",
            })

    except ZeroDivisionError as exc:
        result_queue.put({
            "status": "error",
            "error_type": "ZeroDivisionError",
            "message": f"數學運算錯誤（除以零）：{exc}",
        })
    except (SyntaxError, sp.SympifyError) as exc:
        result_queue.put({
            "status": "error",
            "error_type": "SyntaxError",
            "message": (
                f"算式語法解析失敗：{exc}。請確認乘號使用 '*'（例如 3*x 而非 3x），"
                "次方使用 '**'（例如 x**2），方程式使用 'lhs = rhs' 或 'Eq(lhs, rhs)'。"
            ),
        })
    except Exception as exc:
        result_queue.put({
            "status": "error",
            "error_type": type(exc).__name__,
            "message": f"SymPy 執行失敗：{exc}",
        })


@tool
def sympy_math_solver(expression: str, mode: str = "evaluate", variable: str = "x") -> str:
    """
    使用 Python SymPy 進行精確數學與理化符號/數值驗算，消除 LLM 算術幻覺。

    Args:
        expression: Python/SymPy 格式之算式或方程式。
                    - 乘號必須明確寫出 '*'（如 '3*x + 5 = 20'）
                    - 次方使用 '**'（如 'x**2 - 5*x + 6 = 0'）
                    - 支援基礎數值算式，如 '300 / 400'、'400 * 0.6'
        mode: 運算模式，可選 'evaluate'（數值/算式求值）、'solve'（解方程式）、'simplify'（化簡與因式分解）。
        variable: 當 mode='solve' 時欲求解的未知數名稱（預設為 'x'）。

    Returns:
        JSON 字串，包含 status ('success' 或 'error') 及精確計算結果或錯誤修正建議。
    """
    if not expression or not expression.strip():
        return json.dumps(
            {
                "status": "error",
                "error_type": "EmptyInputError",
                "message": "expression 不可為空，請傳入有效的數學算式或方程式。",
            },
            ensure_ascii=False,
        )

    lowered = expression.lower()
    for token in FORBIDDEN_TOKENS:
        if token in lowered:
            return json.dumps(
                {
                    "status": "error",
                    "error_type": "SecurityViolationError",
                    "message": f"偵測到不允許的運算關鍵字 '{token}'，已拒絕執行。",
                },
                ensure_ascii=False,
            )

    ctx = multiprocessing.get_context("spawn") if os.name == "nt" else multiprocessing.get_context("fork")
    result_queue: multiprocessing.Queue = ctx.Queue()
    proc = ctx.Process(target=_sympy_worker, args=(mode, expression, variable, result_queue))
    proc.start()
    proc.join(timeout=5.0)

    if proc.is_alive():
        proc.terminate()
        proc.join()
        return json.dumps(
            {
                "status": "error",
                "error_type": "TimeoutError",
                "message": "SymPy 運算超過 5 秒上限，已強制中止。請簡化算式後重試。",
            },
            ensure_ascii=False,
        )

    if result_queue.empty():
        return json.dumps(
            {
                "status": "error",
                "error_type": "ExecutionError",
                "message": "SymPy 子行程異常結束，未回傳任何結果。",
            },
            ensure_ascii=False,
        )

    return json.dumps(result_queue.get(), ensure_ascii=False)


def _extract_ngrams(text: str) -> set[str]:
    """提取中文字元 bigram 與英文/數字詞元，支援語意相近之加權檢索。"""
    cleaned = re.sub(r"\s+", " ", text.lower()).strip()
    tokens = set(re.findall(r"[a-z0-9_\^\-\.]+", cleaned))
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", cleaned)
    for run in cjk_runs:
        if len(run) == 1:
            tokens.add(run)
        else:
            for i in range(len(run) - 1):
                tokens.add(run[i : i + 2])
    return tokens


def _score_rule(query: str, rule: Dict[str, Any]) -> float:
    """結合關鍵字精準命中與字元 bigram 重疊率計算課綱相關度分數。"""
    q_lower = query.lower()
    score = 0.0

    # 1. 關鍵字與主題直接命中（高權重）
    topic = rule.get("topic", "").lower()
    if topic and (topic in q_lower or q_lower in topic):
        score += 5.0

    for kw in rule.get("keywords", []):
        kw_l = kw.lower()
        if kw_l in q_lower:
            score += 3.0
        elif len(q_lower) >= 2 and q_lower in kw_l:
            score += 2.0

    # 2. 中文 bigram 與公式詞元重疊分數（提升未精準輸入關鍵字時的召回率）
    q_grams = _extract_ngrams(q_lower)
    doc_text = " ".join(
        [
            rule.get("topic", ""),
            rule.get("subject", ""),
            " ".join(rule.get("keywords", [])),
            " ".join(rule.get("allowed_formulas", [])),
            rule.get("teaching_tip", ""),
        ]
    )
    doc_grams = _extract_ngrams(doc_text)
    if q_grams and doc_grams:
        overlap = len(q_grams & doc_grams)
        score += (overlap / len(q_grams)) * 4.0

    return round(score, 3)


def lookup_curriculum_rules_ranked(query: str, grade: str = "", top_k: int = 2) -> Dict[str, Any]:
    """供 Agent 工具與離線單元測試共用的排序檢索核心邏輯。"""
    if not CURRICULUM_PATH.exists():
        return {
            "status": "error",
            "error_type": "FileNotFoundError",
            "message": f"找不到課綱資料檔：{CURRICULUM_PATH}",
        }

    with CURRICULUM_PATH.open("r", encoding="utf-8") as f:
        rules: List[Dict[str, Any]] = json.load(f)

    q = query.strip()
    if not q:
        return {
            "status": "error",
            "error_type": "EmptyQueryError",
            "message": "查詢關鍵字不可為空。",
        }

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for rule in rules:
        if grade and grade.strip() and rule.get("grade") != grade.strip():
            continue
        s = _score_rule(q, rule)
        if s >= 1.2:
            scored.append((s, rule))

    # 若指定年級查無結果，放寬年級條件再檢索一次（避免使用者或 LLM 誤判年級）
    fallback_relaxed = False
    if not scored and grade and grade.strip():
        fallback_relaxed = True
        for rule in rules:
            s = _score_rule(q, rule)
            if s >= 1.5:
                scored.append((s, rule))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_matches = [{**rule, "relevance_score": score} for score, rule in scored[:top_k]]

    if not top_matches:
        return {
            "status": "not_found",
            "query": q,
            "message": "本地課綱規則庫未命中相關單元。請嚴守台灣國中 108 課綱範圍，禁止使用高中微積分、複數或正餘弦定理。",
        }

    return {
        "status": "success",
        "matched_count": len(top_matches),
        "grade_filter_relaxed": fallback_relaxed,
        "rules": top_matches,
    }


@tool
def curriculum_rule_lookup(query: str, grade: str = "") -> str:
    """
    查詢台灣國中 108 課綱數理單元規範、允許公式、單位檢查點與禁用超綱解法（HW3 加權排序檢索版）。

    Args:
        query: 題目關鍵字、題幹描述或單元名稱（例如 '浮力'、'煞車 公里每小時'、'二次函數極值'、'影子測樹高'）。
        grade: 選填，指定年級篩選，如 '國一'、'國二'、'國三'。

    Returns:
        JSON 字串，包含最相關的 108 課綱規則、允許公式、單位檢查清單與禁用超綱解法。
    """
    try:
        result = lookup_curriculum_rules_ranked(query=query, grade=grade, top_k=2)
        return json.dumps(result, ensure_ascii=False)
    except Exception as exc:
        return json.dumps(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "message": f"課綱查詢失敗：{exc}",
            },
            ensure_ascii=False,
        )
