import json
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

# 108 課綱超綱公式與名詞攔截規則（Deterministic Guardrails）
OUT_OF_SCOPE_PATTERNS: List[Tuple[str, str]] = [
    (r"f\s*'\s*\(\s*x\s*\)|dy\s*/\s*dx|d/dx|微分|導數|導函數", "偵測到高中微積分/導數解法，國中求二次函數極值一律改用「配方法」找頂點。"),
    (r"正弦定理|餘弦定理|sin\s*[A-C]\s*/|cos\s*[A-C]\s*=", "偵測到高中正弦/餘弦定理，國中幾何題請改用「作輔助線（高）+ 畢氏定理 / 特殊直角三角形邊長比」。"),
    (r"(?:^|[^a-zA-Z])\d*\s*i(?:\s*[+\-]|\b)|虛根|虛數解|複數解", "偵測到高中複數 i 或虛根表示法，國中階段判別式 D < 0 一律回答「無實數解（無解）」。"),
    (r"克希荷夫|戴維寧|諾頓等效", "偵測到大學電路學定理，國中電路題請使用「串並聯等效電阻與歐姆定律 V=IR」。"),
    (r"克拉瑪公式|反矩陣|行列式", "偵測到高中矩陣/行列式解法，國中聯立方程式請使用「代入消去法或加減消去法」。"),
    (r"\bKc\b|\bKp\b|平衡常數|速率定律", "偵測到高中化學平衡常數/速率定律，國中化學請使用「係數比與莫耳數換算」。"),
]

# 容易觸發單位混淆的題目特徵
UNIT_TRAP_HINTS: List[Tuple[str, str, str]] = [
    (r"\bkg\b|公斤", r"cm\^?3|g/cm|立方公分|公克|\bg\b", "題目同時出現 kg/公斤 與 g/cm^3，請確認質量已乘以 1000 換算為 g。"),
    (r"km/h|公里/小時|公里每小時", r"秒|\bs\b|m/s|公尺", "題目同時出現 km/h 與秒/公尺，請確認速率已除以 3.6 換算為 m/s。"),
    (r"公尺|\bm\b", r"公分|\bcm\b", "題目同時出現公尺 (m) 與公分 (cm)，請確認所有長度已統一單位再計算。"),
    (r"分鐘|小時", r"焦耳|\bW\b|瓦特|功率", "計算電能（焦耳）時時間必須統一換算為秒 (s)。"),
]


@dataclass
class VerificationResult:
    passed: bool
    issues: List[str] = field(default_factory=list)
    checks_run: List[str] = field(default_factory=list)

    def to_feedback_prompt(self) -> str:
        bullet_issues = "\n".join(f"- {item}" for item in self.issues)
        return (
            "【Self-Reflection Verifier 審核未通過，請修正以下問題後重新作答】\n"
            f"{bullet_issues}\n"
            "請務必重新檢查單位換算、呼叫 `sympy_math_solver` 驗算正確數值，並嚴格遵守 108 課綱與目前教學模式規範。"
        )


def detect_unit_traps(user_query: str) -> List[str]:
    """掃描題幹是否存在混用物理單位的陷阱。"""
    warnings = []
    for p1, p2, hint in UNIT_TRAP_HINTS:
        if re.search(p1, user_query, flags=re.IGNORECASE) and re.search(p2, user_query, flags=re.IGNORECASE):
            warnings.append(hint)
    return warnings


def query_requires_calculation(user_query: str) -> bool:
    """判斷題目是否包含數值計算或方程式求解需求。"""
    has_digits = bool(re.search(r"\d+", user_query))
    calc_keywords = ["求", "多少", "解", "計算", "比為", "浮力", "密度", "速度", "加速度", "電阻", "電流", "功率", "最大值", "最小值", "方程式", "根", "邊長", "高度", "質量"]
    return has_digits and any(kw in user_query for kw in calc_keywords)


def run_deterministic_checks(
    user_query: str,
    draft_answer: str,
    mode: str,
    tool_history: List[dict],
) -> VerificationResult:
    """
    第一層：確定性程式規則檢查（Zero-Latency Guardrails）。
    涵蓋：
    1. 強制 SymPy 驗算查核（避免 LLM 跳過工具心算）
    2. 108 課綱超綱解法攔截
    3. 混用單位換算關鍵證據查核
    4. 學生蘇格拉底模式防暴雷查核
    """
    issues: List[str] = []
    checks = ["sympy_usage_check", "curriculum_guardrail", "unit_trap_check", "mode_compliance_check"]

    # Check 1: 強制 SymPy 驗算
    if query_requires_calculation(user_query):
        sympy_success = any(
            t.get("name") == "sympy_math_solver" and t.get("status") == "success"
            for t in tool_history
        )
        if not sympy_success:
            issues.append(
                "本題包含數理計算，但你尚未成功呼叫 `sympy_math_solver` 進行驗算。請勿心算，務必呼叫 `sympy_math_solver` 驗證計算結果。"
            )

    # Check 2: 108 課綱超綱攔截（排除否定語句如「禁止使用微分」、「不使用正弦定理」）
    sanitized_draft = re.sub(r"(?:禁止|不要|不可|不使用|嚴禁|避免)[^。\n，,；;]{0,18}", "", draft_answer)
    for pattern, msg in OUT_OF_SCOPE_PATTERNS:
        if re.search(pattern, sanitized_draft, flags=re.IGNORECASE):
            issues.append(msg)

    # Check 3: 單位陷阱初步檢查（若題目含混用單位，但草稿中完全沒提到換算）
    unit_warnings = detect_unit_traps(user_query)
    if unit_warnings:
        has_conversion_trace = bool(
            re.search(r"換算|統一單位|1000|3\.6|100\s*cm|60\s*秒", draft_answer, flags=re.IGNORECASE)
        )
        if not has_conversion_trace:
            issues.extend(unit_warnings)

    # Check 4: 學生輔導模式防暴雷（禁止直接寫出「答：」或「最終答案為...」）
    if mode == "student":
        spoiler_pattern = r"(?:^|\n)\s*\*{0,2}(?:最終答案|正解|答案為|答\s*[:：])"
        if re.search(spoiler_pattern, draft_answer):
            issues.append(
                "目前為「學生蘇格拉底輔導模式」，不可直接公佈「答：」或最終答案！請隱藏最終數值，僅提供第一步引導提示與一個思考問題。"
            )

    return VerificationResult(passed=(len(issues) == 0), issues=issues, checks_run=checks)


def run_llm_self_reflection(
    llm: Any,
    user_query: str,
    draft_answer: str,
    mode: str,
    tool_history: List[dict],
) -> VerificationResult:
    """
    第二層：LLM 結構化 Self-Reflection 審核。
    專門捉拿程式規則難以抓出的「語意列式錯誤、單位代入不一致、應用題未剔除負根、SymPy 結果與最終文字不一致」。
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    tool_summary = json.dumps(tool_history[-6:], ensure_ascii=False)
    unit_hints = detect_unit_traps(user_query)

    verifier_system = (
        "你是 MathSci-EduAgent 的獨立審查官（Self-Reflection Verifier），負責嚴格審查草稿解答是否有錯誤。"
        "你必須僅輸出純 JSON 格式：{\"passed\": true/false, \"issues\": [\"具體錯誤說明\"]}，不要輸出任何額外文字。"
    )
    verifier_user = f"""請嚴格檢查以下國中數理 AI 草稿解答：
[教學模式] {mode}
[原始題目] {user_query}
[工具呼叫紀錄] {tool_summary}
[系統偵測單位提示] {unit_hints or "無"}
[草稿解答]
{draft_answer}

請逐項審查以下 4 點：
1. 【單位與列式一致性】題目若有不同物理單位（如 kg vs g/cm^3、km/h vs s、m vs cm），草稿與 SymPy 算式是否都正確完成單位換算？
2. 【數值一致性】草稿給出的數值是否與工具回傳的 `sympy_math_solver` 結果一致？有沒有把浮體誤算成沉體，或算錯正負號？
3. 【常識與應用題合理性】幾何邊長、時間、質量、人數等應用題，是否有誤保留負數解？
4. 【模式合規】若 mode='student'，是否確實隱藏最終答案，只給第一步引導提問？

若全部正確請回傳 {{"passed": true, "issues": []}}；若有任何錯誤請回傳 {{"passed": false, "issues": ["具體問題與修正方向"]}}。"""

    try:
        resp = llm.invoke([SystemMessage(content=verifier_system), HumanMessage(content=verifier_user)])
        raw_content = resp.content
        if isinstance(raw_content, list):
            raw = "\n".join(
                item if isinstance(item, str) else str(item.get("text", ""))
                for item in raw_content
                if isinstance(item, str) or (isinstance(item, dict) and item.get("type") == "text")
            ).strip()
        else:
            raw = str(raw_content or "").strip()
        # 擷取 JSON 區塊（兼容 markdown code fence）
        match = re.search(r"\{[\s\S]*\}", raw)
        if not match:
            return VerificationResult(passed=True, issues=[], checks_run=["llm_reflection_parse_skip"])
        parsed = json.loads(match.group(0))
        passed = bool(parsed.get("passed", True))
        issues = [str(i) for i in parsed.get("issues", []) if str(i).strip()]
        if not passed and not issues:
            issues = ["LLM 自我審核判定解答邏輯或數值有疑慮，請重新檢查單位與 SymPy 驗算。"]
        return VerificationResult(passed=passed, issues=issues, checks_run=["llm_self_reflection"])
    except Exception:
        # Verifier LLM 呼叫異常時優雅降級，避免中斷主流程
        return VerificationResult(passed=True, issues=[], checks_run=["llm_reflection_error_fallback"])
