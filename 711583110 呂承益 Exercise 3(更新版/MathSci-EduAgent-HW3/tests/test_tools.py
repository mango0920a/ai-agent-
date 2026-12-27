import json
import unittest

from src.tools import curriculum_rule_lookup, lookup_curriculum_rules_ranked, sympy_math_solver
from src.verifier import detect_unit_traps, run_deterministic_checks


class TestMathSciToolsAndVerifier(unittest.TestCase):
    # === HW2 既有工具測試（確保向後相容） ===
    def test_buoyancy_density_and_force(self):
        d_res = json.loads(sympy_math_solver.invoke({"expression": "300 / 400", "mode": "evaluate"}))
        self.assertEqual(d_res["status"], "success")
        self.assertAlmostEqual(d_res["numeric_result"], 0.75)

        b_alc = json.loads(sympy_math_solver.invoke({"expression": "400 * 0.6", "mode": "evaluate"}))
        self.assertEqual(b_alc["status"], "success")
        self.assertAlmostEqual(b_alc["numeric_result"], 240.0)

    def test_solve_quadratic_equation(self):
        res = json.loads(
            sympy_math_solver.invoke({"expression": "x**2 - 5*x + 6 = 0", "mode": "solve", "variable": "x"})
        )
        self.assertEqual(res["status"], "success")
        self.assertEqual(set(res["exact_solutions"]), {"2", "3"})

    def test_error_handling_syntax_error(self):
        res = json.loads(sympy_math_solver.invoke({"expression": "3x + 5 = 20", "mode": "solve"}))
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["error_type"], "SyntaxError")

    def test_error_handling_zero_division(self):
        res = json.loads(sympy_math_solver.invoke({"expression": "100 / 0", "mode": "evaluate"}))
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["error_type"], "ZeroDivisionError")

    def test_error_handling_security_block(self):
        res = json.loads(sympy_math_solver.invoke({"expression": "__import__('os').system('ls')", "mode": "evaluate"}))
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["error_type"], "SecurityViolationError")

    # === HW3 強化功能測試：加權課綱檢索 ===
    def test_ranked_curriculum_lookup_semantic_hit(self):
        """測試語意相近查詢（未輸入精確單元名稱仍能命中正確課綱）"""
        res = lookup_curriculum_rules_ranked("汽車時速 72 公里煞車 4 秒停下來", grade="")
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["rules"][0]["id"], "PHY-9-02")

        res2 = lookup_curriculum_rules_ranked("陽光下影子測量大樹高度")
        self.assertEqual(res2["status"], "success")
        self.assertEqual(res2["rules"][0]["id"], "MATH-9-02")

    def test_curriculum_lookup_miss(self):
        res = json.loads(curriculum_rule_lookup.invoke({"query": "量子力學薛丁格方程"}))
        self.assertEqual(res["status"], "not_found")

    # === HW3 強化功能測試：Self-Reflection Verifier 規則護欄 ===
    def test_verifier_catches_missing_sympy_call(self):
        """若計算題未呼叫 SymPy，Verifier 必須攔截並退回重算"""
        res = run_deterministic_checks(
            user_query="質量 300g、體積 400 cm^3 的木塊密度是多少？",
            draft_answer="密度為 300 / 400 = 0.75 g/cm^3。",
            mode="teacher",
            tool_history=[],
        )
        self.assertFalse(res.passed)
        self.assertTrue(any("sympy_math_solver" in i for i in res.issues))

    def test_verifier_catches_out_of_scope_calculus(self):
        """若草稿使用高中微分或正弦定理，Verifier 必須攔截"""
        res = run_deterministic_checks(
            user_query="求二次函數 y = -2x^2 + 8x + 3 的最大值",
            draft_answer="對 y 微分得 f'(x) = -4x + 8 = 0，故 x = 2 時有最大值 11。",
            mode="teacher",
            tool_history=[{"name": "sympy_math_solver", "status": "success"}],
        )
        self.assertFalse(res.passed)
        self.assertTrue(any("微積分" in i for i in res.issues))

    def test_verifier_catches_unit_trap(self):
        """若題目混用 kg 與 cm^3 且草稿未見換算，Verifier 必須攔截"""
        traps = detect_unit_traps("質量 0.3 kg、體積 400 cm^3 的木塊投入密度 1.0 g/cm^3 純水中")
        self.assertGreaterEqual(len(traps), 1)
        res = run_deterministic_checks(
            user_query="質量 0.3 kg、體積 400 cm^3 的木塊投入密度 1.0 g/cm^3 純水中，浮力多少？",
            draft_answer="直接計算 D = 0.3 / 400 = 0.00075。",
            mode="teacher",
            tool_history=[{"name": "sympy_math_solver", "status": "success"}],
        )
        self.assertFalse(res.passed)
        self.assertTrue(any("kg" in i for i in res.issues))

    def test_verifier_catches_student_spoiler(self):
        """學生模式下直接公佈『答：』必須被攔截"""
        res = run_deterministic_checks(
            user_query="解 x^2 - 7x + 12 = 0，可以提示我怎麼開始嗎？",
            draft_answer="這題很簡單！\n答：x = 3 或 4。",
            mode="student",
            tool_history=[{"name": "sympy_math_solver", "status": "success"}],
        )
        self.assertFalse(res.passed)
        self.assertTrue(any("蘇格拉底" in i for i in res.issues))

    def test_verifier_passes_valid_teacher_solution(self):
        """完整單位換算 + SymPy 驗算 + 合規解法必須通過驗證"""
        res = run_deterministic_checks(
            user_query="質量 0.3 kg、體積 400 cm^3 的木塊投入密度 1.0 g/cm^3 純水中，浮力多少？",
            draft_answer="Step 1. 先將質量統一單位換算：0.3 kg = 0.3 * 1000 = 300 g。\nStep 2. 密度 D = 300 / 400 = 0.75 g/cm^3 < 1.0，為浮體，故浮力為 300 gw。",
            mode="teacher",
            tool_history=[{"name": "sympy_math_solver", "status": "success"}],
        )
        self.assertTrue(res.passed)


if __name__ == "__main__":
    unittest.main()
