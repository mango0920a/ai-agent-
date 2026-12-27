import json
import tempfile
import unittest
from pathlib import Path

from src.memory import StudentMemoryStore, extract_primary_topic
from src.tools import curriculum_rule_lookup, lookup_curriculum_rules_ranked, sympy_math_solver
from src.verifier import detect_unit_traps, run_deterministic_checks


class TestMathSciEduAgentHW4(unittest.TestCase):
    # === 工具與錯誤處理測試（UT-01 ~ UT-05） ===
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

    # === 課綱加權檢索測試（UT-06 ~ UT-07） ===
    def test_ranked_curriculum_lookup_semantic_hit(self):
        res = lookup_curriculum_rules_ranked("汽車時速 72 公里煞車 4 秒停下來", grade="")
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["rules"][0]["id"], "PHY-9-02")

        res2 = lookup_curriculum_rules_ranked("陽光下影子測量大樹高度")
        self.assertEqual(res2["status"], "success")
        self.assertEqual(res2["rules"][0]["id"], "MATH-9-02")

    def test_curriculum_lookup_miss(self):
        res = json.loads(curriculum_rule_lookup.invoke({"query": "量子力學薛丁格方程"}))
        self.assertEqual(res["status"], "not_found")

    # === Verifier 確定性護欄測試（UT-08 ~ UT-12） ===
    def test_verifier_catches_missing_sympy_call(self):
        res = run_deterministic_checks(
            user_query="質量 300g、體積 400 cm^3 的木塊密度是多少？",
            draft_answer="密度為 300 / 400 = 0.75 g/cm^3。",
            mode="teacher",
            tool_history=[],
        )
        self.assertFalse(res.passed)
        self.assertTrue(any("sympy_math_solver" in i for i in res.issues))

    def test_verifier_catches_out_of_scope_calculus(self):
        res = run_deterministic_checks(
            user_query="求二次函數 y = -2x^2 + 8x + 3 的最大值",
            draft_answer="對 y 微分得 f'(x) = -4x + 8 = 0，故 x = 2 時有最大值 11。",
            mode="teacher",
            tool_history=[{"name": "sympy_math_solver", "status": "success"}],
        )
        self.assertFalse(res.passed)
        self.assertTrue(any("微積分" in i for i in res.issues))

    def test_verifier_catches_unit_trap(self):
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
        res = run_deterministic_checks(
            user_query="解 x^2 - 7x + 12 = 0，可以提示我怎麼開始嗎？",
            draft_answer="這題很簡單！\n答：x = 3 或 4。",
            mode="student",
            tool_history=[{"name": "sympy_math_solver", "status": "success"}],
        )
        self.assertFalse(res.passed)
        self.assertTrue(any("蘇格拉底" in i for i in res.issues))

    def test_verifier_passes_valid_teacher_solution(self):
        res = run_deterministic_checks(
            user_query="質量 0.3 kg、體積 400 cm^3 的木塊投入密度 1.0 g/cm^3 純水中，浮力多少？",
            draft_answer="Step 1. 先將質量統一單位換算：0.3 kg = 0.3 * 1000 = 300 g。\nStep 2. 密度 D = 300 / 400 = 0.75 g/cm^3 < 1.0，為浮體，故浮力為 300 gw。",
            mode="teacher",
            tool_history=[{"name": "sympy_math_solver", "status": "success"}],
        )
        self.assertTrue(res.passed)

    # === HW4 新增：SQLite 學生長期弱點記憶測試（UT-13 ~ UT-16） ===
    def test_memory_records_and_ranks_weakness(self):
        with tempfile.TemporaryDirectory() as td:
            store = StudentMemoryStore(Path(td) / "mem.db")
            store.record_interaction("stu_01", "student", "浮力怎麼判別", "PHY-8-01", "浮力與密度", True, 0, [])
            store.record_interaction("stu_01", "student", "二次函數極值", "MATH-9-01", "二次函數與圖形極值", False, 1, ["偵測到微分"])
            profile = store.get_weakness_profile("stu_01")
            self.assertEqual(len(profile), 2)
            # 觸發反思未通過之單元應自動獲得較高弱點權重（1+2=3 > 1）
            self.assertEqual(profile[0]["topic_id"], "MATH-9-01")
            self.assertEqual(profile[0]["weakness_score"], 3)
            self.assertEqual(profile[1]["weakness_score"], 1)

    def test_memory_builds_context_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            store = StudentMemoryStore(Path(td) / "mem.db")
            self.assertEqual(store.build_memory_context("empty_stu"), "")
            store.record_interaction("stu_02", "teacher", "煞車距離", "PHY-9-02", "直線運動、加速度與 v-t 圖", True, 0, [])
            ctx = store.build_memory_context("stu_02")
            self.assertIn("PHY-9-02", ctx)
            self.assertIn("學生長期學習畫像", ctx)

    def test_memory_recent_interactions_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            store = StudentMemoryStore(Path(td) / "mem.db")
            store.record_interaction("stu_A", "teacher", "題目A", "PHY-8-01", "浮力與密度", True, 0, [])
            store.record_interaction("stu_B", "student", "題目B", "MATH-8-01", "一元二次方程式", True, 0, [])
            rec_a = store.get_recent_interactions("stu_A")
            self.assertEqual(len(rec_a), 1)
            self.assertEqual(rec_a[0]["query"], "題目A")

    def test_extract_primary_topic_from_tool_history(self):
        payload = json.dumps({"status": "success", "rules": [{"id": "PHY-8-01", "topic": "浮力與密度"}]}, ensure_ascii=False)
        tid, tname = extract_primary_topic([{"name": "curriculum_rule_lookup", "status": "success", "full_content": payload}])
        self.assertEqual(tid, "PHY-8-01")
        self.assertEqual(tname, "浮力與密度")


if __name__ == "__main__":
    unittest.main()
