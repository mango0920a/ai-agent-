import json
import unittest

from src.tools import curriculum_rule_lookup, sympy_math_solver


class TestMathSciTools(unittest.TestCase):
    def test_buoyancy_density_and_force(self):
        """測試作業 1 經典浮力題計算"""
        d_res = json.loads(sympy_math_solver.invoke({"expression": "300 / 400", "mode": "evaluate"}))
        self.assertEqual(d_res["status"], "success")
        self.assertAlmostEqual(d_res["numeric_result"], 0.75)

        b_alc = json.loads(sympy_math_solver.invoke({"expression": "400 * 0.6", "mode": "evaluate"}))
        self.assertEqual(b_alc["status"], "success")
        self.assertAlmostEqual(b_alc["numeric_result"], 240.0)

    def test_solve_quadratic_equation(self):
        """測試國二一元二次方程式求解"""
        res = json.loads(
            sympy_math_solver.invoke({"expression": "x**2 - 5*x + 6 = 0", "mode": "solve", "variable": "x"})
        )
        self.assertEqual(res["status"], "success")
        self.assertEqual(set(res["exact_solutions"]), {"2", "3"})

    def test_error_handling_syntax_error(self):
        """測試 Error Handling：自然語言省略乘號 3x 觸發語法錯誤與修正提示"""
        res = json.loads(sympy_math_solver.invoke({"expression": "3x + 5 = 20", "mode": "solve"}))
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["error_type"], "SyntaxError")

    def test_error_handling_zero_division(self):
        """測試 Error Handling：除以零錯誤"""
        res = json.loads(sympy_math_solver.invoke({"expression": "100 / 0", "mode": "evaluate"}))
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["error_type"], "ZeroDivisionError")

    def test_error_handling_security_block(self):
        """測試 Error Handling：惡意程式碼注入攔截"""
        res = json.loads(sympy_math_solver.invoke({"expression": "__import__('os').system('ls')", "mode": "evaluate"}))
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["error_type"], "SecurityViolationError")

    def test_curriculum_lookup_hit(self):
        """測試 108 課綱規則查詢命中"""
        res = json.loads(curriculum_rule_lookup.invoke({"query": "浮力", "grade": "國二"}))
        self.assertEqual(res["status"], "success")
        self.assertGreaterEqual(res["matched_count"], 1)

    def test_curriculum_lookup_miss(self):
        """測試 108 課綱規則查詢未命中時的防超綱回退訊息"""
        res = json.loads(curriculum_rule_lookup.invoke({"query": "量子力學薛丁格方程"}))
        self.assertEqual(res["status"], "not_found")


if __name__ == "__main__":
    unittest.main()
