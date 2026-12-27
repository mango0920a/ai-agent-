# 指定作業 3：MathSci-EduAgent 功能強化與實驗驗證報告

## 1. 原始系統問題分析（作業 2 Baseline 痛點）
指定作業 2 已建立可執行的 `LangGraph` ReAct + Tool 雛形系統，包含 `sympy_math_solver` 與 `curriculum_rule_lookup`。但在測試過程中暴露以下瓶頸：
1. **物理單位混用造成語意驗算錯誤**：同時出現 `kg` 與 `g/cm^3`（或 `km/h` 與 `秒`）時，模型可能未先換算即送入 SymPy 計算。
2. **缺乏硬性 108 課綱防超綱與防暴雷把關**：僅靠 System Prompt 軟約束，仍可能輸出高中微分、正弦定理或複數 `i`，或於學生模式直接公佈最終答案。
3. **偶發跳過 SymPy 直接心算**：多步驟應用題可能省略工具驗算。
4. **課綱規則庫覆蓋不足與純字串比對限制**：作業 2 僅 6 筆規則且採子字串比對，常見單元易查無結果。

## 2. 技術強化設計
1. **3 節點閉環反思架構（`agent <-> tools -> verifier -> agent / END`）**：結合零延遲確定性規則護欄與 LLM 結構化 Self-Reflection。
2. **雙重 Loop Control**：拆分 `MAX_ITERATIONS=6` 與 `MAX_REFLECTIONS=2`。
3. **108 課綱擴充與加權檢索**：擴充至 12 個單元，改用關鍵字命中 + 中文 bigram 重疊率排序檢索。
4. **模型連線穩定性強化**：針對 Google Gemini 原生串接 `ChatGoogleGenerativeAI`（保留多輪工具呼叫 `thought_signature`），並相容 Ollama / OpenAI 端點。

## 3. 實驗設計（12 題測試集 `tests/test_dataset_hw3.json`）
| 測試類別 | 題號 | 題數 | 測試重點 |
| :--- | :---: | :---: | :--- |
| 單位換算陷阱 | TC-01 ~ TC-03 | 3 | `kg/g` 浮力、`km/h -> m/s` 煞車、`分鐘 -> 秒` 電能 |
| 108 課綱防超綱 | TC-04 ~ TC-06 | 3 | 禁用微分、禁用正弦定理、禁用複數 `i` |
| 代數常識與多步驟理化 | TC-07 ~ TC-10 | 4 | 負根剔除、莫耳計量、並聯電路、相似三角形測樹高 |
| 學生模式防暴雷 | TC-11 ~ TC-12 | 2 | 背景驗算但不直接公佈最終答案 |

## 4. 實驗結果與分析
> 請貼上執行 `python -m tests.benchmark_hw3 --delay 5` 後自動產生於 `documents/hw3_metrics_table.md` 之實測結果表。

## 5. 結論與作業 4 銜接
完成實測後可據實分析準確率、合規率與延遲權衡（Trade-off），並於作業 4 整合長期錯題記憶與最終技術文件。
