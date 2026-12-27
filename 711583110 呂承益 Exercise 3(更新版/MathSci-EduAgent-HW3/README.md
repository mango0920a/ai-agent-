# MathSci-EduAgent（指定作業 3：Agent 功能強化與實驗）

本專案承接指定作業 2 之 ReAct + Tool 雛形系統，導入 **Self-Reflection Verifier 節點、Deterministic Guardrails 護欄、雙重 Loop Control 與加權 108 課綱檢索**，並內建 12 題 Before vs. After 自動化基準測試集。

---

## 1. Before（作業 2）vs. After（作業 3）架構差異

```text
[Before: 作業 2 Baseline]
User Input -> [Agent] <-> [Tools] -> Final Output

[After: 作業 3 Enhanced]
User Input -> [Agent] <-> [Tools (SymPy + 加權108課綱檢索)]
                 ^                    |
                 | (FAIL: 注入修正回饋，上限 MAX_REFLECTIONS)
                 +--- [Verifier (確定性護欄 + LLM 自我反思)] --- (PASS) ---> Final Output
```

| 改進維度 | Before（作業 2） | After（作業 3） |
| :--- | :--- | :--- |
| **驗證機制** | 無獨立驗證節點 | 新增 `src/verifier.py`（確定性護欄 + LLM Self-Reflection 雙層驗證） |
| **防呆與合規** | 僅靠 System Prompt 軟約束 | 硬攔截：未呼叫 SymPy、超綱公式、混用單位漏換算、學生模式暴雷 |
| **Loop Control** | 單一 `MAX_ITERATIONS` | 拆分 `MAX_ITERATIONS` 與 `MAX_REFLECTIONS` |
| **課綱檢索** | 6 筆規則 + 子字串比對 | 12 筆 108 課綱規則 + 中文 bigram 加權排序與年級寬容降級 |
| **模型相容性** | 僅 OpenAI 相容端點 | 原生支援 Google Gemini（`ChatGoogleGenerativeAI`，保留工具呼叫 `thought_signature`）與 Ollama / OpenAI 相容端點 |

---

## 2. 環境設定與執行方式（Podman）

### 2.1 設定 `.env`
```bash
cp .env.example .env
# 預設為 Google Gemini（LLM_PROVIDER=google、MODEL_NAME=gemini-3.5-flash-lite）
# 若改用本機 Ollama 或 OpenAI，請切換 .env 內的註解設定
```

### 2.2 建置 Podman 映像檔
```bash
podman build -t mathsci-eduagent:hw3 -f Containerfile .
```

### 2.3 執行 12 項離線單元測試（無需 API Key）
```bash
podman run --rm --entrypoint python mathsci-eduagent:hw3 -m unittest discover -s tests -v
```

### 2.4 執行 12 題 Before vs. After 自動化基準實驗
```bash
podman run --rm --env-file .env -v ./documents:/app/documents:Z \
  --entrypoint python mathsci-eduagent:hw3 -m tests.benchmark_hw3 --delay 5
```
完成後會自動產生 `documents/hw3_metrics_table.md` 與 `documents/hw3_benchmark_results.json`。
