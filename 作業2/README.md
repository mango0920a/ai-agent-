# MathSci-EduAgent（指定作業 2：可執行之 ReAct + Tool Agent）

本專案承接指定作業 1《MathSci-EduAgent：基於多工具協作與 RAG 之中學數理個人化解題與智慧備課 Agent》之系統規劃，於作業 2 實作可執行的 **ReAct + Tool 雛形系統（MVP）**，並嚴格遵循課程規範以 **Podman Rootless 容器** 封裝部署（外部 LLM Server 獨立運行）。

---

## 1. 系統架構與作業 2 實作範圍

為確保工程迭代清晰（並保留作業 3「強化前 vs. 強化後」的實驗對照空間），作業 2 完成以下核心機制：

* **Agent 流程控制**：使用 `LangGraph` `StateGraph` 實作 ReAct 循環狀態機（`agent` ↔ `tools`），內建最大迭代上限 `MAX_ITERATIONS` 防止無限迴圈。
* **雙教學模式切換**：支援 `--mode teacher`（教師備課詳解與變形題）與 `--mode student`（學生蘇格拉底式第一步引導）。
* **外部工具整合**：實作 `sympy_math_solver`（獨立子行程 + 超時保護 + 錯誤捕捉）與 `curriculum_rule_lookup`（本地 108 課綱 JSON 檢索，作業 3 將升級為 Qdrant Hybrid RAG 與獨立 Verifier 反思節點）。

```text
User Input (CLI)
   │
   ▼
[LangGraph Agent Node (External LLM)] ◄───────────────────┐
   │                                                      │
   ├─ 需要工具? ──► [Tool Node]                           │
   │                  ├─ curriculum_rule_lookup (108課綱)  │ Observation
   │                  └─ sympy_math_solver (SymPy 驗算) ──┘
   │
   └─ 完成推論 ──► Final Output (結構化講義 / 蘇格拉底提示)
```

---

## 2. 系統需求與 Podman 執行步驟

### 2.1 系統需求
* **Podman** 4.x / 5.x（支援 Rootless 模式）
* **外部 LLM Server**：本機 Ollama（如 `qwen2.5:14b` / `qwen2.5:32b`）、OpenAI API 或任何相容 OpenAI API 格式之端點

### 2.2 環境變數設定
複製 `.env.example` 為 `.env`，並填入你的 LLM Server 資訊：

```bash
cp .env.example .env
```

* 若使用本機 **Ollama**（預設）：確保宿主機已啟動 Ollama 並下載模型（例如 `ollama pull qwen2.5:14b`），`.env` 中設定 `OPENAI_BASE_URL=http://host.containers.internal:11434/v1`。
* 若使用 **OpenAI / Gemini API**：將 `.env` 中的 `OPENAI_BASE_URL`、`OPENAI_API_KEY` 與 `MODEL_NAME` 改為對應金鑰與模型即可。

### 2.3 使用 Podman 建置映像檔（Build）

```bash
podman build -t mathsci-eduagent:hw2 -f Containerfile .
```

### 2.4 執行單元測試（驗證 Tool 與 Error Handling）

```bash
podman run --rm --entrypoint python mathsci-eduagent:hw2 -m unittest discover -s tests -v
```

### 2.5 執行 Agent（Run）

**單題測試（教師備課模式，直接印出完整 ReAct Execution Trace）：**

```bash
podman run --rm --env-file .env mathsci-eduagent:hw2 \
  --mode teacher \
  --query "質量 300g、體積 400 cm^3 的實心木塊，分別投入純水（密度 1.0 g/cm^3）與酒精（密度 0.6 g/cm^3）中，所受浮力分別為多少 gw？"
```

**互動式 CLI 模式（學生輔導模式）：**

```bash
podman run --rm -it --env-file .env mathsci-eduagent:hw2 --mode student
```

---

## 3. Tool 定義規格

| Tool 名稱 | 目的 | 輸入（Input） | 輸出（Output） | Error Handling 機制 |
| :--- | :--- | :--- | :--- | :--- |
| **`sympy_math_solver`** | 執行精確代數求解、數值計算與因式分解，消除 LLM 算術幻覺 | `expression: str`（Python/SymPy 算式）、`mode: str`（`evaluate` / `solve` / `simplify`）、`variable: str`（求解變數，預設 `x`） | JSON 字串：`{"status": "success", "exact_result": ..., "numeric_result": ...}` 或錯誤結構 | 1. 攔截危險關鍵字（`__`、`import`、`os.` 等）防範程式碼注入<br>2. 獨立子行程執行並設 5 秒 `TimeoutError` 中斷<br>3. 捕獲 `SyntaxError`、`ZeroDivisionError`、`EmptyInputError`，回傳結構化修正提示供 LLM 自動重試 |
| **`curriculum_rule_lookup`** | 檢索國中 108 課綱允許公式與禁用超綱解法，防止 AI 使用高中微積分或正餘弦定理 | `query: str`（題目關鍵字或單元名稱）、`grade: str`（選填，如 `國二`） | JSON 字串：命中的課綱條目（含 `allowed_formulas`、`forbidden_methods`、`teaching_tip`） | 1. 檔案遺失捕獲 `FileNotFoundError`<br>2. 空字串捕獲 `EmptyQueryError`<br>3. 未命中時回傳 `status: "not_found"` 與預設國中防超綱原則，不中斷流程 |

---

## 4. Agent 執行追蹤（Execution Trace）

以下展示教師備課模式處理作業 1 經典浮力題之完整 ReAct 執行流程（`User Input` → `Decision` → `Tool Call` → `Observation` → `Decision` → `Final Output`）：

```text
========================================================================
[User Input] 質量 300g、體積 400 cm^3 的實心木塊，分別投入純水（密度 1.0 g/cm^3）與酒精（密度 0.6 g/cm^3）中，所受浮力分別為多少 gw？
========================================================================

[Step 1 | Agent Decision -> Tool Call]
  -> Tool: curriculum_rule_lookup
  -> Args: {'query': '浮力', 'grade': '國二'}

[Observation | Tool: curriculum_rule_lookup]
  <- Result: {"status": "success", "matched_count": 1, "rules": [{"id": "PHY-8-01", "grade": "國二", "subject": "理化", "topic": "浮力與密度", "allowed_formulas": ["D = M / V (密度 = 質量 / 體積，常用單位 g/cm^3)", "判別浮沉：若 D_物 < D_液 為浮體；D_物 > D_液 為沉體；D_物 = D_液 可懸浮於液中", "浮體浮力：B = W_物 (物重，單位 gw)", "沉體浮力：B = V_排 * D_液 (排開液體體積 * 液體密度，單位 gw)"], "forbidden_methods": ["禁止使用高中流體力學微積分推導", "禁止跳過密度判斷直接套用單一公式"], "teaching_tip": "看浮力，先比密度判浮沉！浮體看重量 (B = W)，沉體看體積 (B = V_排 * D_液)。"}]}

[Step 2 | Agent Decision -> Tool Call]
  -> Tool: sympy_math_solver
  -> Args: {'expression': '300 / 400', 'mode': 'evaluate'}
  -> Tool: sympy_math_solver
  -> Args: {'expression': '400 * 0.6', 'mode': 'evaluate'}

[Observation | Tool: sympy_math_solver]
  <- Result: {"status": "success", "mode": "evaluate", "input": "300 / 400", "exact_result": "3/4", "numeric_result": 0.75}

[Observation | Tool: sympy_math_solver]
  <- Result: {"status": "success", "mode": "evaluate", "input": "400 * 0.6", "exact_result": "240.000000000000", "numeric_result": 240.0}

[Step 3 | Agent Decision -> Final Output]
------------------------------------------------------------------------
### 核心破題口訣
看浮力，先比密度判浮沉！浮體看重量 ($B = W$)，沉體看體積 ($B = V_{排} 	imes D_{液}$)。

### 標準分步解析（經 SymPy 驗算通過）
1. **計算木塊密度**：$D_{木} = M / V = 300 / 400 = 0.75	ext{ g/cm}^3$。
2. **投入純水中 ($D_{水} = 1.0	ext{ g/cm}^3$)**：因 $0.75 < 1.0$，木塊為**浮體**，故所受浮力等於物重：$B_{水} = W = 300	ext{ gw}$。
3. **投入酒精中 ($D_{酒} = 0.6	ext{ g/cm}^3$)**：因 $0.75 > 0.6$，木塊為**沉體**，完全沒入液面下，排開體積 $V_{排} = 400	ext{ cm}^3$，故所受浮力：$B_{酒} = 400 	imes 0.6 = 240	ext{ gw}$。

**答**：在純水中所受浮力為 **300 gw**，在酒精中所受浮力為 **240 gw**。
------------------------------------------------------------------------
```

---

## 5. 失敗情境分析（Failure Cases）

### Failure Case 1：SymPy 算式語法格式錯誤（省略乘號）
* **失敗狀況**：當使用者輸入「解方程式 3x + 5 = 20」時，LLM 直接將自然語言寫法 `3x + 5 = 20` 傳入 `sympy_math_solver`，工具解析失敗並回傳 `SyntaxError`。
* **失敗原因**：標準數學書寫習慣省略係數與變數之間的乘號（`3x`），但 Python / SymPy 語法要求明確撰寫乘號（`3*x`）。
* **解決方法**：於 `sympy_math_solver` 的 `try-except` 區塊攔截 `SyntaxError / SympifyError`，回傳包含修正指引的結構化錯誤訊息（「請確認乘號使用 `*`，次方使用 `**`」），觸發 LangGraph ReAct 迴圈讓 LLM 在下一輪自動改寫為 `3*x + 5 = 20` 並成功求得 `x = 5`。

### Failure Case 2：物理單位未統一導致語意列式錯誤
* **失敗狀況**：當題目改為「質量 **0.3 kg**、體積 400 cm³ 的木塊投入純水（密度 1.0 g/cm³）」，若 LLM 未先進行單位換算，直接呼叫 `sympy_math_solver(expression="0.3 / 400")`，雖工具運算本身正確（回傳 `0.00075`），但因單位混用導致後續推導完全錯誤。
* **失敗原因**：SymPy 僅負責純數學符號運算，不具備物理量綱（Unit / Dimensional Analysis）驗證能力；若上游 LLM 讀題時忽略單位差異，會產生「Garbage In, Garbage Out」。
* **解決方法**：
  1. 作業 2 短期緩解：於 System Prompt 加入強制「單位統一」前處理指令。
  2. 作業 3 架構強化：引入獨立的 **Self-Reflection Verifier 節點**，專門檢查題幹單位轉換與解答常識合理性，若發現異常則強制退回重算。

### Failure Case 3：課綱關鍵字未命中本地規則庫
* **失敗狀況**：當使用者輸入較冷門的單元（如「槓桿原理與滑輪組」）時，`curriculum_rule_lookup` 因本地 JSON 僅收錄核心單元而回傳 `status: "not_found"`。
* **失敗原因**：作業 2 採精簡關鍵字比對（Keyword Matching）與有限 JSON 規則庫，缺乏語意檢索（Semantic Search）能力。
* **解決方法**：Tool 在未命中時回傳安全的防超綱預設規範避免系統中斷；並規劃於作業 3 替換為 **Qdrant + BGE-M3 Hybrid RAG**，匯入完整國中 108 課綱指標與歷屆會考題庫以大幅提升檢索召回率。

---

## 6. 專案目錄結構

```text
MathSci-EduAgent/
├── Containerfile          # Podman Rootless 容器建置檔
├── README.md              # 專案說明、Tool 定義、Execution Trace 與 Failure Cases
├── requirements.txt       # Python 相依套件清單
├── .env.example           # 外部 LLM Server 連線設定範本
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── agent.py           # LangGraph ReAct Agent 主程式（支援 teacher/student 雙模式與 Trace 輸出）
│   ├── tools.py           # sympy_math_solver 與 curriculum_rule_lookup（含 Error Handling）
│   └── curriculum.json    # 國中 108 課綱規則庫（作業 2 輕量版）
└── tests/
    └── test_tools.py      # Tool 功能與 Error Handling 單元測試
```
