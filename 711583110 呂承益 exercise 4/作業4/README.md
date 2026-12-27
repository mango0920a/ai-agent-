# MathSci-EduAgent（期末專案／指定作業 4 正式版）

**基於 LangGraph 狀態機、SymPy 隔離驗算、加權 108 課綱檢索、Self-Reflection 雙層護欄與 SQLite 長期記憶之中學數理智慧備課與輔導 AI Agent 系統**

本專案整合指定作業 1（專案規劃）、作業 2（ReAct + Tool 雛形）、作業 3（Self-Reflection Verifier + 實驗驗證）並新增 **SQLite 學生弱點長期記憶模組（`src/memory.py`）** 與 **斷點續跑基準測試腳本（`tests/benchmark_hw4.py`）**，採輕量單容器 Podman Rootless 架構部署，確保助教取得專案後可直接建置、執行與驗證。

---

## 1. 系統需求（System Requirements）
* **作業系統**：Linux、macOS 或 Windows（WSL2）
* **容器引擎**：Podman 4.x / 5.x（Rootless 模式；本課程規範除 LLM Server 外須使用 Podman 部署）
* **替代執行環境**：Python 3.11+（若本機免容器快速測試）
* **外部 LLM 服務（擇一）**：
  * Google AI Studio Gemini API Key（預設推薦：`google/gemini-3.5-flash-lite`）
  * 本機 Ollama（如 `qwen2.5:14b`）或 OpenAI API 相容端點

---

## 2. 專案目錄架構
```text
MathSci-EduAgent-HW4/
├── Containerfile                 # Podman Rootless 非 root 容器建置檔
├── README.md                     # 完整安裝、部署、執行、測試與除錯指南
├── requirements.txt              # Python 套件相依清單
├── .env.example                  # 環境變數設定範本（不含真實金鑰）
├── .gitignore                    # 版控排除清單（排除 .env、*.db、__pycache__）
├── data/                         # SQLite 學生弱點記憶持久化掛載目錄
├── src/
│   ├── __init__.py
│   ├── agent.py                  # LangGraph 3 節點狀態機、LLM 抽象層與 CLI 入口
│   ├── tools.py                  # SymPy 子行程隔離驗算 + bigram 加權課綱檢索
│   ├── verifier.py               # 確定性規則護欄 + LLM 結構化自我反思節點
│   ├── memory.py                 # HW4 新增：SQLite 學生長期弱點與對話紀錄記憶庫
│   └── curriculum.json           # 12 筆台灣國中 108 課綱數理規則庫
├── tests/
│   ├── __init__.py
│   ├── test_tools.py             # 16 項核心單元／整合測試（工具 + 檢索 + 護欄 + 記憶）
│   ├── test_dataset_hw3.json     # 12 題針對性基準測試資料集
│   └── benchmark_hw4.py          # 斷點續跑 + 429 退避重試之基準測試腳本
└── documents/
    ├── MathSci-EduAgent_HW4_專案規劃書_正式版.docx
    └── MathSci-EduAgent_HW4_技術報告_正式版.docx
```

---

## 3. 安裝與環境變數設定（Installation & Configuration）

### 3.1 取得專案與建立 `.env`
```bash
git clone <你的_GitHub_Repository_URL>
cd MathSci-EduAgent-HW4
cp .env.example .env
```

### 3.2 環境變數說明（Environment Variables）
| 變數名稱 | 預設值 | 說明 |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `google` | `google`（原生 `ChatGoogleGenerativeAI`）或 `openai`（相容 Ollama/OpenAI） |
| `GOOGLE_API_KEY` | （必填） | Google AI Studio 核發之 Gemini API Key |
| `MODEL_NAME` | `gemini-3.5-flash-lite` | 使用之語言模型名稱（Ollama 可填 `qwen2.5:14b`） |
| `OPENAI_BASE_URL` | `http://host.containers.internal:11434/v1` | `LLM_PROVIDER=openai` 時使用之端點網址 |
| `OPENAI_API_KEY` | `ollama` | `LLM_PROVIDER=openai` 時使用之金鑰 |
| `MAX_ITERATIONS` | `6` | ReAct 工具呼叫最大步數上限（Loop Control） |
| `MAX_REFLECTIONS` | `2` | Self-Reflection Verifier 最大反思退回上限 |
| `ENABLE_LLM_VERIFIER` | `true` | `true` 啟用雙層驗證；`false` 僅啟用零延遲確定性規則護欄 |
| `MEMORY_DB_PATH` | `/app/data/student_memory.db` | SQLite 記憶資料庫檔案路徑 |

---

## 4. 套件相依性（Dependencies）
列於 `requirements.txt`：`langgraph>=0.2.0`、`langchain-core>=0.3.0`、`langchain-openai>=0.2.0`、`langchain-google-genai`、`sympy>=1.13.0`、`python-dotenv>=1.0.1`（`sqlite3`、`multiprocessing`、`unittest` 皆為 Python 標準函式庫）。

---

## 5. 建置容器（Build）
```bash
podman build -t mathsci-eduagent:hw4 -f Containerfile .
```

---

## 6. 執行測試（Test）

### 6.1 執行 16 項核心單元／整合測試（無需 API Key）
```bash
podman run --rm --entrypoint python mathsci-eduagent:hw4 -m unittest discover -s tests -v
```

### 6.2 執行 12 題端到端基準測試（需有效 LLM 金鑰，支援斷點續跑）
```bash
podman run --rm --env-file .env -v ./documents:/app/documents:Z \
  --entrypoint python mathsci-eduagent:hw4 -m tests.benchmark_hw4 --delay 6
```

---

## 7. 執行 Agent（Run）

### 7.1 單題執行：教師備課模式（含長期記憶寫入）
```bash
podman run --rm --env-file .env -v ./data:/app/data:Z mathsci-eduagent:hw4 \
  --mode teacher --student-id demo_stu \
  --query "質量 0.3 kg、體積 400 cm^3 的實心木塊，投入純水(密度 1.0 g/cm^3)與酒精(密度 0.6 g/cm^3)，所受浮力各為多少 gw？"
```

### 7.2 互動模式：學生蘇格拉底式輔導
```bash
podman run --rm -it --env-file .env -v ./data:/app/data:Z mathsci-eduagent:hw4 \
  --mode student --student-id demo_stu
```

### 7.3 檢視學生長期弱點畫像（SQLite 記憶查詢）
```bash
podman run --rm -v ./data:/app/data:Z mathsci-eduagent:hw4 \
  --student-id demo_stu --show-memory
```

---

## 8. 預期輸出範例（Expected Output）
* **單元測試預期輸出**：終端機列出 16 項測試皆為 `ok`，結尾顯示 `Ran 16 tests in ...s` 與 `OK`。
* **Agent 執行預期輸出**：依序印出 `[Step 1 | Agent Decision -> Tool Call]`（呼叫 `curriculum_rule_lookup` 與 `sympy_math_solver`）、`[Observation]`、`[Self-Reflection Verifier] 狀態：PASS（驗證通過）`、結構化教學回覆，以及 `[執行統計] variant=enhanced | topic=PHY-8-01 | latency=...s | llm_calls=... | reflections=...`。

---

## 9. 除錯建議（Troubleshooting）
| 常見問題與錯誤訊息 | 可能原因 | 解決方式 |
| :--- | :--- | :--- |
| `400 Function call is missing a thought_signature` | 以 OpenAI 相容端點呼叫新版 Gemini 多輪工具 | 確認 `.env` 中 `LLM_PROVIDER=google` 並安裝 `langchain-google-genai`，自動切換原生介面 |
| `404 models/gemini-2.5-flash is no longer available` | 舊版模型對新帳號下線 | 將 `MODEL_NAME` 改為 `gemini-3.5-flash-lite`（或帳號目前可用模型） |
| `429 RESOURCE_EXHAUSTED` | 觸發免費層每分鐘請求上限 | 使用 `benchmark_hw4.py --delay 10`（支援斷點續跑），或設 `ENABLE_LLM_VERIFIER=false` |
| `No module named tests.benchmark_hw4` | 環境其他套件遮蔽無 `__init__.py` 之命名空間 | 確認專案內保留 `tests/__init__.py`，並加上 `PYTHONPATH=.` |
| Podman 掛載 `./data` 出現 `Permission denied` | Rootless 容器 UID 對應或 SELinux 限制 | 掛載參數加上 `:Z`（如 `-v ./data:/app/data:Z`），必要時執行 `chmod 777 ./data` |
| `400 Please pass a valid API key` | 未設定金鑰、誤貼其他平台金鑰或前後含引號 | 至 Google AI Studio 複製完整金鑰填入 `.env` 之 `GOOGLE_API_KEY` |
