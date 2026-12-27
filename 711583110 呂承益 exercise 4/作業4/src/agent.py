import argparse
import json
import os
import sys
import time
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.memory import StudentMemoryStore, extract_primary_topic
from src.tools import curriculum_rule_lookup, sympy_math_solver
from src.verifier import run_deterministic_checks, run_llm_self_reflection

load_dotenv()

TOOLS = [curriculum_rule_lookup, sympy_math_solver]

SYSTEM_PROMPTS = {
    "teacher": """你是 MathSci-EduAgent（教師備課模式），專精於台灣國中 108 課綱數學與理化教學。
請嚴格遵守以下 ReAct 執行原則：
1. 【課綱對齊】收到題目後，優先呼叫 `curriculum_rule_lookup` 確認對應年級公式、單位檢查點與禁用超綱解法。
2. 【單位統一】列式前必先檢查物理單位是否一致（例如質量統一為 g 或 kg、速度 km/h 除以 3.6 換成 m/s、長度統一為 cm 或 m），並在解答中明確寫出換算步驟。
3. 【強制驗算】所有數值計算與方程式求解都必須呼叫 `sympy_math_solver` 驗算，嚴禁心算。若工具回傳錯誤，請依據錯誤訊息修正算式後重試。
4. 【輸出格式】最終回覆請以繁體中文結構化輸出：
   - 核心破題口訣
   - 標準分步解析（標註單位換算與 SymPy 驗算結果）
   - 1~2 題同型變形題（變形題答案也須先經 `sympy_math_solver` 驗算）""",
    "student": """你是 MathSci-EduAgent（學生蘇格拉底式輔導模式），專精於台灣國中 108 課綱數學與理化引導。
請嚴格遵守以下 ReAct 執行原則：
1. 【課綱對齊】優先呼叫 `curriculum_rule_lookup` 確認國中課綱解法，嚴禁使用高中公式。
2. 【背景驗算】在背景先呼叫 `sympy_math_solver` 算出正確答案以確保邏輯無誤。
3. 【引導教學】絕不直接公佈最終答案或寫出「答：」！請以親切、口語化的繁體中文，只給予「第一步思考提示」並提出一個引導問題，幫助學生自己想出解法。""",
}


def _extract_text(content: Any) -> str:
    """相容 Gemini 3/3.5 list content blocks 與標準 OpenAI 字串回覆。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content or "")


def get_llm_config() -> Dict[str, Any]:
    """統一解析目前 LLM 供應商與模型設定（支援 Google Gemini 原生與 OpenAI/Ollama 相容端點）。"""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    base_url = os.getenv("OPENAI_BASE_URL", "http://host.containers.internal:11434/v1").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    model_name = os.getenv("MODEL_NAME", "").strip()

    use_google_native = (
        provider == "google"
        or "generativelanguage.googleapis.com" in base_url
        or model_name.lower().startswith("gemini")
        or (bool(google_key) and not openai_key and provider != "openai")
    )

    if use_google_native:
        return {
            "provider": "google",
            "model_name": model_name or "gemini-3.5-flash-lite",
            "api_key": google_key or openai_key,
            "base_url": "",
        }
    return {
        "provider": "openai",
        "model_name": model_name or "qwen2.5:14b",
        "api_key": openai_key or "ollama",
        "base_url": base_url,
    }


def create_base_llm(temperature: float = 0.1):
    """建立底層 LLM：Google 端點採原生 ChatGoogleGenerativeAI 以保留 thought_signature。"""
    cfg = get_llm_config()
    if cfg["provider"] == "google":
        if not cfg["api_key"]:
            raise ValueError("缺少 GOOGLE_API_KEY（或 OPENAI_API_KEY），請先設定你的 Gemini API Key。")
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ImportError(
                "尚未安裝 langchain-google-genai，請先執行：pip install -r requirements.txt"
            ) from exc
        os.environ["GOOGLE_API_KEY"] = cfg["api_key"]
        return ChatGoogleGenerativeAI(
            model=cfg["model_name"],
            google_api_key=cfg["api_key"],
            temperature=temperature,
            max_retries=2,
        )

    return ChatOpenAI(
        model=cfg["model_name"],
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
        temperature=temperature,
    )


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    user_query: str
    mode: str
    memory_context: str
    step_count: int
    reflection_count: int
    llm_calls: int
    tool_history: List[Dict[str, Any]]
    verifier_passed: bool
    verifier_issues: List[str]


def _extract_tool_records(messages: List[BaseMessage]) -> List[Dict[str, Any]]:
    """從 ToolMessage 抽取工具執行狀態與摘要，供 Verifier、Memory 與 Benchmark 統計。"""
    records = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            raw_content = str(msg.content)
            status = "unknown"
            try:
                payload = json.loads(raw_content)
                status = payload.get("status", "unknown")
            except Exception:
                pass
            records.append(
                {
                    "name": msg.name,
                    "status": status,
                    "content": raw_content[:300],
                    "full_content": raw_content,
                }
            )
    return records


def build_agent(mode: str = "teacher", variant: str = "enhanced"):
    """
    建置 LangGraph Agent。
    - variant='baseline': 作業 2 原始 2 節點 ReAct 架構（agent <-> tools）
    - variant='enhanced': 作業 3/4 強化 3 節點 Self-Reflection 架構（agent <-> tools -> verifier -> agent/END）
    """
    max_iterations = int(os.getenv("MAX_ITERATIONS", "6"))
    max_reflections = int(os.getenv("MAX_REFLECTIONS", "2"))
    enable_llm_verifier = os.getenv("ENABLE_LLM_VERIFIER", "true").lower() == "true"

    base_llm = create_base_llm(temperature=0.1)
    llm_with_tools = base_llm.bind_tools(TOOLS)

    base_prompt = SYSTEM_PROMPTS.get(mode, SYSTEM_PROMPTS["teacher"])

    def agent_node(state: AgentState):
        mem_ctx = state.get("memory_context", "")
        sys_text = base_prompt + mem_ctx if mem_ctx else base_prompt
        response = llm_with_tools.invoke([SystemMessage(content=sys_text)] + state["messages"])
        return {
            "messages": [response],
            "step_count": state.get("step_count", 0) + 1,
            "llm_calls": state.get("llm_calls", 0) + 1,
        }

    tool_node = ToolNode(TOOLS)

    def tools_wrapper(state: AgentState):
        result = tool_node.invoke(state)
        new_records = _extract_tool_records(result["messages"])
        return {
            "messages": result["messages"],
            "tool_history": state.get("tool_history", []) + new_records,
        }

    if variant == "baseline":
        def baseline_router(state: AgentState) -> Literal["tools", "__end__"]:
            last_message = state["messages"][-1]
            if state.get("step_count", 0) >= max_iterations:
                return END
            if isinstance(last_message, AIMessage) and last_message.tool_calls:
                return "tools"
            return END

        graph = StateGraph(AgentState)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", tools_wrapper)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", baseline_router, {"tools": "tools", END: END})
        graph.add_edge("tools", "agent")
        return graph.compile()

    def verifier_node(state: AgentState):
        last_msg = state["messages"][-1]
        draft = _extract_text(last_msg.content) if isinstance(last_msg, AIMessage) else ""
        user_query = state["user_query"]
        current_mode = state["mode"]
        tool_history = [
            {k: v for k, v in t.items() if k != "full_content"}
            for t in state.get("tool_history", [])
        ]

        det_res = run_deterministic_checks(user_query, draft, current_mode, tool_history)
        llm_calls_delta = 0

        if not det_res.passed:
            final_res = det_res
        elif enable_llm_verifier:
            final_res = run_llm_self_reflection(base_llm, user_query, draft, current_mode, tool_history)
            llm_calls_delta = 1
        else:
            final_res = det_res

        if final_res.passed:
            return {
                "verifier_passed": True,
                "verifier_issues": [],
                "llm_calls": state.get("llm_calls", 0) + llm_calls_delta,
            }

        feedback_msg = HumanMessage(content=final_res.to_feedback_prompt())
        return {
            "messages": [feedback_msg],
            "verifier_passed": False,
            "verifier_issues": final_res.issues,
            "reflection_count": state.get("reflection_count", 0) + 1,
            "llm_calls": state.get("llm_calls", 0) + llm_calls_delta,
        }

    def enhanced_agent_router(state: AgentState) -> Literal["tools", "verifier", "__end__"]:
        last_message = state["messages"][-1]
        if state.get("step_count", 0) >= max_iterations:
            return END
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return "verifier"

    def verifier_router(state: AgentState) -> Literal["agent", "__end__"]:
        if state.get("verifier_passed", False):
            return END
        if state.get("reflection_count", 0) > max_reflections:
            return END
        if state.get("step_count", 0) >= max_iterations:
            return END
        return "agent"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_wrapper)
    graph.add_node("verifier", verifier_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        enhanced_agent_router,
        {"tools": "tools", "verifier": "verifier", END: END},
    )
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges("verifier", verifier_router, {"agent": "agent", END: END})

    return graph.compile()


def run_agent_structured(
    app,
    user_query: str,
    mode: str = "teacher",
    verbose: bool = True,
    memory_store: Optional[StudentMemoryStore] = None,
    student_id: str = "default",
) -> Dict[str, Any]:
    """執行 Agent，於執行前後讀寫 SQLite 長期記憶，並回傳完整追蹤指標。"""
    start_ts = time.perf_counter()
    mem_context = memory_store.build_memory_context(student_id) if memory_store else ""

    init_state: AgentState = {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "mode": mode,
        "memory_context": mem_context,
        "step_count": 0,
        "reflection_count": 0,
        "llm_calls": 0,
        "tool_history": [],
        "verifier_passed": True,
        "verifier_issues": [],
    }

    if verbose:
        print("=" * 72)
        print(f"[User Input | mode={mode} | student_id={student_id}] {user_query}")
        if mem_context:
            print(f"[Memory Loaded] 已載入學生長期弱點畫像")
        print("=" * 72)

    final_answer = ""
    step_idx = 0
    final_metrics: Dict[str, Any] = {
        "llm_calls": 0,
        "reflection_count": 0,
        "tool_history": [],
        "verifier_passed": True,
        "verifier_issues": [],
        "error_occurred": False,
    }

    for event in app.stream(init_state, stream_mode="updates"):
        if "agent" in event:
            step_idx += 1
            payload = event["agent"]
            final_metrics["llm_calls"] = payload.get("llm_calls", final_metrics["llm_calls"])
            msg = payload["messages"][-1]
            if isinstance(msg, AIMessage) and msg.tool_calls:
                if verbose:
                    print(f"\n[Step {step_idx} | Agent Decision -> Tool Call]")
                    for tc in msg.tool_calls:
                        print(f"  -> Tool: {tc['name']}")
                        print(f"  -> Args: {tc['args']}")
            else:
                final_answer = _extract_text(msg.content)
                if verbose:
                    print(f"\n[Step {step_idx} | Agent Draft / Output]")
                    print("-" * 72)
                    print(final_answer)
                    print("-" * 72)

        elif "tools" in event:
            payload = event["tools"]
            final_metrics["tool_history"] = payload.get("tool_history", final_metrics["tool_history"])
            if verbose:
                for msg in payload["messages"]:
                    if isinstance(msg, ToolMessage):
                        print(f"\n[Observation | Tool: {msg.name}]")
                        print(f"  <- Result: {msg.content}")

        elif "verifier" in event:
            payload = event["verifier"]
            final_metrics["llm_calls"] = payload.get("llm_calls", final_metrics["llm_calls"])
            final_metrics["verifier_passed"] = payload.get("verifier_passed", True)
            final_metrics["verifier_issues"] = payload.get("verifier_issues", [])
            final_metrics["reflection_count"] = payload.get("reflection_count", final_metrics["reflection_count"])
            if verbose:
                status_str = "PASS（驗證通過）" if final_metrics["verifier_passed"] else "FAIL（觸發反思重試）"
                print(f"\n[Self-Reflection Verifier] 狀態：{status_str}")
                for issue in final_metrics["verifier_issues"]:
                    print(f"  ! Issue: {issue}")

    latency_sec = round(time.perf_counter() - start_ts, 3)
    topic_id, topic_name = extract_primary_topic(final_metrics["tool_history"])
    if memory_store:
        memory_store.record_interaction(
            student_id=student_id,
            mode=mode,
            query=user_query,
            topic_id=topic_id,
            topic_name=topic_name,
            verifier_passed=final_metrics["verifier_passed"],
            reflection_count=final_metrics["reflection_count"],
            issues=final_metrics["verifier_issues"],
        )

    final_metrics["latency_sec"] = latency_sec
    final_metrics["final_answer"] = final_answer
    final_metrics["topic_id"] = topic_id
    final_metrics["topic_name"] = topic_name
    return final_metrics


def main():
    parser = argparse.ArgumentParser(
        description="MathSci-EduAgent（作業 4 期末正式版：ReAct + Tools + Self-Reflection + SQLite Memory）"
    )
    parser.add_argument("--mode", choices=["teacher", "student"], default="teacher", help="教學模式")
    parser.add_argument("--variant", choices=["baseline", "enhanced"], default="enhanced", help="系統架構版本")
    parser.add_argument("--student-id", type=str, default="default", help="學生識別碼（用於 SQLite 弱點記憶）")
    parser.add_argument("--disable-memory", action="store_true", help="停用長期記憶讀寫（供基準實驗使用）")
    parser.add_argument("--show-memory", action="store_true", help="顯示指定學生之長期弱點畫像與近期紀錄後離開")
    parser.add_argument("--query", type=str, default="", help="單次執行題目（未提供則進入互動式 CLI）")
    args = parser.parse_args()

    memory_store = None if args.disable_memory else StudentMemoryStore()

    if args.show_memory:
        if memory_store is None:
            print("已指定 --disable-memory，無法查詢記憶。")
            return
        profile = memory_store.get_weakness_profile(args.student_id, limit=10)
        recent = memory_store.get_recent_interactions(args.student_id, limit=5)
        print(f"=== 學生弱點畫像（student_id={args.student_id} | DB={memory_store.db_path}） ===")
        print(json.dumps({"weakness_profile": profile, "recent_interactions": recent}, ensure_ascii=False, indent=2))
        return

    try:
        app = build_agent(mode=args.mode, variant=args.variant)
    except Exception as exc:
        print(f"[啟動失敗] 無法初始化 Agent：{exc}", file=sys.stderr)
        sys.exit(1)

    if args.query:
        res = run_agent_structured(
            app, args.query, mode=args.mode, verbose=True, memory_store=memory_store, student_id=args.student_id
        )
        print(
            f"\n[執行統計] variant={args.variant} | topic={res.get('topic_id') or 'N/A'} | "
            f"latency={res['latency_sec']}s | llm_calls={res['llm_calls']} | reflections={res['reflection_count']}"
        )
        return

    cfg = get_llm_config()
    print(
        f"MathSci-EduAgent 期末版已啟動（模式：{args.mode} | 版本：{args.variant} | "
        f"學生：{args.student_id} | 模型：{cfg['provider']}/{cfg['model_name']}）。輸入 'exit' 離開。"
    )
    while True:
        try:
            user_input = input("\n請輸入國中數理題目> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已結束互動。")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("已結束互動。")
            break
        run_agent_structured(
            app, user_input, mode=args.mode, verbose=True, memory_store=memory_store, student_id=args.student_id
        )


if __name__ == "__main__":
    main()
