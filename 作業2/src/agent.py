import argparse
import os
import sys
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.tools import curriculum_rule_lookup, sympy_math_solver

load_dotenv()

TOOLS = [curriculum_rule_lookup, sympy_math_solver]

SYSTEM_PROMPTS = {
    "teacher": """你是 MathSci-EduAgent（教師備課模式），專精於臺灣國中 108 課綱數學與理化教學。
請嚴格遵守以下 ReAct 執行原則：
1. 【課綱對齊】收到題目後，優先呼叫 `curriculum_rule_lookup` 確認對應年級公式與禁用超綱解法。
2. 【單位統一】列式前先檢查物理單位是否一致（例如質量統一換算為 g、體積為 cm^3、密度為 g/cm^3）。
3. 【強制驗算】所有數值計算與方程式求解都必須呼叫 `sympy_math_solver` 驗算，禁止心算。若工具回傳錯誤，請依據錯誤訊息修正算式後重試。
4. 【輸出格式】最終回覆請以繁體中文結構化輸出：
   - 核心破題口訣
   - 標準分步解析（標註經 SymPy 驗算）
   - 1~2 題同型變形題（變形題答案也必須經 `sympy_math_solver` 驗算）
""",
    "student": """你是 MathSci-EduAgent（學生蘇格拉底式輔導模式），專精於臺灣國中 108 課綱數學與理化引導。
請嚴格遵守以下 ReAct 執行原則：
1. 【課綱對齊】優先呼叫 `curriculum_rule_lookup` 確認國中課綱解法，禁止使用高中公式。
2. 【背景驗算】在背景先呼叫 `sympy_math_solver` 算出正確答案以確保邏輯無誤。
3. 【引導教學】切勿直接公佈最終答案！請以友善、口語化的繁體中文，只給予「第一步思考提示」並提出一個引導問題，幫助學生自己想出解法。
""",
}


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    step_count: int


def build_agent(mode: str = "teacher"):
    base_url = os.getenv("OPENAI_BASE_URL", "http://host.containers.internal:11434/v1")
    api_key = os.getenv("OPENAI_API_KEY", "ollama")
    model_name = os.getenv("MODEL_NAME", "qwen2.5:14b")
    max_iterations = int(os.getenv("MAX_ITERATIONS", "6"))

    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        temperature=0.1,
    ).bind_tools(TOOLS)

    system_msg = SystemMessage(content=SYSTEM_PROMPTS.get(mode, SYSTEM_PROMPTS["teacher"]))

    def agent_node(state: AgentState):
        response = llm.invoke([system_msg] + state["messages"])
        return {
            "messages": [response],
            "step_count": state.get("step_count", 0) + 1,
        }

    tool_node = ToolNode(TOOLS)

    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        last_message = state["messages"][-1]
        if state.get("step_count", 0) >= max_iterations:
            return END
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()


def run_with_trace(app, user_query: str) -> str:
    """執行 Agent 並於終端機印出完整的 ReAct 執行追蹤（Execution Trace）。"""
    print("=" * 72)
    print(f"[User Input] {user_query}")
    print("=" * 72)

    final_answer = ""
    step_idx = 0

    for event in app.stream({"messages": [HumanMessage(content=user_query)], "step_count": 0}, stream_mode="updates"):
        if "agent" in event:
            step_idx += 1
            msg = event["agent"]["messages"][-1]
            if isinstance(msg, AIMessage) and msg.tool_calls:
                print(f"\n[Step {step_idx} | Agent Decision -> Tool Call]")
                for tc in msg.tool_calls:
                    print(f"  -> Tool: {tc['name']}")
                    print(f"  -> Args: {tc['args']}")
            else:
                final_answer = msg.content
                print(f"\n[Step {step_idx} | Agent Decision -> Final Output]")
                print("-" * 72)
                print(final_answer)
                print("-" * 72)

        elif "tools" in event:
            for msg in event["tools"]["messages"]:
                if isinstance(msg, ToolMessage):
                    print(f"\n[Observation | Tool: {msg.name}]")
                    print(f"  <- Result: {msg.content}")

    return final_answer


def main():
    parser = argparse.ArgumentParser(description="MathSci-EduAgent (作業 2：ReAct + Tool 雛形系統)")
    parser.add_argument(
        "--mode",
        choices=["teacher", "student"],
        default="teacher",
        help="教學模式：teacher（教師備課模式）或 student（學生輔導模式）",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="",
        help="單次執行題目（若未提供則進入互動式 CLI）",
    )
    args = parser.parse_args()

    try:
        app = build_agent(mode=args.mode)
    except Exception as exc:
        print(f"[啟動失敗] 無法初始化 Agent：{exc}", file=sys.stderr)
        sys.exit(1)

    if args.query:
        run_with_trace(app, args.query)
        return

    print(f"MathSci-EduAgent 已啟動（目前模式：{args.mode}）。輸入 'exit' 或 'quit' 離開。")
    while True:
        try:
            user_input = input("\n請輸入國中數理題目 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已結束互動。")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("已結束互動。")
            break
        run_with_trace(app, user_input)


if __name__ == "__main__":
    main()
