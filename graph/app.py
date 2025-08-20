from __future__ import annotations

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from graph.state import GState
from graph.nodes.retrieve_rules import retrieve_rules
from graph.nodes.ask import ask
from graph.nodes.guard import guard
from graph.nodes.wait_user import wait_user


def route(state: GState) -> str:
    """10턴을 초과하면 종료, 아니면 ask로 루프"""
    return END if state.get("step", 1) > 10 else "ask"


# 그래프 구성
graph = StateGraph(GState)
graph.set_entry_point("retrieve_rules")

graph.add_node("retrieve_rules", retrieve_rules)  # RAG 룰 주입
graph.add_node("ask", ask)                        # 다음 질문 생성
graph.add_node("wait_user", wait_user)            # 사용자 응답 대기 (interrupt)
graph.add_node("guard", guard)                    # 안전 스캔

graph.add_edge("retrieve_rules", "ask")
graph.add_edge("ask", "wait_user")
graph.add_edge("wait_user", "guard")
graph.add_conditional_edges("guard", route, {"ask": "ask", END: END})

# 체크포인터: 개발 단계에선 인메모리로 충분
app = graph.compile(checkpointer=MemorySaver())
