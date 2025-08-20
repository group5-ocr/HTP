from langgraph.types import interrupt
from graph.state import GState

def wait_user(state: GState) -> GState:
    reply = interrupt("child_reply")  # 프론트에서 이 키로 답을 넣어 재개
    state["user"] = reply
    return state
