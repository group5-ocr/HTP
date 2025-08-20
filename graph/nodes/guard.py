from __future__ import annotations

from typing import Any
from graph.state import GState
from modules.conversation_engine import safety_scan

# 한 번만 덧붙이기 위한 문구(중복 방지용 플래그: state["safety"])
SAFETY_LINE = (
    "지금 이야기해줘서 고마워. 네 안전이 제일 중요해. "
    "바로 믿을 만한 어른에게 알려도 좋아."
)

def guard(state: GState) -> GState:
    """
    - 사용자 응답(state['user'])에 안전 신호가 포함되면:
      - state['safety'] = True
      - 마지막 어시스턴트 발화에 안전 문구를 1회 덧붙이고 history도 동기화
    - step 증가는 여기서 하지 않음 (ask 노드에서만 증가)
    """
    # 이미 안전 플래그가 서 있으면 재처리하지 않음
    if state.get("safety"):
        return state

    user_text = (state.get("user") or "")
    if not isinstance(user_text, str):
        return state

    if safety_scan(user_text):
        state["safety"] = True

        prev_assistant = state.get("assistant") or ""
        line = SAFETY_LINE

        # 어시스턴트 응답에 안전 문구 덧붙이기
        if prev_assistant:
            new_assistant = f"{prev_assistant}\n{line}"
            state["assistant"] = new_assistant
            # history 최신 assistant 턴 업데이트
            hist = state.get("history", [])
            if hist and hist[-1].get("role") == "assistant":
                hist[-1]["text"] = new_assistant
            else:
                hist.append({"role": "assistant", "text": new_assistant})
            state["history"] = hist
        else:
            # 이전 어시스턴트 발화가 없으면 새 턴으로 기록
            state["assistant"] = line
            state["history"] = state.get("history", []) + [
                {"role": "assistant", "text": line}
            ]

    return state
