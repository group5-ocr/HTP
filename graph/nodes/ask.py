# graph/nodes/ask.py
from __future__ import annotations
from typing import Any
from modules.conversation_engine import features_to_observation  
from modules.llm_rewriter import rewrite_or_fallback

def ask(state: dict[str, Any]) -> dict[str, Any]:
    name = state.get("name", "친구")
    step = state.get("step", 1)
    stype = state.get("selected_type", "house")
    feats = state.get("features", {}) or {}
    rules = state.get("rule_prompts", []) or []

    # 기본 템플릿
    obs = features_to_observation(stype, feats)  # {"obs1","choices","next_topic"}

    if step == 1:
        text = f"안녕 {name}! 네 그림 함께 봐도 될까?"
    elif step == 2:
        text = f"{name}, 지금 괜찮으면 네가 그린 {stype} 이야기 조금 해볼래?"
    elif step == 3:
        # 룰 기반 문장을 우선 사용, 없으면 기본 관찰 문장
        text = (rules[0] if rules else f"{obs['obs1']} {name}의 생각은 어때?")
    elif step == 4:
        text = "그릴 때 어떤 기분이 들었는지 알려줄래?"
    elif step == 5:
        text = f"만약 하나를 더 그린다면, {obs['choices']} 중에 무엇을 그리고 싶어?"
    elif step == 6:
        text = "그 선택을 한 이유가 있을까?"
    elif step == 7:
        text = "들어보니 그런 느낌이 드는구나. 내가 잘 이해했는지 알려줄래?"
    elif step == 8:
        text = "그런 기분이 들 때 보통 어떤 방법이 도움이 돼?"
    elif step == 9:
        text = "오늘 이야기한 걸 내가 이렇게 이해했어: 네 생각과 느낌을 소중히 여긴다는 거야. 맞을까?"
    else:
        text = f"고마워 {name}. 다음에는 {obs['next_topic']}도 함께 해보자. 필요하면 믿을 만한 어른에게도 이야기해보자!"

    text = rewrite_or_fallback(text, name=name, selected_type=stype, rule_prompts=rules)


    state["assistant"] = text
    state["history"] = state.get("history", []) + [{"role": "assistant", "text": text}]
    state["step"] = step + 1
    return state
