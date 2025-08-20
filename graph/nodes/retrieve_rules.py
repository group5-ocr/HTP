# graph/nodes/retrieve_rules.py
from __future__ import annotations
from typing import Any
from modules.rules_loader import load_rules, eval_condition, render_say

def retrieve_rules(state: dict[str, Any]) -> dict[str, Any]:
    stype = state.get("selected_type")
    feats = state.get("features", {}) or {}
    name = state.get("name", "친구")

    data = load_rules(stype or "")
    prompts: list[str] = []
    for rule in data.get("observations", []):
        cond = rule.get("when", "")
        say = rule.get("say", "")
        if cond and eval_condition(cond, feats):
            prompts.append(render_say(say, name, feats))

    state["rule_prompts"] = prompts[:3]  # 상위 3개까지만 사용
    state["cautions"] = data.get("cautions", [])
    return state
