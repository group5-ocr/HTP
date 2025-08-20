# modules/rules_loader.py
from __future__ import annotations
from typing import Any
import yaml, re
from pathlib import Path

RULES_DIR = Path("configs/rules")

_num_re = re.compile(r"^-?\d+(?:\.\d+)?$")

def _parse_value(tok: str) -> Any:
    t = tok.strip()
    # bool
    if t.lower() in ("true", "false"):
        return t.lower() == "true"
    # quoted string
    if (t.startswith("'") and t.endswith("'")) or (t.startswith('"') and t.endswith('"')):
        return t[1:-1]
    # number
    if _num_re.match(t):
        return float(t) if "." in t else int(t)
    # bareword -> treat as string
    return t

def eval_condition(expr: str, features: dict[str, Any]) -> bool:
    """
    매우 단순한 단일 비교식 평가 (보안 목적상 eval 미사용)
    지원 연산자: ==, !=, >=, <=, >, <
    예) "window_count >= 2", "door_size_bucket == 'large'", "fence_present == true"
    """
    if not expr or not isinstance(expr, str):
        return False
    m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(==|!=|>=|<=|>|<)\s*(.+?)\s*$", expr)
    if not m:
        return False
    key, op, rhs_raw = m.groups()
    lhs = features.get(key, None)
    rhs = _parse_value(rhs_raw)

    # 숫자-문자 타입 차이를 관대하게 처리(문자 숫자->숫자로 시도)
    def to_num(x):
        try:
            if isinstance(x, (int, float)): return x
            if isinstance(x, str) and _num_re.match(x): return float(x) if "." in x else int(x)
        except Exception:
            pass
        return None

    if op in (">=", "<=", ">", "<"):
        lnum, rnum = to_num(lhs), to_num(rhs)
        if lnum is None or rnum is None:
            return False
        return (lnum >= rnum) if op == ">=" else \
               (lnum <= rnum) if op == "<=" else \
               (lnum > rnum)  if op == ">"  else \
               (lnum < rnum)

    # == / != : 문자열/불리언/숫자 모두 허용
    if op == "==":
        return lhs == rhs
    if op == "!=":
        return lhs != rhs
    return False

def load_rules(selected_type: str) -> dict[str, Any]:
    path = RULES_DIR / f"{selected_type}.yaml"
    if not path.exists():
        return {"version": 1, "observations": [], "cautions": []}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    data.setdefault("observations", [])
    data.setdefault("cautions", [])
    return data

def render_say(template: str, name: str, features: dict[str, Any]) -> str:
    # {name}, {window_count} 같은 플레이스홀더 치환
    safe = {k: v for k, v in features.items() if isinstance(k, str)}
    safe["name"] = name
    try:
        return template.format_map(safe)
    except Exception:
        return template.replace("{name}", name)
