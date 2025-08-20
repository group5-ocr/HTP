from typing_extensions import TypedDict, Literal
from typing import Any

class GState(TypedDict, total=False):
    name: str
    selected_type: Literal["house","tree","person"]
    features: dict[str, Any]
    step: int
    user: str
    assistant: str
    safety: bool
    rule_prompts: list[str]
    cautions: list[str]
