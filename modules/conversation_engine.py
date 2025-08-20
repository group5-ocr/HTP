# modules/conversation_engine.py
# Python 3.11 compatible
# - 공용 유틸:
#   1) safety_scan(text): 위험/도움 신호 간단 탐지
#   2) features_to_observation(selected_type, features): 전처리 특징 → 관찰문/선택지/다음주제

from __future__ import annotations
from typing import Any, Literal, TypeAlias

# 타입 별칭 (3.11 호환)
SelectedType: TypeAlias = Literal["house", "tree", "person"]

# --------------------------------------------------------------------
# 1) 안전 스캔: 아주 단순한 키워드 기반 (필요시 정교화 가능)
# --------------------------------------------------------------------
DANGER_TOKENS: set[str] = {
    "죽고", "자해", "학대", "괴롭힘", "위험", "도와줘",
    "불안", "무서워", "싫어 죽", "다치", "폭력", "때려", "피", "죽을",
}

def safety_scan(text: str) -> bool:
    """
    사용자 입력에서 위험/도움 요청 신호를 간단히 탐지.
    - 규칙기반 키워드 포함 여부만 판정 (False positive 최소화 위해 보수적으로 운영 권장)
    """
    if not isinstance(text, str):
        return False
    t = text.lower()
    return any(tok in t for tok in DANGER_TOKENS)

# --------------------------------------------------------------------
# 2) 특징 → 관찰/선택지/다음주제 변환
#    (ask 노드가 3턴에서 관찰문을 사용할 때 호출)
# --------------------------------------------------------------------
def _obs_house(f: dict[str, Any]) -> dict[str, str]:
    door_bucket = f.get("door_size_bucket")  # "small" | "medium" | "large"
    win = int(f.get("window_count", 0))
    fence = bool(f.get("fence_present", False))

    parts: list[str] = []
    if door_bucket:
        parts.append(
            "문이 "
            + ("크게" if door_bucket == "large" else "알맞게" if door_bucket == "medium" else "작게")
            + " 그려졌고"
        )
    parts.append(f"창문은 {win}개 보이고")
    parts.append("울타리는 없네" if not fence else "울타리도 있어")

    return {
        "obs1": " ".join(parts),
        "choices": "창문 하나 더, 작은 길 그리기",
        "next_topic": "나무나 사람 그림",
    }

def _obs_tree(f: dict[str, Any]) -> dict[str, str]:
    root = bool(f.get("root_present", False))
    branch_b = f.get("branch_count_bucket", "0-2")  # "0-2" | "3-6" | ">=7"
    flora = int(f.get("flora_fauna_total_count", 0))

    parts: list[str] = []
    parts.append("뿌리가 보여" if root else "뿌리는 없고")
    parts.append(
        "가지가 "
        + ("조금" if branch_b == "0-2" else "여러 방향으로" if branch_b == "3-6" else "아주 풍성하게")
        + " 퍼졌고"
    )
    if flora > 0:
        parts.append("열매/동물도 보이네")

    return {
        "obs1": " ".join(parts),
        "choices": "가지 더 그리기, 그네 달기",
        "next_topic": "집이나 사람 그림",
    }

def _obs_person(f: dict[str, Any]) -> dict[str, str]:
    hand = bool(f.get("hand_or_arm_present", False))
    shoes = bool(f.get("shoes_present", False))
    detail = bool(f.get("buttons_or_pockets_present", False))
    face = bool(f.get("head_or_face_present", False))

    parts: list[str] = []
    if face:
        parts.append("얼굴이 보여")
    parts.append("손/팔이 보여" if hand else "손/팔은 안 보이고")
    if shoes:
        parts.append("신발은 있어")
    if detail:
        parts.append("옷 디테일도 보이네")

    return {
        "obs1": " ".join(parts),
        "choices": "손 자세 그리기, 표정 바꾸기",
        "next_topic": "집이나 나무 그림",
    }

def features_to_observation(selected_type: SelectedType, features: dict[str, Any]) -> dict[str, str]:
    """
    전처리 *_features 블록을 받아 관찰문/선택지/다음주제를 생성.
    - selected_type: "house" | "tree" | "person"
    - features: preprocess_htp에서 나온 해당 타입의 특징 딕셔너리
    """
    if selected_type == "house":
        return _obs_house(features or {})
    if selected_type == "tree":
        return _obs_tree(features or {})
    # default: person
    return _obs_person(features or {})

__all__ = ["safety_scan", "features_to_observation"]
