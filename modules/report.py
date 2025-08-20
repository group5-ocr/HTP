from __future__ import annotations
from typing import Any, Literal, TypeAlias
from datetime import datetime

# - 대화 로그와 전처리 특징을 받아 최종 보고서(JSON/Markdown) 생성
# - 외부 의존성 없음(표준 라이브러리만)

SelectedType: TypeAlias = Literal["house", "tree", "person"]

# ---------------------------------------------------------------------
# 키워드 기반 간단 감정 스캔(로그 요약용) — 필요시 프로젝트에서 교체 가능
# ---------------------------------------------------------------------
POS_WORDS: set[str] = {"좋아", "재밌", "행복", "편안", "편해", "괜찮", "고마워", "기뻐"}
NEG_WORDS: set[str] = {"슬프", "무섭", "싫", "불안", "화났", "짜증", "힘들", "지쳤", "걱정"}

def _extract_keywords(history: list[dict[str, str]]) -> tuple[list[str], list[str]]:
    pos_hits: list[str] = []
    neg_hits: list[str] = []
    for turn in history or []:
        if turn.get("role") != "user":
            continue
        txt = (turn.get("text") or "").lower()
        if any(k in txt for k in POS_WORDS):
            pos_hits.append(turn["text"])
        if any(k in txt for k in NEG_WORDS):
            neg_hits.append(turn["text"])
    return pos_hits, neg_hits


# ---------------------------------------------------------------------
# 관찰 요약(전처리 특징 → 한눈에 보는 관찰 리스트)
# ---------------------------------------------------------------------
def _observations_from_features(selected_type: SelectedType, f: dict[str, Any]) -> list[str]:
    obs: list[str] = []
    if selected_type == "house":
        obs.append(
            f"문 크기: {f.get('door_size_bucket', 'N/A')}, "
            f"창문 개수: {f.get('window_count', 0)}"
        )
        if f.get("fence_present"):
            obs.append("울타리 존재")
        if f.get("chimney_or_smoke_present"):
            obs.append("굴뚝/연기 존재")
    elif selected_type == "tree":
        obs.append(
            f"뿌리: {'있음' if f.get('root_present') else '없음'}, "
            f"가지: {f.get('branch_count_bucket', 'N/A')}"
        )
        obs.append(f"열매/동물 총합: {f.get('flora_fauna_total_count', 0)}")
        if f.get("swing_present"):
            obs.append("그네 존재")
    elif selected_type == "person":
        obs.append(
            f"얼굴표현: {'있음' if f.get('head_or_face_present') else '없음'}, "
            f"손/팔: {'있음' if f.get('hand_or_arm_present') else '없음'}"
        )
        obs.append(
            f"신발: {'있음' if f.get('shoes_present') else '없음'}, "
            f"단추/주머니: {'있음' if f.get('buttons_or_pockets_present') else '없음'}"
        )
    return obs


# ---------------------------------------------------------------------
# 관찰 기반 ‘가설’(진단 아님) — 최대 2~3개
# ---------------------------------------------------------------------
def _gentle_hypotheses(selected_type: SelectedType, f: dict[str, Any]) -> list[dict[str, Any]]:
    hyps: list[dict[str, Any]] = []
    if selected_type == "house":
        door_b = f.get("door_size_bucket")
        win = f.get("window_count", 0)
        if door_b:
            hyps.append({
                "statement": (
                    "문 크기가 비교적 "
                    + ("크게" if door_b == "large" else "알맞게" if door_b == "medium" else "작게")
                    + " 그려져 출입 경로를 어느 정도 중요하게 표현했을 *수 있어요*."
                ),
                "evidence": [f"door_size_bucket={door_b}"],
            })
        if win:
            hyps.append({
                "statement": "창문이 여러 개 보이는 점은 관찰/탐색 기능을 자주 그린 *표현일 수 있어요*.",
                "evidence": [f"window_count={win}"],
            })
        if f.get("fence_present", False):
            hyps.append({
                "statement": "울타리를 그린 것은 구분/경계를 표현한 *것일 수 있어요*.",
                "evidence": ["fence_present=true"],
            })
    elif selected_type == "tree":
        if f.get("root_present", False):
            hyps.append({
                "statement": "뿌리를 표현한 점은 바닥/토대에 관심을 둔 *표현일 수 있어요*.",
                "evidence": ["root_present=true"],
            })
        bb = f.get("branch_count_bucket")
        if bb:
            hyps.append({
                "statement": "가지가 "
                + ("조금" if bb == "0-2" else "여러 방향으로" if bb == "3-6" else "아주 풍성하게")
                + " 퍼져 확장성을 표현한 *것일 수 있어요*.",
                "evidence": [f"branch_count_bucket={bb}"],
            })
        if f.get("flora_fauna_total_count", 0) > 0:
            hyps.append({
                "statement": "열매/동물을 더해 활력을 표현한 *것일 수 있어요*.",
                "evidence": [f"flora_fauna_total_count={f.get('flora_fauna_total_count')}"],
            })
    elif selected_type == "person":
        if f.get("head_or_face_present", False):
            hyps.append({
                "statement": "얼굴을 표현해 표정/표현을 중요하게 그린 *표현일 수 있어요*.",
                "evidence": ["head_or_face_present=true"],
            })
        if f.get("hand_or_arm_present", False):
            hyps.append({
                "statement": "손/팔을 표현해 무언가 하려는 모습을 그린 *표현일 수 있어요*.",
                "evidence": ["hand_or_arm_present=true"],
            })
        if f.get("buttons_or_pockets_present", False):
            hyps.append({
                "statement": "단추/주머니 등 옷 디테일을 그려 정리/준비를 표현한 *것일 수 있어요*.",
                "evidence": ["buttons_or_pockets_present=true"],
            })
    return hyps[:3]


# ---------------------------------------------------------------------
# 공개 API: report JSON / Markdown 생성
# ---------------------------------------------------------------------
def build_report_json(
    name: str,
    selected_type: SelectedType,
    features: dict[str, Any],
    history: list[dict[str, str]],
    *,
    session_meta: dict[str, Any] | None = None,
    cautions: list[str] | None = None,
    pipeline_versions: dict[str, str] | None = None,   # 예: {"yolo":"2025-08-17-top_best.pt", "preprocess":"1.0.0", "app":"0.1.0"}
) -> dict[str, Any]:
    """최종 보고서 JSON 생성 (저장/전송용)"""
    pos_hits, neg_hits = _extract_keywords(history)
    observations = _observations_from_features(selected_type, features or {})
    hyps = _gentle_hypotheses(selected_type, features or {})
    summary = (
        "오늘 대화는 그림 관찰을 바탕으로 한 놀이형 대화였고, "
        "진단이 아닌 가설을 함께 살펴보았습니다. "
        "필요하면 신뢰할 수 있는 어른과 함께 추가로 이야기해 보세요."
    )

    report = {
        "version": "htp-session-report@1",
        "child_name": name,
        "selected_type": selected_type,
        "observations": observations,
        "child_responses": {
            "positive_examples": pos_hits[:3],
            "negative_examples": neg_hits[:3],
        },
        "hypotheses": hyps,
        "cautions": (cautions or []),
        "summary": summary,
        "session_meta": {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            **(session_meta or {}),
        },
        "pipeline_versions": (pipeline_versions or {}),
    }
    return report


def report_to_markdown(report: dict[str, Any]) -> str:
    """보고서 JSON → Markdown 텍스트"""
    lines: list[str] = []
    lines.append("# HTP 대화 요약 보고서")
    lines.append("")
    lines.append(f"- 아동 이름: **{report.get('child_name','-')}**")
    lines.append(f"- 선택 유형: **{report.get('selected_type','-')}**")
    pv = report.get("pipeline_versions", {})
    if pv:
        parts = [f"{k}:{v}" for k, v in pv.items()]
        lines.append(f"- 파이프라인 버전: {', '.join(parts)}")
    lines.append(f"- 생성 시각: {report.get('session_meta',{}).get('created_at','-')}")
    lines.append("")

    lines.append("## 관찰 요약")
    for ob in report.get("observations", []):
        lines.append(f"- {ob}")
    if report.get("cautions"):
        for c in report["cautions"]:
            lines.append(f"- ⚠ {c}")
    lines.append("")

    lines.append("## 아동 응답 예시")
    pos = report.get("child_responses", {}).get("positive_examples", [])
    neg = report.get("child_responses", {}).get("negative_examples", [])
    if pos:
        lines.append("- 긍정: ")
        for p in pos:
            lines.append(f"  - “{p}”")
    if neg:
        lines.append("- 부정/어려움: ")
        for n in neg:
            lines.append(f"  - “{n}”")
    if not pos and not neg:
        lines.append("- (예시 없음)")
    lines.append("")

    lines.append("## 관찰 기반 가설 (진단 아님)")
    hyps = report.get("hypotheses", [])
    if hyps:
        for h in hyps:
            lines.append(f"- {h.get('statement','')}")
            ev = h.get("evidence", [])
            if ev:
                lines.append(f"  - 근거: {', '.join(ev)}")
    else:
        lines.append("- (가설 없음)")
    lines.append("")

    lines.append("## 마무리")
    lines.append(report.get("summary", ""))

    return "\n".join(lines)


__all__ = [
    "build_report_json",
    "report_to_markdown",
]
