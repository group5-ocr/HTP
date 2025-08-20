# api/main.py
from __future__ import annotations
from typing import Any, Optional
from fastapi import FastAPI, UploadFile, Form, Body
from pydantic import BaseModel
import httpx, uuid

from api.deps import settings, SESS
from modules.htp_preprocess import preprocess_htp
from modules.report import build_report_json, report_to_markdown

# 그래프 노드 로직(그대로 재사용)
from graph.nodes.retrieve_rules import retrieve_rules
from graph.nodes.ask import ask
from graph.nodes.guard import guard

app = FastAPI(title="HTP Orchestrator API", version=settings.APP_VERSION)


# ---------- 스키마 ----------
class MessageIn(BaseModel):
    text: str

class PassThroughDetect(BaseModel):
    detect_json: dict[str, Any]
    page_role: Optional[str] = None
    child_name: str
    selected_type: Optional[str] = None  # house|tree|person (옵션)


# ---------- 유틸 ----------
async def call_detector(image: UploadFile, page_role: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=30.0) as cli:
        files = {"image": (image.filename, await image.read(), image.content_type)}
        data = {"page_role": page_role}
        r = await cli.post(settings.DETECTOR_URL, files=files, data=data)
        r.raise_for_status()
        return r.json()


def kickoff_state(child_name: str, pp: dict[str, Any]) -> dict[str, Any]:
    stype = pp.get("selected_type", "none")
    feats = pp.get(f"{stype}_features", {}) if stype in ("house", "tree", "person") else {}
    state: dict[str, Any] = {
        "name": child_name,
        "selected_type": stype,
        "features": feats,
        "step": 1,
        "history": [],
        "safety": False,
        # retrieve_rules가 채우는 필드:
        "rule_prompts": [],
        "cautions": [],
        # 최근 assistant 텍스트:
        "assistant": "",
    }
    return state


def run_first_turn(state: dict[str, Any]) -> dict[str, Any]:
    """retrieve_rules → ask 한 사이클 실행(1~3턴 시작 지점)"""
    state = retrieve_rules(state)  # RAG 룰 주입
    state = ask(state)            # 1턴 질문
    return state


def continue_turn(state: dict[str, Any], user_text: str) -> tuple[dict[str, Any], bool]:
    """
    사용자 입력 → guard → 종료/계속
    계속이면 ask 한 번 더 호출.
    return: (state, finished)
    """
    # 히스토리 기록
    state["history"] = state.get("history", []) + [{"role": "user", "text": user_text}]
    state["user"] = user_text

    # 안전 스캔/메시지 보강
    state = guard(state)

    # 종료 판정(10턴 초과 시)
    finished = state.get("step", 1) > 10
    if not finished:
        state = ask(state)
        finished = state.get("step", 1) > 10

    return state, finished


# ---------- 엔드포인트 ----------
@app.post("/sessions")
async def create_session(
    image: UploadFile | None = None,
    page_role: str | None = Form(None),
    child_name: str = Form(...),
    selected_type: str | None = Form(None),
    # 또는 JSON 바디로 detection 결과를 그대로 넘길 수도 있음(프런트에서 이미 감지한 경우):
    passthrough: PassThroughDetect | None = Body(None),
):
    """
    세션 생성:
    - (1) image+page_role → 디텍터 호출  or
    - (2) detect_json 그대로 전달(passthrough.detect_json)
    - 전처리 → 상태 초기화 → 첫 질문 생성
    """
    if passthrough and passthrough.detect_json:
        detect_json = passthrough.detect_json
        # 폼으로 넘어온 child_name/selected_type보다 Body가우선? → 여기선 Body 우선
        child_name = passthrough.child_name or child_name
        page_role = passthrough.page_role or page_role
        selected_type = passthrough.selected_type or selected_type
    else:
        if not image or not page_role:
            return {"error": "image+page_role 또는 detect_json 중 하나는 필수입니다."}
        detect_json = await call_detector(image, page_role)

    # 전처리
    pp = preprocess_htp(detect_json, selected_type=selected_type)

    # 상태 만들고 첫 턴 실행
    state = kickoff_state(child_name, pp)
    state = run_first_turn(state)

    # 세션 저장
    sid = str(uuid.uuid4())
    SESS[sid] = {
        "state": state,
        "detect": detect_json,
        "preprocess": pp,
        "versions": {
            "yolo": detect_json.get("meta", {}).get("model_version", "unknown"),
            "preprocess": settings.PREPROCESS_VERSION,
            "app": settings.APP_VERSION,
        },
    }

    return {
        "session_id": sid,
        "assistant": state.get("assistant", ""),
        "selected_type": state.get("selected_type", "none"),
    }