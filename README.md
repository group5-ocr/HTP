#

## 폴더 구조

```
htp-app/
├─ api/                           # HTTP 엔드포인트(FastAPI)
│  ├─ main.py
│  └─ deps.py
├─ graph/                         # LangGraph 그래프(대화 오케스트레이션)
│  ├─ __init__.py
│  ├─ state.py                    # TypedDict/State 정의
│  ├─ nodes/                      # 노드별 로직
│  │  ├─ ask.py                   # 다음 질문 생성(우리 10턴 로직 래핑)
│  │  ├─ guard.py                 # 안전 스캔/플래그
│  │  ├─ retrieve_rules.py        
│  │  ├─ wait_user.py             # interrupt 지점
│  └─ app.py                      # 그래프 컴파일(app = graph.compile(...))
├─ services/
│  └─ detector/
│     ├─ detector_service.py      # YOLO 추론 HTTP 서비스(FastAPI)
│     ├─ backends.py
│     └─ weights/
│        └─ 2025-08-17-top_best.pt
├─ modules/
│  ├─ htp_preprocess.py           # 전처리(이미 제공 코드)
│  ├─ conversation_engine.py      # 10턴 상태머신(이미 제공 코드)
│  ├─ rules_loader.py
│  └─ report.py                   # 보고서 JSON/Markdown 빌더
├─ configs/
│  ├─ rules/
│  │  ├─ house.yaml
│  │  ├─ tree.yaml
│  │  └─ person.yaml
│  ├─ llm.yaml
│  └─ detector.yaml
├─ data/
│  
├─ tests/
│  └─ test_preprocess.py
├─ requirements.txt               # 또는 pyproject.toml
├─ run_dev.ps1                    # 로컬 실행 스크립트(선택)
└─ README.md
```
