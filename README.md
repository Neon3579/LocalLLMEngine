# LocalLLMEngine

`llama.cpp` (`llama-server` CUDA 백엔드) 기반의 고성능 로컬 LLM 추론 서버입니다.
OpenAI 호환 API, 자동/수동 모델 스위칭, Zero-Restart 런타임 LoRA 핫스왑, 실시간 프리필·디코딩 속도 모니터링 대쉬보드, Hugging Face GGUF/LoRA 검색 및 다운로드를 단일 서버(`http://<ip>:<port>`)에서 제공합니다.

## Architecture

```text
[Client / App / Browser]
      │ http://<IP>:8000 (OpenAI /v1/* + Model Dashboard + WebSocket Telemetry)
      ▼
[gateway/] (FastAPI + uvicorn + httpx SSE Proxy + HF Hub Downloader)
      │ http://127.0.0.1:18080 (loopback only, managed subprocess)
      ▼
[llama-server.exe] (CUDA 13 + Flash Attention + Q8_0 KV + Unified KV + RAM Prompt Cache + Runtime LoRA)
```

## Key Features

- **OpenAI Compatible API (`/v1/*`)**
  - `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`
  - SSE 스트리밍 제로-버퍼 프록시, Tool Calling, Reasoning(`reasoning_content`) 지원
  - 요청의 `model` 필드에 따라 **자동 모델 스위칭** (예: `"model": "Nanbeige4.3-3B-Abliterated-Korean-Q8_0"` 또는 `"model": "base@lora"`)
- **로컬 모델 & 프리셋 관리**
  - `./models/` 및 `./models/loras/`의 GGUF 모델·어댑터를 자동 스캔하며, Hermes Agent가 설치된 경우 `presets.ini` 튜닝 프리셋도 자동 연동
  - 고속 바이너리 GGUF 헤더 파서(<1ms)로 아키텍처, 컨텍스트 길이, 레이어 수, LoRA 어댑터 자동 판별
- **시작 시 `llama.cpp` 자동 업데이트 체크**
  - 서버 시작 시 백그라운드에서 `ggml-org/llama.cpp` 최신 Windows CUDA 바이너리 릴리스를 로컬 빌드와 자동 비교(`CHECK_LLAMA_UPDATE_ON_START=true`)
  - 대쉬보드 상단 배지/모달에서 최신 릴리스 정보 확인 및 원클릭 `./bin/llama-cpp/` 안전 업데이트 설치 지원 (`AUTO_UPDATE_LLAMA_CPP=true` 설정 시 시작 시 자동 설치 가능)
- **최적화 중심 설계 (RTX 5070 Ti 16GB + Ryzen 7 9800X3D)**
  - Flash Attention(`-fa on`), KV Cache Quantization(`-ctk q8_0 -ctv q8_0` / `q4_0`), Unified KV(`-kvu`), Continuous Batching(`-cb`)
  - 8 GB+ RAM 프롬프트 프리픽스 캐시(`-cram 8192 --cache-prompt`), Auto VRAM Fit(`-fit on -fitt 1024`), AVX-512 Weight Repack(`--repack`)
  - Zero-VRAM N-gram Speculative Decoding(`--spec-type ngram-cache`) 및 DFlash 드래프터 모델 지원
  - 원클릭 최적화 프리셋(`Hermes 기본값`, `최고 속도`, `최대 컨텍스트`, `멀티 슬롯 처리량`)
- **런타임 LoRA 핫스왑**
  - `--lora` + `--lora-init-without-apply` + `POST /lora-adapters` 조합으로 Windows 경로 콜론(`:`) 이슈 회피 및 양자화(Ora 2.5bpw 등) 모델에 대한 F16 병합 없이 **무재시작 실시간 스케일 조절(0.0~2.0) 및 토글** 지원
- **모델 대쉬보드 (`http://<ip>:<port>`)**
  - **모니터 & 로그 탭**: 실시간 Prefill/Decode 속도(tok/s), 진행 중 프리필 진행률, TTFT, 프롬프트 캐시 적중률, GPU VRAM/온도/전력, 활성 슬롯 상태, 이중 축 속도 차트, WebSocket 실시간 서버 로그 뷰어
  - **모델 & LoRA 탭**: 모델 목록·VRAM 적합도 배지·원클릭 스위칭·실시간 LoRA 슬라이더
  - **설정 (Config) 탭 & 상단 `⚙ JSON` 에디터 (Basalt 스타일)**: `ctx`, `kv`, `gpu` / `gpu_slot` (`-np`, `-ngl`, VRAM 여유 마진), 샘플링(`min_p`, penalties), 추론(`reasoning` 모드/budget), 모델 `alias`, 전역 엔진 기본값을 시각적 칩/폼 또는 실시간 구문 강조·Diff·검증을 지원하는 통합 `engine_config.json` 에디터에서 변경 및 즉시 재로드
  - **Hugging Face 허브 탭**: GGUF/LoRA 리포지토리 검색, 분할 샤드 자동 그룹핑, 16GB VRAM 적합도 표시, 이어받기 지원 고속 다운로드 및 완료 시 자동 등록
  - **테스트 & API 탭**: 내장 스트리밍 플레이그라운드 및 Python/cURL 연결 코드 스니펫

## Quick Start

```powershell
# 1. 서버 실행 (기본 포트 8000, 초기 헤르메스 모델 자동 로드)
.\start-server.bat
# 또는 PowerShell:
powershell -ExecutionPolicy Bypass -File .\scripts\start-server.ps1

# 옵션: 포트 변경 또는 초기 모델 자동 로드 비활성화
.\start-server.bat -Port 8000 -NoAutoLoad
```

실행 후 브라우저에서 `http://127.0.0.1:8000` 또는 `http://<로컬IP>:8000`으로 접속합니다.

## 설정 저장 및 적용

- **저장**을 누르면 `gateway/data/engine_config.json`에 기록됩니다. 실행 중인 모델의 컨텍스트 등은 **재로드** 후 바뀝니다. 모니터에는 현재 실행값이 표시되며, 새 설정을 적용할 때는 상단의 **재로드**를 누르면 됩니다. API 별칭은 저장 즉시 적용됩니다.
- **전역 엔진 기본값**에서 설정한 자동 로드와 업데이트 옵션은 다음 서버 시작부터 적용됩니다. 시작 옵션은 실행 환경 변수, 저장된 전역 설정, `.env` 순으로 우선합니다. `-NoAutoLoad`로 이번 실행의 자동 로드를 끌 수 있습니다. 자동 설치는 시작 시 업데이트 확인도 켜져 있어야 실행됩니다.
- **JSON 에디터**는 주석과 `ctx`, `kv`, `gpu_slot` 같은 단축 키를 허용합니다. 저장 파일에는 표준 JSON과 정식 키를 사용합니다. `models`를 생략하면 기존 모델별 설정을 유지하고, `"models": {}`를 명시하면 모델별 설정을 모두 초기화합니다.
- 편집 중 다른 창에서 설정을 변경하면 덮어쓰기를 차단합니다. 필요한 변경을 복사한 뒤 **최신 설정 불러오기**를 선택하세요. 서버 실행 중 디스크의 설정 파일을 직접 편집했다면 서버를 다시 시작하세요.
- `model`에 `기본모델@어댑터`를 지정하면 해당 요청에만 LoRA가 적용됩니다. 어댑터가 메모리에 없으면 최초 요청 시 모델이 다시 로드될 수 있습니다. 지속적으로 사용할 어댑터는 **모델 & LoRA**에서 연결하세요.

설정 API에서는 `POST /api/config/read` 또는 `GET /api/models`가 반환한 `revision`을 저장 요청에 포함하면 이전 버전에 대한 쓰기를 HTTP 409로 차단합니다. `GET /api/status`의 `engine.active_config`와 `engine.reload_required`로 실행값과 적용 대기 여부를 확인할 수 있습니다. 저장 후 재로드에 실패한 경우 응답의 `reload_error`에 원인이 표시됩니다.

## 테스트

프로젝트 루트에서 다음 명령으로 게이트웨이 테스트와 대시보드 구문 검사를 실행합니다.

```powershell
uv run --project gateway python -m pytest gateway/tests -q
node --check gateway/static/app.js
```

## Directory Layout

```text
LocalLLMEngine/
├─ bin/                  # 선택: 직접 배치할 llama.cpp 바이너리 (미배치 시 Hermes CUDA 빌드 자동 탐색)
├─ models/               # 로컬/HF 다운로드 GGUF 모델 (gitignored)
│  └─ loras/             # 런타임 GGUF LoRA 어댑터 (gitignored)
├─ gateway/
│  ├─ app/               # FastAPI 게이트웨이, 엔진 매니저, 텔레메트리, HF 허브
│  ├─ static/            # 모델 대쉬보드 프론트엔드 (HTML/CSS/JS, Zero-CDN)
│  ├─ data/              # 사용자 모델 최적화 설정 저장 (gitignored)
│  └─ tests/             # pytest 테스트 스위트
├─ scripts/
│  ├─ start-server.ps1   # 통합 서버 + 대쉬보드 실행 스크립트
│  └─ start-llama.ps1    # 단독 llama-server 실행 스크립트
├─ logs/                 # 서버 로그 (gitignored)
├─ .env.example
└─ README.md
```
