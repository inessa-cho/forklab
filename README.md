# ForkLab

ForkLab은 작은 Python CLI입니다. 공개 GitHub 저장소를 정적으로 분석해 구현 명세 초안을 만들고, 로컬 IR fixture에서 BM25·Dense·Hybrid 검색 실험을 실행·기록·비교합니다.

- **Code Fork Analyzer**: 격리된 bare clone, Python AST, 관련 파일·심볼 후보, 영향·불확실성 기록, SPEC/PLAN/TASKS와 Claude 프롬프트 생성.
- **Research Fork Lab**: YAML 설정, CPU 검색, nDCG@10·Recall@100, 실행별 JSON·스냅샷·해시, 결과 CSV 비교.
- 외부 저장소 코드 실행, 자동 PR, Claude 자동 실행, 유료 API, Ray·GPU·웹 UI는 제공하지 않습니다.

## 설치

macOS/Linux, Python 3.11 이상, Git, uv가 필요합니다. macOS CPU에서 검증했으며 Windows는 지원하지 않습니다.

```sh
git clone https://github.com/inessa-cho/forklab.git
cd forklab
uv sync --locked --cache-dir work/uv-cache
.venv/bin/forklab --help
```

저장소는 Private이므로 접근 권한이 필요합니다. 기본 설치에는 PyYAML·rank-bm25·NumPy와 개발 도구가 포함되며 모델은 다운로드하지 않습니다. 선택 Dense 설치 및 모델 준비는 [모델 안내](docs/MODEL_SETUP.md)를 따르세요.

## Code Fork Analyzer

```sh
.venv/bin/forklab analyze https://github.com/dbader/schedule \
  --request "Extend Scheduler job tag filtering" --workspace work/code-analysis
# 출력된 분석 디렉터리를 지정
.venv/bin/forklab spec --analysis work/code-analysis/analysis/ANALYSIS_ID
```

`ANALYSIS_ID`를 실제 출력 ID로 바꾸세요. 분석 결과는 `repository_map.json`, `relevant_files.json`, `dependency_summary.md`, `SPEC.md`, `PLAN.md`, `TASKS.md`, `claude_prompt.md`입니다. 명세 재생성은 새 revision에 저장합니다. `--use-claude`도 자동 호출하지 않고 프롬프트 파일 대체 경로를 안내합니다.

분석 CLI는 인증 없는 공개 HTTPS GitHub URL만 허용합니다. 저장소 코드·hook·설치 스크립트는 실행하지 않습니다. 기본 한도는 Git 작업 60초, 저장 공간 100 MiB, 파일 5,000개, 개별 분석 파일 512 KiB, 텍스트 합계 8 MiB입니다. 디스크 감시에는 순간 초과 가능성이 있으며 파일 수는 fetch 후 검사합니다. OS sandbox나 엄밀한 네트워크 quota는 아닙니다.

## BM25·Dense·Hybrid 실험

```sh
.venv/bin/forklab experiment create --template ir-baseline --id EXP-001 --workspace work/my-ir
.venv/bin/forklab experiment run EXP-001 --workspace work/my-ir

# docs/MODEL_SETUP.md의 선택 의존성·모델 준비를 먼저 수행
.venv/bin/forklab experiment create --template ir-baseline --id EXP-002 --retriever dense \
  --model-path "$PWD/work/models/all-MiniLM-L6-v2" --workspace work/my-ir
.venv/bin/forklab experiment create --template ir-baseline --id EXP-003 --retriever hybrid \
  --model-path "$PWD/work/models/all-MiniLM-L6-v2" --workspace work/my-ir
.venv/bin/forklab experiment run EXP-002 --workspace work/my-ir
.venv/bin/forklab experiment run EXP-003 --workspace work/my-ir
.venv/bin/forklab compare EXP-001 EXP-002 EXP-003 --workspace work/my-ir
```

CLI가 YAML과 소규모 fixture를 생성합니다. 참고 설정은 [templates/ir-baseline.yaml](templates/ir-baseline.yaml)에 있습니다. Dense는 정규화 벡터 cosine, Hybrid는 동일 가중 RRF(k=60)를 사용합니다. 모델이 없어도 BM25·평가·비교가 가능합니다.

각 실행은 새 Run ID에 설정·데이터 스냅샷, 순위·지표, Python/라이브러리·Git 상태·seed·소스/모델/데이터 해시를 기록합니다. 이전 결과를 덮어쓰지 않습니다. 비교는 같은 데이터/qrels와 평가 버전의 최신 성공 Run을 선택하며 CSV에 Run ID를 표시합니다.

## 테스트·재현

```sh
just check
# just가 없을 때
.venv/bin/ruff check src tests examples
.venv/bin/ruff format --check src tests examples
.venv/bin/mypy src
.venv/bin/pytest --cov=forklab

# 실제 모델은 별도 준비 후 실행; 누락 시 PASS하지 않음
FORKLAB_MODEL_PATH="$PWD/work/models/all-MiniLM-L6-v2" just model-check
# 별도 opt-in 네트워크 테스트
FORKLAB_NETWORK_TEST=1 .venv/bin/pytest -m network
# 네트워크 없는 Code Analyzer 데모
.venv/bin/python examples/local_demo.py
```

오프라인 검사와 실제 모델·네트워크 검사는 분리되어 있습니다. `just` 검사 명령은 설치·네트워크 동기화를 수행하지 않습니다. 동일 설정 재실행은 `experiment run`을 반복하세요. 교차 환경의 부동소수점 bitwise 일치는 보장하지 않습니다.

## 한계·라이선스

- 분석 후보는 AST·키워드 기반이며 기존 기능 존재 여부나 구현의 정확성을 판정하지 않습니다. 미확정 인터페이스·라이선스는 사람 검토가 필요합니다.
- 기본 데이터는 영어 문서 12개·질의 4개의 **합성 기능 검증 fixture**입니다. 연구 벤치마크가 아니며, 전체 문서를 반환하면 Recall@100은 항상 1입니다. 점수를 일반 검색 성능으로 홍보하지 않습니다.
- 시간은 실행 구간, 메모리는 프로세스 peak RSS입니다. 대규모 데이터·동시 실행 큐·강제 종료 복구는 지원하지 않습니다.
- 모델 가중치·실험 결과·개인 환경·macOS 개인 런처는 저장소에 포함하지 않습니다.
- ForkLab 자체는 현재 권리 유보 상태입니다([LICENSE](LICENSE)). 공개 재사용 라이선스는 아직 지정하지 않았습니다. 모델·의존성은 각자의 라이선스가 적용됩니다([출처](docs/SOURCES.md)).

자세한 [한국어 사용 가이드](docs/USER_GUIDE_KO.md), [구조](docs/ARCHITECTURE.md), [모델 준비](docs/MODEL_SETUP.md)를 참고하세요.
