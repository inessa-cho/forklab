# ForkLab v0.1 사용자 가이드

## 1. 준비

저장소를 clone하고 README의 설치를 마친 뒤 다음 명령을 사용하세요. macOS CPU로 검증했습니다.

```sh
cd forklab
.venv/bin/forklab --help
```

다른 환경에서 새로 설치할 때만 `uv sync --locked --cache-dir work/uv-cache`를 실행합니다. BM25에는 모델과 torch가 필요 없습니다. Dense 의존성은 별도 선택 항목이며 `uv sync --locked --extra dense --cache-dir work/uv-cache`로 설치합니다. 이미 설치된 Dense 환경에서 기본 `uv sync`를 다시 실행하면 선택 의존성이 제거될 수 있습니다. 현재 검증 환경에서는 재설치 없이 `.venv/bin/forklab` 또는 `uv run --no-sync --offline forklab`을 쓰세요.

## 2. BM25 실험

아래 명령은 작업 폴더 `work/my-ir`에 처음 실행하는 예시입니다.

```sh
.venv/bin/forklab experiment create --template ir-baseline --id EXP-001 --workspace work/my-ir
.venv/bin/forklab experiment run EXP-001 --workspace work/my-ir
```

`experiments/EXP-001.yaml` 설정과 `datasets/sample_ir.json` 합성 데이터가 생성됩니다. 이미 같은 ID가 있으면 생성 명령은 오류로 종료하고 이전 파일은 유지합니다. `--id`를 생략하면 다음 빈 번호를 선택합니다. 설정 파일을 편집해 새 실험을 준비할 수 있습니다.

```yaml
schema_version: 1
experiment_id: EXP-001
dataset: sample_ir
retriever: bm25
seed: 42
metrics: [ndcg@10, recall@100]
parameters:
  k1: 1.5
  b: 0.75
  epsilon: 0.25
```

현재 데이터셋 키는 `sample_ir`만 지원합니다. 문서·질의·qrels는 JSON에서 변경할 수 있지만 ID 참조와 relevance(0~4)는 유효해야 합니다. 파일 2 MiB, 문서/질의 각각 최대 1,000개, 본문 10,000자 한도입니다. YAML은 중복 키, 알 수 없는 필드, 잘못된 타입·범위·alias를 거부합니다.

## 3. Dense·Hybrid

모델은 저장소에 포함되지 않습니다. [모델 준비](MODEL_SETUP.md)를 먼저 수행하고 모델 경로를 명시하세요.

```sh
.venv/bin/forklab experiment create --template ir-baseline --id EXP-002 --retriever dense --model-path "$PWD/work/models/all-MiniLM-L6-v2" --workspace work/my-ir
.venv/bin/forklab experiment create --template ir-baseline --id EXP-003 --retriever hybrid --model-path "$PWD/work/models/all-MiniLM-L6-v2" --workspace work/my-ir
.venv/bin/forklab experiment run EXP-002 --workspace work/my-ir
.venv/bin/forklab experiment run EXP-003 --workspace work/my-ir
```

Dense는 CPU 1 thread, batch 8, 정규화한 384차원 벡터의 cosine 유사도를 사용합니다. Hybrid는 BM25와 Dense 순위의 동일 가중 RRF `1/(60+rank)` 합계입니다. 동점은 문서 ID 순서로 결정합니다. `seed` 기본값은 42입니다.

모델 ID는 `sentence-transformers/all-MiniLM-L6-v2`, revision은 `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`로 고정되어 있습니다. 모델 파일과 `manifest.json`이 없거나 해시가 다르면 실패합니다. **실험 명령은 모델이나 데이터를 자동 다운로드하지 않습니다.** 다른 컴퓨터에서는 승인된 모델 폴더를 준비한 뒤 경로를 지정하세요. 이번 버전에는 범용 모델 다운로드 명령을 추가하지 않았습니다.

## 4. 재실행·비교

```sh
.venv/bin/forklab experiment run EXP-001 --workspace work/my-ir
.venv/bin/forklab compare EXP-001 EXP-002 EXP-003 --workspace work/my-ir
```

재실행할 때마다 `results/<실험 ID>/<고유 Run ID>/`를 생성합니다. 이전 결과를 덮어쓰지 않습니다. 설정과 데이터 스냅샷, 순위, 지표, 실행 환경, 코드 해시, Git 정보, 모델 해시가 저장됩니다. Git 저장소가 아니거나 HEAD를 읽을 수 없는 환경에서는 commit을 `null`과 사유로 기록합니다. Git 저장소로 관리되는 소스에서는 commit·dirty 상태를 읽어 기록하며 Git 자체를 변경하지 않습니다.

비교 CSV에는 각 실험의 **최신 성공 Run**이 선택되고 Run ID가 명시됩니다. 최근 실행이 실패했더라도 이전 성공 Run이 선택될 수 있으므로 CSV의 Run ID를 확인하세요. 데이터·qrels 파일 해시 또는 평가 버전이 다르면 비교를 거부합니다. 실험마다 다른 설정은 의도된 비교 대상이며, 같은 실험 ID를 중복 지정할 수 없습니다.

## 5. 결과 해석과 실패

- `metrics.json`: nDCG@10, Recall@100, 경과 시간, CPU 시간, 프로세스 peak RSS, 성공/실패.
- `metadata.json`: 모델·데이터·소스 해시, seed, 버전, 플랫폼, 실제 파라미터, 오류 종류 및 요약.
- `config.yaml`, `dataset.json`: 실행 시점 스냅샷.
- `rankings.json`: 질의별 문서 순위와 점수. 성공한 경우 생성됩니다.

경과 시간·CPU 시간은 데이터 읽기부터 모델 검증·검색·평가까지이며 Python/CLI 시작, 환경 메타데이터 수집과 최종 저장 시간은 제외합니다. 메모리는 프로세스 전체 수명의 최대 RSS이므로 라이브러리 import와 앞선 실행의 영향도 포함합니다. 비교 예시는 각 Run을 별도 CLI 프로세스로 측정했습니다.

설정 검사에서 거부된 입력은 Run을 생성하지 않습니다. 실행 중 모델 누락·해시 오류·데이터 오류 등은 실패 Run을 남기고 종료 코드 1을 반환합니다. 디스크 자체에 쓰지 못하는 경우에는 기록 파일도 생성되지 않을 수 있습니다. 실패 Run을 성공으로 대체하지 않습니다.

현재 fixture는 영어 문서 12개, 질의 4개입니다. **연구 벤치마크가 아닙니다.** 문서 수가 100보다 적으므로 Recall@100은 전체 문서를 반환하면 항상 1입니다. 일반적인 검색 품질이나 통계적 유의성을 주장할 수 없습니다.

## 6. 코드 분석 기능

```sh
.venv/bin/forklab analyze https://github.com/dbader/schedule --request "Extend Scheduler job tag filtering" --workspace work/code-analysis
.venv/bin/forklab spec --analysis work/code-analysis/analysis/ANALYSIS_ID
```

분석 결과는 정적 키워드 기반 초안입니다. 외부 코드는 실행하지 않습니다. 실제 Claude 호출은 비활성화되어 있으며 `claude_prompt.md`를 검토한 뒤 수동으로 전달하세요. 공개 저장소만 지원하고 기존 프로젝트·Git 설정을 변경하지 않습니다.

## 7. 검사

```sh
just check
FORKLAB_MODEL_PATH="$PWD/work/models/all-MiniLM-L6-v2" just model-check
```

기본 검사는 오프라인 단위/fixture 테스트이며 실제 모델 테스트와 네트워크 테스트를 제외합니다. `model-check`는 실제 로컬 모델 테스트이며 모델이 없으면 통과하지 않습니다. 네트워크 접근을 차단해 자동 다운로드가 없음을 검사합니다. 모델 해시 테스트는 원본 파일을 변경하지 않습니다.
