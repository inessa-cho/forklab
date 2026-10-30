# 선택 Dense 모델 준비

BM25에는 이 단계가 필요 없습니다. Dense/Hybrid 실행은 모델이 없으면 오류를 기록하며 자동 다운로드하지 않습니다.

모델: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

- 고정 revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- 모델 라이선스: Apache-2.0 (모델 카드 확인)
- 아래 11개 파일: 총 91,578,415 bytes (약 91.6 MB)
- 선택 의존성은 별도 수백 MB 다운로드·추가 디스크가 필요합니다. 크기는 OS/플랫폼에 따라 다릅니다.
- 작은 macOS CPU 검증에서는 약 550 MiB 프로세스 peak RSS를 관측했습니다. 이는 보장된 최소 RAM이나 일반 성능 수치가 아닙니다.
- 영어 일반 문장 임베딩 모델이며 한국어·전문 검색 도메인 성능을 검증하지 않았습니다.

다운로드 비용과 라이선스를 확인하고 아래 명령을 명시적으로 실행하세요. 전체 모델 저장소를 clone하지 않고 필요한 파일만 받습니다.

```sh
uv sync --locked --extra dense --cache-dir work/uv-cache
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .venv/bin/hf download \
  sentence-transformers/all-MiniLM-L6-v2 \
  1_Pooling/config.json README.md config.json config_sentence_transformers.json \
  model.safetensors modules.json sentence_bert_config.json special_tokens_map.json \
  tokenizer.json tokenizer_config.json vocab.txt \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --local-dir work/models/all-MiniLM-L6-v2 --max-workers 1
cp templates/all-minilm-manifest.json work/models/all-MiniLM-L6-v2/manifest.json
```

manifest는 최초 검증에서 공식 LFS SHA256(가중치)와 Git blob ID(작은 파일)를 대조해 기록한 SHA256 목록입니다. 다른 파일로 manifest를 재생성해 검증을 무력화하지 마세요. 파일이 다르면 다운로드 revision과 파일을 확인하세요.

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
from forklab.retrieval import MODEL_REVISION, model_identity
result = model_identity(Path('work/models/all-MiniLM-L6-v2'), MODEL_REVISION)
print('Verified model files:', len(result['sha256']))
PY
FORKLAB_MODEL_PATH="$PWD/work/models/all-MiniLM-L6-v2" just model-check
```

실행 시 `local_files_only=True`, `trust_remote_code=False`, `token=False`, CPU 및 safetensors를 사용합니다. manifest와 가중치는 별도 서명 체계가 아니며 승인된 원본에서 준비해야 합니다. 모델 가중치·캐시·개인 토큰을 Git에 추가하지 마세요.
