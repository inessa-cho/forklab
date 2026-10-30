# 출처와 라이선스

ForkLab 소스와 소규모 합성 IR fixture는 이 프로젝트를 위해 작성했습니다. 외부 저장소의 소스를 복사하여 포함하지 않습니다. ForkLab 자체에 공개 재사용 라이선스는 아직 부여하지 않았습니다([LICENSE](../LICENSE)). 저장소 공개 여부와 라이선스 선택은 별개입니다.

## 실행 의존성

아래는 검증 환경의 패키지 메타데이터 기준입니다. 각 배포물의 LICENSE/NOTICE가 우선하며 전이 의존성은 각자의 조건을 따릅니다. 버전·배포 URL·해시는 `uv.lock`에 있습니다. 패키지 바이너리는 이 저장소에 재배포하지 않습니다.

| 구성 요소 | 출처 | 라이선스 정보 |
|---|---|---|
| rank-bm25 | https://github.com/dorianbrown/rank_bm25 | Apache-2.0 |
| PyYAML | https://pyyaml.org/ | MIT |
| NumPy | https://numpy.org/ | BSD-3-Clause 중심; wheel에 0BSD/MIT/Zlib/CC0-1.0 등 포함 |
| sentence-transformers | https://github.com/huggingface/sentence-transformers | Apache-2.0 |
| PyTorch | https://github.com/pytorch/pytorch | 배포물에 BSD-3-Clause, Apache-2.0, LLVM-exception, BSD-2-Clause, BSL-1.0, ISC, MIT, Zlib 등 포함 |
| all-MiniLM-L6-v2 | https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 | Apache-2.0; 가중치 미포함 |

개발 도구는 pytest, pytest-cov, ruff, mypy, types-PyYAML 및 hatchling을 사용하며 lockfile에 고정합니다. Git·Python·uv·just는 사용자 환경의 도구입니다.

## 검증 자료와 알고리즘

- 공개 코드 분석 검증: [dbader/schedule](https://github.com/dbader/schedule), [MIT license](https://github.com/dbader/schedule/blob/82a43db1b938d8fdf60103bd41f329e06c8d3651/LICENSE.txt). 검증 commit은 `82a43db1b938d8fdf60103bd41f329e06c8d3651`. 대상 코드는 실행하거나 저장소에 포함하지 않았습니다.
- IR fixture: 프로젝트 작성 영어 문서 12개·질의 4개·graded qrels. 외부 연구 데이터셋이 아니며 연구 벤치마크 성능을 주장하지 않습니다.
- BM25: rank-bm25의 BM25Okapi 구현 사용.
- Dense: 지정 모델의 정규화 임베딩 dot product(cosine).
- Hybrid: 동일 가중 reciprocal rank fusion, `sum(1/(k+rank))`, 기본 `k=60`.
- 평가: gain `2^relevance-1`, discount `log2(rank+1)` 기반 nDCG@10; relevance>0 기반 Recall@100; 질의별 macro 평균.
