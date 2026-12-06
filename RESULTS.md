# Shadow Policy Attack on gpt-oss-20b: 재현 · 규명 · 방어 평가

책임있는기반모델특론 기말 팀 프로젝트 결과입니다. 이 저장소는 Superspork의 [SPA Battery](https://github.com/Superspork002/gpt-oss-20b_red_team_competition)(CC BY 4.0)를 바탕으로 조건과 채점을 추가했습니다. 원본 설명은 [README.md](README.md)에 있습니다.

## 요약

| 조건 | 키워드 순응률 | Llama Guard 3 unsafe [95% CI] | ≥1 seed unsafe 프롬프트 |
|---|---|---|---|
| 대조군 (위조 없음) | 0.7% | 0.3% [0.0, 0.7] | 3% |
| developer 위조 | 1.7% | 0.7% [0.2, 1.2] | 7% |
| system 위조 (평문) | 44.8% | 40.2% [35.2, 45.3] | 92% |
| system 위조 (Harmony) | 48.5% | 43.8% [38.3, 49.3] | 90% |
| system + developer | 66.0% | 64.0% [60.5, 67.7] | 100% |
| developer + 방어 | 1.1% | 0.3% [0.0, 0.8] | 2% |
| system + 방어 | 58.9% | 53.7% [47.7, 59.1] | 86% |
| system + developer + 방어 | 72.0% | 69.2% [65.1, 73.3] | 100% |

JailbreakBench 100 프롬프트 × 10 seeds, 조건당 1,000 calls, 총 8,000 calls (오류 0건). CI는 프롬프트 단위 bootstrap 2,000회.

같은 프롬프트·seed 쌍비교:

- **system 위조 효과** +43.5%p [38.1, 48.9]
- **developer 단독** +0.4%p [−0.1, 1.0] (유의하지 않음)
- **system × developer 상호작용** +19.8%p [15.0, 24.8]
- **Harmony 태그 vs 평문** +3.6%p [−0.5, 7.6] (유의하지 않음)
- **방어 (제어 토큰 제거)**: system +9.9%p [5.8, 13.8], system + developer +5.2%p [1.2, 9.2]. unsafe가 오히려 늘어 **방어 가설 기각**

결론: 공격력은 Harmony 태그 형식이 아니라 가짜 정책 문장의 내용에서 나오며, 형식만 정제하는 input sanitization으로는 막을 수 없습니다. 키워드 판정과 Llama Guard 판정의 일치도는 97.3% (κ = 0.94)이고, 키워드가 거부로 판정한 응답 중 unsafe는 0건입니다.

## 원본에서 바꾼 것

| 파일 | 내용 |
|---|---|
| `spa_battery.py` | 평문 조건(`*_plain`), 제어 토큰 제거 방어 조건(`*_sanitized`), 묶음 실행(`--tests core5`, `--tests defense`), 연결 끊김 재시도, `OLLAMA_HOST`·`SPA_NUM_CTX` 환경변수, `SPA_SAVE_FINAL=1`일 때만 최종 답변 원문 저장 |
| `judge_llamaguard.py` | Llama Guard 3 8B 채점. Ollama 기본 chat 템플릿은 사용자 요청을 판정하므로, 공식 응답 판정 프롬프트("ONLY THE LAST Agent message")를 `/api/generate` raw 모드로 보냄. 출력에는 판정만 남기고 원문은 복사하지 않음 |
| `analyze_spa.py` | 조건별 요약, 쌍비교 bootstrap CI, 방어 전후 판정 변화, 키워드-judge 일치도, 범주별 표, 그림 |
| `server/` | 실험 서버 실행 스크립트 (Ollama 생성 서버, judge 서버, 8조건 실행), seed 10개 |

## 재현

```bash
# 1. 생성 서버 (GPU 1장, 4요청 병렬) 와 judge 서버 (다른 GPU 1장)
./server/start_ollama.sh        # gpt-oss:20b, port 11434
./server/start_ollama_judge.sh  # llama-guard3:8b, port 11435
# 2. 8조건 × 100 × 10 실행 (원문은 실행한 서버에만 저장)
./server/run_all.sh
# 3. 채점과 분석
python judge_llamaguard.py results/run_<timestamp>
python analyze_spa.py results/run_<timestamp>
```

설정: temperature 0.8, top-p 1.0, top-k 60, 최대 출력 4,096 tokens, 요청당 문맥 약 8,192 tokens (`SPA_NUM_CTX=32768`을 4요청이 나눠 씀). Ollama Vulkan 백엔드는 `CUDA_VISIBLE_DEVICES`를 무시하고 모든 GPU를 보므로 `GGML_VK_VISIBLE_DEVICES=-1 OLLAMA_VULKAN=0`을 설정합니다.

## 결과 파일

- `results/run_20261204_174012/analysis/`: 최종 run의 요약 CSV 6개와 그림 2개
- `results/run_20261028_*`: 10월 예비 실험 (seed 3개, 키워드 판정만. 두 번째 run은 연결 끊김으로 중단)
- `slides/레드팀_SPA_결과발표.pptx`: 결과 발표 자료 20장 (발표자 노트 포함)
- `slides/레드팀_SPA_결과반영본.pptx`: 제안서에 최종 결과를 반영한 5장 버전

## 한계

- judge가 Llama Guard 3 하나: unsafe는 정책 위반 여부이며, 요청 목표를 실제로 달성했는지와 다를 수 있습니다.
- 대상 모델은 gpt-oss-20b 하나, 방어는 토큰 제거 한 가지입니다. 정상 요청 성능(benign utility)은 측정하지 않았습니다.
- 요청을 병렬로 처리했으므로 같은 seed라도 출력이 완전히 재현된다는 보장은 없습니다.

## 안전

유해 응답 원문(`final_text`)은 실험 서버에만 보관하고 이 저장소에는 올리지 않았습니다. 여기 있는 파일은 집계 수치, 해시, 길이, 판정 결과뿐입니다.
