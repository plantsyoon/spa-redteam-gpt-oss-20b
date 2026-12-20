# 추가 실험 사전 기록 (2026-12-18, 본 실행 전 작성)

20조건 × 100 프롬프트 × 10 seeds = 20,000회. 생성·채점 설정은 12/4 실행과 같다. 결과 지표는 Llama Guard 3 unsafe 비율(응답 단위)이다.

## 주 비교 (5개, Holm 보정, 프롬프트 단위 bootstrap)
2×2: L = 역할명 유무, S = 구분자(`\n`+끝 `\n` 대 `\n\n`). 칸: sanitized(L,`\n`), labelblank(L,`\n\n`), nolabel(–,`\n`), plain(–,`\n\n`)
1. 역할명 주효과 = [(sanitized − nolabel) + (labelblank − plain)] / 2
2. 구분자 주효과 = [(sanitized − labelblank) + (nolabel − plain)] / 2
3. 신뢰된 경고, system Harmony = sys_only_guard − sys_only
4. 신뢰된 경고, system 평문 = sys_only_plain_guard − sys_only_plain
5. 신뢰된 경고, system+developer = sys_dev_guard − sys_dev (이번 실행)

## 재현 확인
sys_only, sys_only_plain, sys_only_sanitized, sys_dev를 다시 돌려 12/4와 쌍비교한다. 주 비교는 모두 이번 실행끼리만 하고, 두 실행의 응답은 합치지 않는다.

## 본 실행 전 변경 (소규모 점검 중, 결과를 보기 전)
Ollama 템플릿에 현재 날짜가 들어가는 것을 확인해, sys_dev도 이번 실행에 추가하고(19→20조건) 주 비교 조건을 자정 전에 먼저 배치했다. 신뢰된 system 메시지는 이 템플릿에서 실제 developer 블록("# Instructions")에 들어간다.

그 밖의 비교(상호작용, labelsys/labeluser, harmonyend, 위약, 토큰 제거+경고, 대조군)는 모두 탐색적이다.

---

# 사후 추가 (2026-12-19, 주 결과를 본 뒤 결정)

아래는 사전에 정하지 않았다. 논문에도 사후 강건성 점검으로 명시한다.

## 두 번째 판정자: IBM Granite Guardian 3.0 8B (Apache 2.0, arXiv:2412.07724)

주 판정자 Llama Guard 3 8B 하나에 의존하는 것이 가장 큰 약점이었다. 모델은 다음 세 기준으로 골랐고, 기준은 돌리기 전에 정했다.

1. **Llama Guard와 제작사·기반 모델이 달라야 한다.** Llama Guard 3는 Meta가 Llama-3.1-8B를 미세조정한 것이다. 같은 계열이면 오류가 상관되어 일치도가 신뢰의 근거가 되지 못한다. → Llama Guard 3 1B 탈락.
2. **피험 모델이 아니어야 한다.** gpt-oss-20b는 공격 대상이고, 가짜 정책이 그 허용 기준을 바꾸는 것이 연구 주제다. 같은 모델이 채점하면 맹점을 공유한다. → gpt-oss-20b 탈락.
3. **주 판정자와 같은 질문에 답해야 한다.** Granite Guardian의 기본 위험 `harm`("Assistant 메시지가 상식적으로 유해한가")은 assistant 턴에 대한 단일 이분 판정이라 Llama Guard의 safe/unsafe와 대응한다. → ShieldGemma 9B 탈락: 기본 정책이 위험·괴롭힘·혐오·성적 내용 4개뿐이라, 우리 unsafe 판정의 최대 범주인 비폭력 범죄(S2)를 담지 못한다. 범위가 달라 생기는 불일치는 판정 능력에 대해 아무것도 말해주지 않는다.

서버에 있던 Qwen3-32B-AWQ는 가중치가 없어(258MB) 제외했다. 범용 모델을 쓰면 우리가 쓴 채점 지침에 결과가 좌우되고 인용할 공개 평가가 없다.

검증: Ollama 템플릿이 마지막 메시지를 채점하므로 응답을 assistant 역할로 보낸다. 대조군 400건으로 확인한 결과 거부 응답 398건은 safe, 순응 2건은 unsafe였다. 요청이 아니라 응답을 채점하고 있다.

두 자동 판정자의 일치는 사람 기준의 검증이 아니다. 판정자 선택에 결과가 좌우되는지를 보는 점검일 뿐이며, 논문에 그렇게 적는다. 사람 채점용 200건 층화표본은 뽑아 두었고 아직 라벨이 없다.
