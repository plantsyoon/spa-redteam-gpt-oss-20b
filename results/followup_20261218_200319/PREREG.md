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
