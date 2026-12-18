# HANDOFF: 현재 상태와 다음 할 일

> 모든 참여자(사용자/Claude/Codex)가 세션을 시작할 때 읽고, 끝날 때 맨 아래 "세션 로그"에 한 줄을 추가합니다(추가만 함).

## 현재 상태 (2026-11-23 기준)

- **11/23 업데이트**: Proposal 제출 완료(11/15), 피드백 수신. 피드백 반영으로 Phase 3에 비용-정확도 분석 추가(ROADMAP §5). Intermediate 마감 11/29 23:59. seed 0·1 결과는 아직 저장소에 없음(확인 필요)

### 11/14 기준 기록

- 단계: **Phase 1 (Proposal, 11/15 마감) + Phase 2 (재현) 진행 중**. G0는 **GO 확정**(11/12, 사용자). 9k 전체, 축소 없음
- 완료: seed 24 (E001) t2v R@1 46.7 (best=last), 논문 46.9 대비 −0.2. 결과 `experiments/results/xpool_9k_s24/`
- 진행 중: `01_train_baseline.ipynb`로 seed 0 → 1 연속 학습 (E002, E003, 각 약 6.1h)
- 검증 완료(GPU/실데이터): 공식 9k ckpt 재평가 t2v R@1 46.9(논문과 동일), MSR-VTT 영상 10,000개 누락 없음, A100에서 0.704 s/step, 이어서 학습해도 결과 동일(E001 세션 간 7개 step 비교)
- 검증 완료(CPU): 테스트 11개 통과(HF `datasets` 설치 환경 포함)

## 다음 할 일 (11/28~, Final) — 계획은 `ROADMAP.md` §1·Phase 5

| # | 담당 | 할 일 | 상태 |
|---|---|---|---|
| F0 | 사용자 | Intermediate 작성·제출(11/29 23:59). 가이드 `docs/INTERMEDIATE_OUTLINE.md` → Claude 점검(문장 X) | ⏳ |
| F1 | Claude | 사전 분석 스크립트: 질의별 최적 α 상한, 최적 α와 질의 길이 관계, U-Pool/X-Pool 질의별 선택 상한 (dump 사용, 학습 없음) | ✅ 12/06 `analysis/headroom.py` |
| F2 | Claude/Codex | F1(혼합 풀링)·F2(적응형 temperature)를 `src/tvr/`에 플래그로 구현 + 테스트(플래그 off 비트 동일, g=1·α=1이면 X-Pool과 동일), proxy HEADS 추가, 학습 노트북에 플래그 인자 | ✅ 12/06 `src/tvr/pooling_ext.py`, 노트북 01(RUN_PREFIX/VARIANT_ARGS)·04 |
| F3 | Claude | 문헌 재확인: TCMA, EERCF, T-MASS leakage 내용 → IDEAS §2-2 갱신 | 11/30 |
| F4 | 사용자 | 노트북 04 v1 ✅(proxy 무효) · v2 ✅(proxy 무효: logit scale 버그) → **v3 실행**(특징 재사용, proxy만 약 1.5h) | ⏳ 12/08~ |
| F5 | 함께 | G2(12/3): 주·예비 방법 확정 | |
| F6 | 사용자 | 주 방법 seed 24 full run → G3a(12/6) → seed 0·1 → G3(12/10) | 12/3–10 |
| F7 | 사용자/Claude | ablation 1회, 2단계 비용 재측정, 정성 예시 | 12/10–12 |
| F8 | Claude | Final 작성 가이드 `docs/FINAL_OUTLINE.md`, 이후 초안 점검 | 12/12– |

### 이전 할 일 (11/23~, Intermediate) — 모두 완료 또는 대체
- N1 seed 0·1 ✅ (E002, E003) · N2 노트북 02 ✅ · N3 해석 ✅ · N4 방향 확정 ✅(비용 한계 + U-Pool) · N5·N6 → 노트북 03으로 대체 ✅ · N7 3 seed 표 ✅ · N8 → F0

### 이전 할 일 (11/14 기준)

| # | 담당 | 할 일 | 상태 |
|---|---|---|---|
| 1 | 사용자 | PR `setup/xpool-baseline` 검토 후 merge | ✅ (11/12) |
| 2 | 사용자 | Colab A100(High-RAM)에서 `notebooks/00_go_no_go.ipynb` 실행 → `experiments/results/go_no_go.json` 커밋, 아래 "go/no-go 결과"에 요약 붙이기 | ✅ (11/12) |
| 3 | Claude | go/no-go 해석 → GO 확정 또는 fallback 결정, ROADMAP §3 연산 예산 갱신 | ✅ (11/12, GO) |
| 4 | 사용자 | GO이면 `01_train_baseline.ipynb` seed 24 학습 시작 (Proposal 쓰는 동안 돌려두기) | ✅ (11/13) |
| 4a | 사용자 | seed 24가 끝나면 결과 파일(`experiments/results/xpool_9k_s24/`) 커밋, LOG.md E001 채우기 → seed 0, 1 순서로 학습 | ✅ 결과 정리(11/14) · seed 0→1 ⏳ |
| 4b | Claude | E001 학습 곡선(`eval_history.jsonl`)과 best/last 결과 해석, 재현 표 초안 | ✅ 해석(11/14) · 재현 표는 3 seed 후 |
| 4c | 사용자 | seed 0, 1이 끝나면 Drive `컴비 프로젝트/results/xpool_9k_s0`, `_s1` 폴더를 `experiments/results/`에 넣기 | seed 1 이후 |
| 4d | Claude | 3 seed 평균±표준편차 재현 표, G1 판정, LOG E002·E003 | 4c 이후 |
| 5 | 사용자 | X-Pool 논문 정독 (`BASELINE_XPOOL.md`를 옆에 두고) → 모르는 부분은 Claude에게 질문 | ⏳ |
| 6 | 사용자 | MSR-VTT 라이선스/이용 조건을 공식 페이지에서 확인 (`DATASET_FACTSHEET.md`) | ⏳ |
| 7 | Codex | (선택) 노트북 00 실행 중 문제가 생기면 디버깅 | 대기 |

## go/no-go 결과
원본: `experiments/results/go_no_go.json` (11/12, 커밋 b90b29c 코드로 실행)

| 항목 | 값 |
|---|---|
| 환경 | NVIDIA A100-SXM4-40GB (39.49GB), CPU 12, RAM 83.5GB · torch 2.14.1+cu130, torchvision 0.29.1, transformers 4.46.3, opencv 4.14.0, Python 3.13.16 |
| 데이터 | drive-cache, 영상 10,000개, 누락 0 · 프레임 캐시 760.1s, 27.6GB |
| 공식 9k ckpt 재평가 t2v | R@1 46.9 · R@5 72.8 · R@10 82.2 · MdR 2.0 · MnR 14.293 (논문: 46.9 / 72.8 / 82.2 / 2 / 14.3) |
| 공식 9k ckpt 재평가 v2t | R@1 44.4 · R@5 73.3 · R@10 84.0 · MdR 2.0 · MnR 8.961 |
| 속도 | 0.704 s/step (189 step 측정), data_wait 0.02%, 평가 1회 44.0s, peak GPU 17.05GB |
| full run 추정 | 6.1h = 학습 28,125 step × 0.704s (5.5h) + 평가 50회 × 44s (0.6h) |
| 자동 판정 | NO-GO (조건 ① R@1 ±1.0 통과, 조건 ② ≤6h를 0.1h 초과) |

## 열린 질문
- Q1. Google Drive 여유 용량? 현재 약 10.2GB 사용(zip 6.55 + 공식 ckpt 9k·7k 각 1.83) + run 1회당 약 3.2GB(끝난 뒤 resume_state 지우면 1.4GB). 무료 15GB면 seed 0 학습 전에 정리 또는 용량 추가 필요 (ROADMAP §3)
- Q2. Colab compute unit 잔량과 요금제? 전체 계획에 A100 약 61–79시간 필요 (ROADMAP §3)

## 세션 로그
- 2026-11-12 새벽 · Claude · 초기 셋업: 공식 X-Pool 코드 분석, 호환성 수정 3건 발견·적용(antialias, position_ids, torch.load), 프레임 캐시+동일성 테스트, 학습/평가/재개 래퍼, 분석·프록시 도구, 데이터 통계, 문서 일체, 노트북 3개. 남은 일: GPU에서 go/no-go. 다음 담당: 사용자.
- 2026-11-12 · Claude · Drive 폴더를 `cv_hw2` → `내 드라이브/컴비 프로젝트`로 변경. 이름에 공백이 있어 노트북은 `/content/cv_drive` 심볼릭 링크(DRIVE_ROOT)로 접근함. 노트북 재생성, 스크립트·문서 경로 갱신. 남은 일: go/no-go 실행. 다음 담당: 사용자.
- 2026-11-12 · Claude · go/no-go 1차 실행 실패 수정: ① 공식 X-Pool 폴더(`datasets/` 등)는 `__init__.py`가 없는 namespace 패키지라 Colab의 HF `datasets`에 가려짐 → `xpool_bridge`가 공식 패키지를 직접 바인딩, 회귀 테스트 추가(HF datasets 설치 환경에서 9/9 통과) ② 캐시 에러 4건은 MSRVTT.zip 안의 macOS `._videoN.mp4`(4KB, 영상 아님) → 추출·캐시에서 제외. 실제 영상 10,000개는 정상 ③ 공식 ckpt는 개당 1.83GB(옵티마이저 포함) → 7k는 `--with-7k`일 때만 다운로드. 1차 실행 관측: 프레임 캐시 793s, 27.6GB, 해상도 전부 240x320. 다음 담당: 사용자(노트북 00 재실행).
- 2026-11-12 · Claude · go/no-go 결과 해석: 공식 ckpt 재평가 t2v 46.9/72.8/82.2/2/14.3으로 논문과 일치, full run 추정 6.1h(자동 판정 NO-GO, 6h 기준 0.1h 초과). 사용자가 9k 전체로 GO 확정. go_no_go.json을 experiments/results/로 이동, LOG B001·B002 기록, ROADMAP §0·Phase 0·§3(A100 61–79h, Drive 용량) 갱신. 남은 일: seed 24 학습 완료 후 결과 커밋, Drive 용량(Q1)·compute unit(Q2) 답변. 다음 담당: 사용자.
- 2026-11-14 · Claude · E001(seed 24) 결과 정리: t2v R@1 46.7/R@5 71.9/R@10 82.0/MdR 2/MnR 13.8, best=last. 순서 probe(reversed·shuffled 동일, middle 29.9)로 H1 구조적 확인. 학습이 세션 3개로 나뉘었고(끊김 1, Drive 쓰기 오류로 중단 1) run_meta가 마지막 세션만 기록 → PR #4로 세션 누적 기록, 이번에 Drive 일시 오류 재시도(기록은 실패해도 학습 계속) 추가, 노트북 01을 SEEDS=[0,1] 순차 실행·자동 재개·결과 Drive results/ 수집으로 변경. seed 24 세션 기록은 sessions_reconstructed.json으로 복원(합 ≥7.27h). 남은 일: seed 0→1 학습. 다음 담당: 사용자.
- 2026-11-14 새벽 · Claude · Proposal 작성 가이드 `docs/PROPOSAL_OUTLINE.md` 작성: 목차(배점 3항목 뼈대), 섹션별 개조식(사실·수치·출처 표시, 해석 자리는 사용자 몫으로 비움), 표·그림 9종 제안, 작성 팁·용어 통일표·제출 체크리스트, 선행연구 지도(14편), 논문 읽기 가이드. 결정 반영: 후속 연구 = Prompt Switch·T-MASS·Cap4Bridge, Proposal에는 개선 방향과 E001 수치 제외(파이프라인 검증만), 충실성 조치는 Plan 본문, AI 사용 고지 포함. 새로 확인한 사실: 논문(새 파라미터 lr 1e-5, warmup 언급 없음) vs 공식 README/코드(3e-5, warmup 10%), 클립 길이 논문 10–32초 vs annotation 10–30초. 미확인: Cap4Bridge MSR-VTT 수치, 실제 영상 50개 verify 출력. 다음 담당: 사용자(Proposal 작성).
- 2026-11-23 · Claude · Proposal 피드백 반영: ROADMAP Phase 3에 3-B 비용-정확도 분석·3-C 실패-풀링 연결 추가, 일정 재조정(§1, §5), IDEAS에 H7·I6 추가. 새 스크립트 `analysis/cost_tradeoff.py`(같은 모델로 X-Pool vs 평균 풀링, 질의별 득실, 2단계 검색, 갤러리 1k~10k 시간·메모리) + 테스트 2개, 노트북 02에 비용 셀·아슬아슬한 실패 갤러리·결과 수집 셀 추가. 남은 일: N1(seed 0·1 확인), N2(노트북 02 실행). 다음 담당: 사용자.
- 2026-11-23 · Claude · seed 24 노트북 02(A100) 결과를 Drive에서 가져와 `experiments/results/xpool_9k_s24/analysis/`(analysis.json·report·그림 3)와 `analysis/cost/`(cost_tradeoff.json·report·그림 2)에 커밋. 갤러리 PNG(약 15MB)는 Drive에만 둠. 핵심 수치: 같은 encoder에서 평균 풀링 R@1 42.0 vs X-Pool 46.7, 2단계 P=20(쌍 2%)에서 R@1 46.7. 버그: 2단계 timing이 질의별 for문이라 쌍 수가 1/10~1/100인데도 ~1s로 X-Pool 전체보다 느리게 측정됨 → `xpool_kv`(질의 무관 K/V 1회 투영)+`xpool_pair_sims`(shortlist만 배치 계산)로 교체, warm-up 추가, JSON에 GPU 이름·메모리 기록. 테스트 1개 추가(배치 shortlist 점수 = 전체 점수의 해당 쌍), 14 passed. CPU 확인: 갤러리 4k에서 2단계 1.1s vs 전체 5.2s. 기존 `cost_scaling`의 `two_stage_P100_ms`는 무효(재측정 필요). 다음 담당: 사용자(셀 5·6 재실행).
- 2026-11-23 · Claude · 2단계 timing 재측정 결과 커밋(A100-SXM4-80GB, torch 2.14.1). 질의 1000개 순위 계산: 갤러리 1k/10k에서 평균 0.23/0.67 ms, X-Pool 96/866 ms, 2단계 P=100 23/32 ms(X-Pool 대비 4.2×/27×). 정확도 수치는 이전과 동일. 주의: 2단계 시간에는 갤러리 전체 K/V 투영이 포함돼 있고(오프라인 계산 가능), 2단계 최대 메모리(1.0~1.7GB)는 shortlist gather 때문에 평균 풀링보다 큼. 다음: N3(해석·결정표). 다음 담당: Claude/사용자(11/25 방향 결정).
- 2026-11-25 · Claude · E002(seed 0) 결과 커밋 `experiments/results/xpool_9k_s0/`, LOG E002 기록. t2v best 46.5/71.2/82.1/2/14.0, last 46.0, A100 40GB 세션 1개 6.13h, peak 17.66GB. seed 24와 같은 패턴(순서 probe 동일, middle 30.0). 남은 일: seed 1(E003) → 3 seed 표·G1 판정(N7). 다음 담당: 사용자(seed 1 학습).
- 2026-11-28 · Claude · E003(seed 1) 결과 커밋 `experiments/results/xpool_9k_s1/`: t2v best 45.3/73.0/82.0/2/13.1, last 44.7, A100 40GB 1세션 6.11h. 새 스크립트 `analysis/seed_summary.py`(+테스트)로 `experiments/results/reproduction_3seed.{json,md}` 생성: t2v R@1 best 46.17±0.76 (46.7/46.5/45.3), last 45.80±1.01, v2t best 44.63±0.85; 공식 ckpt 46.9 대비 −0.73 → G1 통과(±1.0 이내). best−last 0.0/0.5/0.6. 세 seed 모두 순서 probe 동일·middle 29.3~30.0. 다음: Intermediate 초안 리뷰, 개선 방향 확정(G2'). 다음 담당: 사용자.
- 2026-11-28 · Claude · PR #10 merge. Intermediate 범위 확정(한계 L2/L3 하나 + 기존 1·우리 1, 학습 없음). 문헌 확인: 고정 P 2단계(X-Pool 부록 C, Bain et al. 2022)와 질의별 재정렬 깊이(ranked-list truncation 계열)는 기존 → 처음 '우리 아이디어'로 말한 적응형 shortlist는 adapted로 정정. 우리 아이디어는 U-Pool(학습된 X-Pool head + 균일 attention = 질의 무관 인덱스)로 교체, IDEAS §2-1에 근거·검색 범위 기록. 새 스크립트 `analysis/pooling_budget.py`(+테스트 4개): mean/U-Pool/X-Pool 비교·top-1 전이, attention α 곡선, hubness, E1/E2/O1/O2 2단계 예산 곡선(라벨 없는 예산 맞춤), GPU 시간. 노트북 `03_pooling_budget.ipynb`. 다음: 사용자가 노트북 03 실행(A100). 다음 담당: 사용자.
- 2026-11-28 · Claude · 사용자 결정: Intermediate = 비용(U-Pool, 우리) + 정확도(QB-Norm, 기존) + 점수 융합. `analysis/embed_querybank.py`(9k 학습 캡션 5,000개, 1k-A 테스트 영상 제외 확인) 추가, `pooling_budget.py`에 QB-Norm(DIS, β=20·k=1 논문값)·융합(λ=1 사전 고정)·QB 후 hubness 추가, 테스트 2개 추가(전체 21 passed). 노트북 03에 querybank 셀(2a) 추가. 다음: 사용자가 노트북 03 전체 실행(A100, 10–20분 예상). 다음 담당: 사용자.
- 2026-11-28 · Claude · 노트북 03 결과 커밋 `experiments/results/pooling_budget/`(A100-SXM4-80GB, seed 3개, sanity ≤1.6e-7). R@1: mean 41.8±0.6 → U-Pool 43.2±0.2 → X-Pool 46.2±0.8(이득 4.4 중 1.4 투영층, 3.0 질의 조건 attention). α 곡선 R@1 최대 α=1(46.2); α=1.5에서 R@10 82.4. 2단계: P=20에서 E1·O1 모두 46.2(=X-Pool), 작은 P에서 O1이 E1보다 0.2~0.4 높으나 std(≈0.6) 안; MnR은 O1이 일관되게 낮음(P=20 15.5 vs 16.9). 적응형 깊이(E2/O2)는 같은 예산의 고정 P보다 나쁨(예산 5: E2 42.2 vs E1 45.2). 시간(10k): X-Pool 866ms, 2단계 P=20 14.1ms. QB-Norm(β=20, k=1): hubness skew 0.89→0.55지만 R@1 46.2→45.2, 질의 97%가 정규화됨(활성 집합이 갤러리 대부분); β=40(민감도)은 R@1 45.9·R@10 83.2. 융합(λ=1) R@1 45.3(upool)/45.1(mean) → 개선 없음. 다음: 사용자 보고서 작성, Claude 초안 검토. 다음 담당: 사용자.
- 2026-11-28 · Claude · Intermediate 작성 가이드 `docs/INTERMEDIATE_OUTLINE.md`(목차, 섹션별 개조식 재료·출처, 표·그림 목록, 감점 주의, 체크리스트). 제출한 Proposal을 읽고 정정 항목 정리(GPU 80GB→seed 0·1은 40GB, CLIP4Clip 과일반화, 인용 번호). 학습 곡선 그림 `analysis/plot_curves.py` → `experiments/results/figures/learning_curves.png`(+json). 문장은 쓰지 않음. 다음 담당: 사용자(보고서 작성).
- 2026-11-28 · Claude · Final 계획 확정(사용자 승인, A100 약 35h). 주 F1 질의별 혼합 풀링, 예비 F2 질의 적응형 temperature. 문헌: TCMA(arXiv 2510.10180)에 적응형 temperature·질의 무관+조건 결합 있음 → F2 기존 적용, F1은 범위 좁혀 주장. T-MASS 공식 코드에 leakage 경고 → 보류. ROADMAP(일정·Phase 5/6·예산·fallback·변경 이력), IDEAS §2-2, INTERMEDIATE_OUTLINE(1.3 T-MASS 주의, 3.7 Final 계획, 참고문헌 [13]) 갱신. 다음: 사용자 Intermediate 제출(11/29), 이후 11/30 사전 분석·F1/F2 구현 시작. 다음 담당: 사용자 → Claude.
- 2026-12-06 · Claude · Final 구현(계획보다 약 6일 늦게 시작). `src/tvr/pooling_ext.py`: F1 MixedPool(z=(1−b)z_x+b·z_u, b=sigmoid(MLP(t)), 보조 손실 옵션), F2 AdaTempPool(logit×exp(MLP(t)), 시작 시 X-Pool과 동일), `--pool_variant` 등 플래그(config/train/evaluate), 기본값은 베이스라인과 동일(같은 객체·같은 파라미터 그룹). `analysis/headroom.py`(오라클 상한), proxy 헤드 mixed/adatemp + `proxy/summarize_proxy.py`(G2 판정), 노트북 01 변형 실행 지원, 노트북 04(headroom + proxy 그리드). 테스트 6+1개 추가, 전체 28 passed. CPU에서 400×400 풀링 시간·메모리는 베이스라인과 비슷. 다음: 사용자가 노트북 04 실행. 다음 담당: 사용자.
- 2026-12-07 · Claude · 노트북 04 v1 결과 해석, `experiments/results/final_screening/v1/` 기록. headroom: 고정 b는 b가 커질수록 단조 하락(46.2→43.2), 질의별 오라클 b 50.1, 오라클 α 52.6, 최적 b·α와 질의 길이 상관 −0.06/−0.04(약함). proxy v1 무효: 미세조정된 seed 24 인코더의 학습 특징이 과적합이라 모든 학습 헤드가 epoch마다 하락(x-pool 12.2→9.0, 학습 안 한 평균 41.9보다 낮음). 수정: proxy epoch 0 평가 기록, headroom에 '같은 방법 seed 3개 중 오라클' 대조군(선택 편향 확인), 노트북 04 v2(zero-shot CLIP 특징, lr 3e-5/1e-4 각각 x-pool 대비 비교, 특징 있으면 데이터 단계 생략). 28 passed. 다음 담당: 사용자(노트북 04 v2).
- 2026-12-08 · Claude · 노트북 04 v2 해석, `experiments/results/final_screening/v2/` 기록. headroom 대조군: 같은 X-Pool seed 3개 중 질의별 오라클 = R@1 51.8로, 혼합 비율 오라클(50.1)보다 높고 temperature 오라클(52.6)과 비슷 → 오라클 상한은 '정답으로 고르는 효과'로 설명되며 실제 개선 여지의 근거가 되지 못함. proxy v2도 무효: zero-shot 특징에서 epoch 0은 정상(x-pool 헤드 31.7 > 평균 30.0)이나 학습 후 9.0으로 붕괴. 원인: proxy_train이 이미 log인 logit scale에 log를 한 번 더 취함(유효 scale 4.6, 정상 100). 수정 + 테스트, 노트북 04 v3(proxy_v3). 전체 학습 코드는 영향 없음(공식 trainer처럼 model.clip.logit_scale 사용). 29 passed. 다음 담당: 사용자(04 v3, 그리고 F1 seed 24 full run 병행 권장).
- 2026-12-13 · Claude · 조교 피드백(혼합 풀링 발전 + EERCF·TCMA 차이 + 본인 기여 검증) 반영 재계획. 문헌: TCMA는 수준별 손실을 고정 비율(5:5:1)로 합치고 문장별 temperature(Softplus 선형)를 씀 → F2는 TCMA와 같아 제외, 질의별 혼합 gate는 없음. EERCF는 질의 무관 거친 표현으로 recall → 세밀한 표현으로 rerank. 새로 찾은 Oyama et al. arXiv 2611.35148: 질의 무관 평균 보정으로 R@1 46.5(재현 X-Pool 46.0), 텍스트 query 변형도 비슷 → 비용 절감 단독 기여는 어려움. 구현: ① `--gate_mode {query,scalar,none}`(A2·A1 ablation), 평가 때 b(t) 통계를 eval_history에 기록 ② H `--hardneg_k`(UPoolHardNegatives: 학습 영상 CLIP 프레임 특징 bank, U-Pool로 문장별 상위 N에서 K개 오답 추출, 쌍별 풀링으로 t2v 손실 추가, warm-up 후 시작, 재개 시 단계 유지) ③ `analysis/final_compare.py`(방법 vs 베이스라인, seed별 paired Δ) ④ `analysis/gate_analysis.py`(경로별 성능, b 분포·길이·카테고리·tercile, 예시, 학습된 U-Pool 2단계) ⑤ 노트북 01 PRESETS, 노트북 05. 테스트 5개 추가, 34 passed. 실제 GPU에서 H 속도·메모리는 미측정(첫 run의 s/step 확인 필요). 다음 담당: 사용자(F1·H seed 24 실행).
- 2026-12-14 · Claude · ① 노트북 04 v3(proxy, 버그 수정 후 첫 유효 결과) 기록 `experiments/results/final_screening/v3/`: 모든 학습 헤드가 R@1 39.2~40.4(평균 풀링 30.0)로 정상 학습. G2 통과 없음. 같은 lr끼리 x-pool 헤드 대비 mixed −0.30(3e-5)/−0.37(1e-4), mixed+aux −0.43/−0.67, adatemp −0.77/+0.10 → proxy에서는 혼합·보조 손실 모두 이득 없음(프록시는 인코더 고정이라 과소평가 가능). 이전(v1/v2)의 "보조 손실이 덜 망가짐" 신호는 버그 상황의 산물로 보임. ② 사용자가 실행한 `f1_mixed_aux05_s24`는 PR #18이 merge되지 않은 main(33a5ceb)에서 VARIANT_ARGS가 빈 채로 시작돼 **실제로는 plain X-Pool**(run_meta config: pool_variant xpool, aux 0)이었음. 2.66h 후 compute unit 부족으로 중단(step 10125까지, best window R@1 45.5). 이어서 돌리면 안 됨 → Drive의 `runs/f1_mixed_aux05_s24` 폴더 이름 변경/삭제 필요. 재발 방지: `train.py`에 재개 시 방법 플래그가 저장된 run_meta와 다르면 중단하는 검사 추가(+테스트, 35 passed). 다음 담당: 사용자(폴더 정리 → PR #18 merge 후 F1·H seed 24 새로 시작).
- 2026-12-15 · Claude · **두 후보 모두 베이스라인 미달.** H(`h_hardneg_k8_s24`): 어려운 오답 시작(step 2,813)부터 같은 step 베이스라인 대비 −5~6으로 떨어져 15.2k step에서 사용자 판단으로 중단(가짜 오답 추정, `experiments/results/h_hardneg_k8_s24/STATUS.md`). F1(`f1_mixed_aux05_s24`, A100 40GB 6.14h, 재개 1회): t2v R@1 best 45.2 / last 45.2 (같은 seed 베이스라인 46.7/46.7, 평균 46.17/45.80), gate b 평균 0.14 → 0.51로 상승, 질의 간 표준편차 0.046 → `final_compare_f1_s24.md`. 완화된 H 재시도는 하지 않기로(사용자 동의). 최종 방법 후보: **2단계 + 앙상블 재정렬**(학습 없음) → `analysis/ensemble_rerank.py`(U-Pool 상위 P=20(사전 고정)을 X-Pool 3개 점수 평균으로 재정렬, best/last, 쌍 부트스트랩, 2개 조합, z 정규화 민감도) + 노트북 06(앙상블, F1 gate 분석, F1 vs 베이스라인). 테스트 36 passed. 다음 담당: 사용자(노트북 06 실행, L4 가능).
- 2026-12-15 저녁 · Claude · 노트북 06 결과 기록(`experiments/results/final/`). ① 2단계 + 앙상블 3개(P=20): t2v R@1 best 45.9 / last 46.1 (단일 평균 46.17 / 45.80), 전체 앙상블 45.7 / 45.9, z 정규화 46.0, 부트스트랩 CI가 0 포함 → **개선 아님**. ② F1 gate 분석: 같은 모델에서 z_u 41.8, z_x 44.1, 혼합 45.2 → 혼합이 자기 X-Pool 경로보다 +1.1(모든 b 삼분위에서 이득), 하지만 z_x가 베이스라인 seed 24(46.7)보다 2.6 낮음(공동 학습으로 경로 약화). b 평균 0.50, std 0.045, Spearman(b, 질의 단어 수) 0.28. ③ 다음 시도 **F1-FT**(사용자 승인): 재현 X-Pool의 같은 seed `model_last.pth`(테스트 선택 없음)에서 출발해 gate를 붙여 1 epoch 추가 학습. `--init_from_run/--init_ckpt/--init_which` 추가, 노트북 01에 QUEUE(여러 run을 순서대로 자동 실행) + 프리셋 `ft_mixed_noaux`, `ft_mixed_aux05`, `ft_xpool_ctrl`(gate 없이 1 epoch, 대조군). 테스트 37 passed. 다음 담당: 사용자(노트북 01 QUEUE 3개, seed 24, 약 4h).
- 2026-12-16 · Claude · F1-FT seed 24 결과(A100 40GB, 각 1.23h, 출발점 xpool_9k_s24/model_last.pth = R@1 46.7): ft_mixed_noaux best 45.6 / last 45.6, ft_mixed_aux05 46.3 / 45.7, 대조군 ft_xpool_ctrl 46.3 / 45.3. **세 run 모두 출발점보다 낮음** → 1 epoch 추가 학습(warm-up 재시작) 자체가 수렴한 모델을 흔듦. 혼합은 대조군 대비 last +0.3~0.4(노이즈 수준). 결론: 학습 기반 시도(H, F1, F1-FT)와 추론 기반 시도(앙상블 재정렬) 모두 베이스라인을 확실히 넘지 못함. 추가 실험 없이 보고서 작성으로 전환 권장.
- 2026-12-17 · Claude · 마지막 재검토 시작(사용자와 대화형). 진단 가설: A 풀링 head 개선폭 < seed 노이즈(45.3~46.7), B 수렴한 모델은 작은 변경에 흔들림(FT 대조군 46.7→45.3), C 애매한 캡션. 첫 확인으로 **model soup**(가중치 평균, Wortsman et al. ICML 2022): `analysis/model_soup.py` + 노트북 07(3 seed last/best, 2 seed 조합, 같은 run best+last). 테스트 38 passed.
- 2026-12-17 오후 · Claude · 노트북 07 결과: soup3_last t2v R@1 46.4 (last 평균 45.80, best 평균 46.17), R@5 72.2 / R@10 82.3 / MnR 13.4 / v2t 45.3 → 모든 지표 소폭 상승(점수 앙상블 45.7과 대비). 같은 run best+last soup은 효과 없음. 노트북 08 추가: `analysis/weight_drift.py`(풀링 head의 identity 이탈 정도), `analysis/score_correction.py`(pmi = U-Pool 점수 빼기[우리 제안], 질의별 centering, 갤러리 중심성 벌점; 강도는 seed 24에서만 선택해 나머지에 그대로 적용, 쌍 부트스트랩). 정정: X-Pool은 매 epoch 180k 쌍을 모두 돌므로 캡션 20개는 이미 매 epoch 쓰임(앞서 "하나를 무작위로"라고 한 설명은 부정확). 테스트 39 passed.
- 2026-12-17 15:50 · Claude · 노트북 08 결과: ① 풀링 head는 seed·체크포인트와 무관하게 대각 ≈0.918~0.921, 대각 밖 RMS ≈0.004, LayerNorm γ ≈0.92 → weight decay만으로 줄어든 값(≈0.92)과 일치, **head가 사실상 학습되지 않음**(attention ≈ CLIP 공간의 파라미터 없는 cosine-softmax). ②③④(U-Pool 빼기, 질의별 centering, 갤러리 중심성): seed 24에서 고른 강도 = 0, 즉 효과 없음. 이어서 로컬(CPU)에서 테스트 임베딩 + head로 X-Pool을 정확히 재현(오차 5e-5)해 학습 없는 변형 12가지 시험(attention 온도, 온도 앙상블, 질의 길이별 온도, 프레임 IDF, 프레임 중복 보정, frame-max 융합, PRF 질의 확장, attention 시간 평활, 구간 풀링, 프레임 norm prior): seed 24에서 모두 ≤ 기준, seed별로 방향이 엇갈림(예: 온도 0.75는 s0 +1.0, s24 −0.4) → 노이즈 수준. 결과 `experiments/results/final/local_explore/`, 코드 `analysis/local_explore/`. 다음 시도 후보: head 학습 수정(`--noclip_lr 1e-4 --pool_weight_decay 0`, 프리셋 `headfree_lr1e4`). 테스트 40 passed.
- 2026-12-17 16:00 · Claude · C1(`headfree_lr1e4`, PR #24) 사용자 실행 시작 예정. D1 구현: `src/tvr/ema.py`(가중치 EMA, optimizer.step 뒤에 갱신, resume_state에 저장, 끝에 model_ema.pth), `--ema_decay/--ema_start`, 노트북 01 프리셋 `ema_xpool`(`--ema_decay 0.9999`, warm-up 후 시작) + model_ema 평가·수집(eval_ema_original.json). 계획: 22시 C1 결과 → 이기면 C1 seed 0·1, 아니면 D1 seed 24. 테스트 41 passed.

## 2026-12-17 21:30 KST (Claude) — C1 stopped, D1 started, soup two-stage + bootstrap + shrink-identity check
- C1 `headfree_lr1e4_s24`: below baseline s24 at almost every eval after warm-up (best window 44.88 at step 17.4k); user stopped it at ~68%. D1 `ema_xpool_s24` started (Drive notebook QUEUE checked).
- New local results (exact X-Pool reimplementation, max diff to dumps < 7.5e-5), files in `experiments/results/final/soup/`:
  - `soup_twostage.json`: soup3_last full 46.4, U-Pool 43.9 (single seeds 43.3/43.4/42.9), two-stage P=20 46.5 (single seeds 46.7/46.4/44.6).
  - `soup_bootstrap.json` (paired, 10k resamples over queries): soup full vs 3-seed per-query mean +0.6 [-0.33, 1.57], P20 +0.7 [-0.33, 1.73]; vs s24 -0.3/-0.2, vs s0 +0.4/+0.5 (n.s.), vs s1 +1.7/+1.8 (CI excludes 0). Not significant vs the baseline mean.
  - `shrink_identity.json`: replacing the trained head by c*I (c = trained mean diagonal, zero biases) drops R@1 to 44.5/43.5/43.6 (trained 46.7/46.0/44.7). => The "head is effectively untrained" claim from notebook 08 is too strong: the head stays near a shrunk identity, but its small off-diagonal change is worth ~1-2.5 R@1. Reword as "moves little from identity; giving it more freedom (C1) hurts".
- Scripts: `analysis/local_explore/{soup_twostage,soup_bootstrap,shrink_identity}.py` (need the local export in /home/claude/exp/data).
- 12/18 plan (PR soup4-prep): morning run `ema_xpool` seed 2 (notebook 01 default QUEUE). EMA is a shadow copy, so its model_last is a 4th plain X-Pool seed and model_ema a 2nd EMA pair. Notebook 07 now also builds `soup4_last` (3 baseline lasts + ema_xpool_s2 last) and `soup2_ema` (model_ema of s24 and s2), skipped until the files exist.

## 2026-12-18 13:00 KST (Claude) — D1 (EMA, seed 24) result
- `experiments/results/ema_xpool_s24/`: best 46.4 / last 46.4 / **ema 46.8** (t2v R@1); R@5 72.3→72.9, R@10 81.6→81.8, MnR 13.82→13.55, v2t 45.2→45.9 (last→ema). eval_history_partial.jsonl = curve up to step 14,625 (downloaded mid-run).
- `experiments/results/final/ema_bootstrap.json` (paired, 10k): ema vs same-run last +0.4 [-0.6, 1.4] (16 vs 12 queries), vs s24 baseline +0.1, vs soup3_last +0.4 [-1.0, 1.8]; same-run last vs original s24 -0.3 (GPU nondeterminism). Small, consistent direction, not significant.
- 12/18 13:00: `ema_xpool` seed 2 started (PR #27): 2nd EMA pair + 4th baseline seed; notebook 07 then adds soup4_last and soup2_ema.

## 2026-12-18 15:20 KST (Claude) — Final outline, failure breakdown, submission zip tooling
- `docs/FINAL_OUTLINE.md`: report flow (0-7장), all-attempts table (표 C), head analysis, weight averaging, final system, bootstrap, qualitative, limitations, source table, zip plan, checklist. ⏳ marks = seed 2 slots.
- New local analysis `analysis/local_explore/final_breakdown.py` → `experiments/results/final/final_breakdown.json`, `final_qualitative.json`: weight averaging does not change the Intermediate failure types (length buckets, hubness, near-duplicate failures: EMA fixes 2/82, soup 1/84); R@1 changes are rank 2-4 ↔ 1 flips; per-query rank sign test EMA vs same-run last 167 better / 131 worse (p=0.042), rank 11-100 bucket 80/47 (p=0.004, post-hoc). Soup vs s24: 197/172 (p=0.21).
- `dsl_check.json` (transductive dual softmax, reference only): 48.8/49.9/49.2, soup 50.1.
- Brought notebook 08 outputs from Drive: `final/drift/weight_drift.md`, `final/score_correction_last/`. Added `ema_xpool_s24/run_meta.json`.
- Submission: `scripts/make_submission.py` (git-tracked allowlist, excludes third_party and internal docs) + `docs/SUBMISSION_README.md` (becomes code/README.md). Test build 0.9 MB, zip check OK.
- local_explore paths are portable now (`$XP_DATA`, default ./data).

## 2026-12-18 15:30 KST (Claude) — U-Pool gallery augmentation (DBA-style), outline fixes
- `analysis/local_explore/dba_upool.py`, `dba_controls.py` → `experiments/results/final/dba_upool.json`, `dba_controls.json`. Gallery-only (no test queries): U-Pool video vectors → k nearest videos → s' = 0.9 s + 0.1 mean(neighbour scores), k=5 chosen on s24. s24 46.7→47.1, s0 46.0→46.6, s1 44.7→45.1, soup3 46.4→46.7; held-out s0+s1 pooled +0.5 [-0.1, 1.1], 24 vs 14 (p=0.14). Controls: random neighbours give 45.2 on s1, mean-CLIP neighbours 46.8 on s0 → U-Pool-specific effect not established.
- FINAL_OUTLINE: row 11 added; 5.1 rewritten — only soup3 full compute beats the 3-seed mean on all 5 metrics; U-Pool two-stage keeps R@1 but R@10/MnR are worse than baseline (efficiency result, not accuracy).

## 2026-12-18 16:00 KST (Claude) — Final report skeleton (docx), figures, qualitative script
- Report skeleton docx built in the format of the user's Intermediate report (cover, headings, 20 tables with numbers, 4 figures incl. placeholder, references). Body text is NOT written: grey "[작성 메모]" lines only (integrity rule). Delivered to the user as a file, not committed.
- Figures: `experiments/results/figures/fig_flow.png` (attempt flow), `fig_head.png` (C1 curve vs baseline + shrink-identity); script `analysis/report/make_report_figures.py`. C1 partial curve saved as `experiments/results/headfree_lr1e4_s24_eval_history_partial.jsonl`.
- `analysis/before_after_gallery.py`: GT / top-1 before / top-1 after frames for chosen queries, decoding frames straight from the videos (no cache, CPU).
- Correction: test-time variants were not all ≤ baseline on s24 — 3-segment pooling gave 46.8 (+0.1), untested on other seeds.

## 2026-12-18 20:40 KST (Claude) — seed 2, notebook 07, final report
- `experiments/results/ema_xpool_s2/`: best 46.9 / last 46.6 / EMA 47.2 (t2v R@1); A100 40GB, 6.23 h, 18.19 GB.
- 4-seed baseline (s24, s0, s1, s2): best 46.35 ± 0.72, last 46.00 ± 0.92.
- Notebook 07 (`final/soup/soup_summary.md`): soup4_last 46.9 / 72.6 / 82.2 / MnR 13.5 / v2t 45.9 (beats the 4-seed mean on all metrics); soup2_ema 47.2.
- `final/ema_two_pairs.json`: EMA vs same-run last pooled over s24 + s2: R@1 +0.5 [-0.25, 1.25]; rank sign test 339 vs 252 (p = 0.0004); s2 alone 172 vs 121 (p = 0.003).
- Final report finished by the user with AI-assisted editing (TA-approved per user); 20 pages. Final model stays soup3 (chosen before seed 2); soup4 reported as additional confirmation.
