# Final Report 구성 가이드: 흐름 · 재료 · 제출 zip 계획

> 마감 **2026-12-18(금) 23:59 KST**. 제출물은 **코드와 보고서(pdf 또는 docx)를 합친 zip 하나**예요.
> 배점 10점. 수치는 모두 `experiments/results/`의 JSON/MD에서 가져왔고, 옆에 출처 파일을 적었어요.
> 이 문서는 **완성 문장이 아니라 쓸 재료**예요. bullet 하나가 사실 하나이고, 💭 표시는 본인 판단을 쓰는 자리예요.
> 작성 기준: 12/18 15:00. seed 2(`ema_xpool_s2`) 결과는 ⏳ 자리에 들어가요.

---

## 0. 과제 요구 → 보고서 위치

| Final 요구 | 들어갈 곳 | 상태 |
|---|---|---|
| Intermediate의 짧은 업데이트 (높은 질) | 1~3장 | 재료 있음 |
| 시도한 아이디어 요약 (**실패 포함**), **가장 좋은 방법과 그 이유** | 4장 (요약표 4.1), 5.4 | 재료 있음 |
| 최종 방법이 **같은 split·지표**에서 베이스라인을 넘음, **정량 + 정성** | 5.2, 5.3 | 정량은 작고 유의성 약함, 정성 재료 새로 생성 |
| 시각화·정량·정성 근거로 분석 | 4.3, 5.4 | 재료 있음 |
| 남은 한계와 향후 방향 | 6장 | 재료 있음 |
| 데이터 기준: GPU, 메모리, batch, epoch, 학습 시간 | 2장 표 (모든 run) | 표 B |
| 출처 구분 (본인 / 기존), 인용 | 7장 표 | 표 F |

⚠️ 과제 규정: 논리 오류·일관되지 않은 표현은 큰 감점. **실험 개수보다 흐름의 일관성**이 중요해요.

---

## 1. 전체 흐름 (목차)

```
표지 (Final Report)
0. 요약
1. 문제, 데이터, 베이스라인 (Proposal 요약)
2. 베이스라인 재현 (Intermediate 요약 + seed 2 추가)          ← 표 A, 표 B
3. 한계 분석 요약 (Intermediate)
   - 실패 유형 / U-Pool로 이득 분해 / 2단계 검색으로 비용 절감
   - 남은 문제: 효율은 확보, 정확도는 그대로
4. 개선 시도
   4.1 모든 시도 요약표                                       ← 표 C (핵심)
   4.2 F1 질의별 혼합 풀링 (TA 피드백 대응)
   4.3 왜 head·점수 쪽 개선이 안 되나 (head 분석, C1)          ← 표 D
   4.4 인코더 가중치 평균: soup, EMA                          ← 표 E
5. 최종 방법과 결과
   5.1 구성: 가중치 평균 모델 + U-Pool 2단계 (계산 2%)
   5.2 정량 비교 + bootstrap
   5.3 정성 예시
   5.4 왜 좋아졌나 (실패 유형별 변화, 순위 변화)
6. 한계와 향후 방향 (DSL 참고값 포함)
7. 출처 구분표, 참고문헌, AI 도구 사용 고지
부록: 시도 상세 (test-time 13종, F1-FT 설정), 하이퍼파라미터, 코드 구조
```

**한 줄 흐름:** intermediate의 효율 문제 → TA 피드백에 따른 F1 실패 → 원인 진단(head) → 인코더 가중치 평균 → 효율과 정확도를 함께 → 남은 hubness 문제.

**분량 감각:** 1장 1쪽, 2~3장 3쪽, 4장 4~5쪽, 5장 3~4쪽, 6~7장 2쪽, 부록 자유.

---

## 2. 장별 재료

### 1장. 문제, 데이터, 베이스라인 (짧게)
- Intermediate 1장을 더 줄여서 사용 (MSR-VTT 9k/1k-A, 영상 10,000개, 9k 학습 180,000쌍, 1k-A 질의 1,000개)
- X-Pool 구조 한 문단 + 그림 1개 (텍스트 query, 프레임 key/value cross-attention)
- 💭 Proposal → Intermediate → Final 사이에 바뀐 점이 있으면 한 줄

### 2장. 베이스라인 재현 📊 표 A, 표 B
**표 A. 재현 결과 (t2v)** 출처: `reproduction_3seed.md`, `ema_xpool_s24/`, ⏳ `ema_xpool_s2/`

| | R@1 | R@5 | R@10 | MnR | v2t R@1 |
|---|---|---|---|---|---|
| seed 24 best / last | 46.7 / 46.7 | 71.9 | 82.0 | 13.8 | 45.5 |
| seed 0 best / last | 46.5 / 46.0 | 71.2 / 71.1 | 82.1 / 81.9 | 14.0 | 44.6 |
| seed 1 best / last | 45.3 / 44.7 | 73.0 / 72.8 | 82.0 / 82.2 | 13.1 / 13.2 | 43.8 |
| **3-seed 평균 ± std (best)** | **46.17 ± 0.76** | 72.03 | 82.03 | 13.64 | 44.63 |
| 3-seed 평균 (last) | 45.80 ± 1.01 | 71.93 | 82.03 | 13.66 | – |
| ⏳ seed 2 last (`ema_xpool_s2` model_last) | | | | | |
| ⏳ 4-seed 평균 ± std (last) | | | | | |
| 재학습 점검: seed 24 다시 학습 (`ema_xpool_s24` last) | 46.4 | 72.3 | 81.6 | 13.82 | 45.2 |
| 공식 체크포인트 (= 논문) | 46.9 | 72.8 | 82.2 | 14.3 | 44.4 |

- 같은 seed 24를 다시 학습하니 46.7 → 46.4 (paired 차이 −0.3, 95% CI [−1.0, +0.4]) → GPU 비결정성만으로 ±0.3~0.4 흔들림 `[final/ema_bootstrap.json]`
- ⚠️ 비교 기준은 intermediate에서 정한 **3-seed 평균**을 주 기준으로. 4-seed는 "추가 seed 포함" 열로 함께

**표 B. 연산 환경과 사용량 (final에서 돌린 run 포함)** 출처: 각 `run_meta.json`

| run | GPU | step | 학습 시간 | 최대 메모리(reserved) |
|---|---|---|---|---|
| 베이스라인 seed 24 / 0 / 1 | A100 80GB / 40GB / 40GB | 28,125 | ≥7.27h / 6.13h / 6.11h | 17.56 / 17.66 / 17.75GB |
| F1 `f1_mixed_aux05_s24` | A100 40GB | 28,125 | 6.14h (2세션) | 17.62GB |
| H `h_hardneg_k8_s24` | A100 40GB | 약 15.2k에서 중단 | 3.55h | – |
| F1-FT 3종 (`ft_*_s24`) | A100 40GB | 5,625 (1 epoch) | 각 1.23h | 17.61GB |
| C1 `headfree_lr1e4_s24` | A100 80GB | 약 19.1k에서 중단 | 약 4.5h | – |
| D1 `ema_xpool_s24` | A100 40GB | 28,125 | 6.22h | 18.1GB |
| ⏳ `ema_xpool_s2` | | | | |
| 공통 | batch 32, 5 epoch(FT는 1), 12프레임, CLIP ViT-B/32 | | | |
- ⚠️ C1 시간은 중단 직전 기록(4.11h at step 17.4k)에서 추정. 정확한 값이 필요하면 Drive `runs/headfree_lr1e4_s24/run_meta.json`

### 3장. 한계 분석 요약 (Intermediate)
- 실패 유형 3가지만: 짧은 질의(≤6단어 R@1 33.7 vs ≥13단어 66.3), hubness(338개 영상이 한 번도 1위 아님), 비슷한 캡션(실패의 15.8%가 질의와 코사인 ≥0.9인 다른 영상) `[xpool_9k_s24/analysis/analysis.json]`
- 이득 분해: 평균 풀링 41.8 → U-Pool 43.2 → X-Pool 46.2 `[pooling_budget_report.md]`
- 2단계 검색: P=20(2%)에서 R@1 동일, 10k 갤러리 61배 빠름. **정확도는 그대로** → final의 출발점
- QB-Norm, 적응형 깊이, 점수 융합은 실패

### 4장. 개선 시도

#### 4.1 모든 시도 요약표 📊 표 C (본문 핵심)
R@1은 t2v, MSR-VTT 1k-A. "기준"은 같은 seed의 베이스라인.

| # | 시도 | 노린 한계 | 출처 | seed | R@1 (best / last) | 판정 | 한 줄 원인 / 메모 | 근거 |
|---|---|---|---|---|---|---|---|---|
| 1 | F1 질의별 혼합 풀링 (U-Pool 경로 + X-Pool 경로, 텍스트 게이트, aux loss) | 질의마다 다른 이득, 효율 | 본인 (TCMA·EERCF와 구조 차이) | 24 | 45.2 / 45.2 (기준 46.7) | ❌ | 게이트 b 0.14→0.51, 모델 안에서 z_u 41.8·z_x 44.1 → 두 경로가 모두 약해짐 | `f1_mixed_aux05_s24/`, `final/gate/` |
| 2 | H: U-Pool로 찾은 hard negative 8개 추가 | 비슷한 캡션 | 기존 아이디어 적용 | 24 | 중단 (같은 step에서 −5~6) | ❌ | MSR-VTT의 false negative를 더 강하게 밀어냄으로 추정 | `h_hardneg_k8_s24/STATUS.md` |
| 3 | F1-FT: 재현 모델에서 게이트 추가 후 1 epoch | 1번의 학습 불안정 | 본인 | 24 | noaux 45.6/45.6, aux 46.3/45.7, 대조군 46.3/45.3 | ❌ | 대조군(게이트 없이 1 epoch 더)도 하락 → warmup 재시작 자체가 손해 | `ft_*_s24/` |
| 4 | 3-model 점수 앙상블 (+2단계) | seed 분산 | 일반 기법 | 3개 | 전체 45.9 (last), P=20 46.1 | ❌ | 점수 평균은 hub를 공유해 이득 없음으로 추정 | `final/ensemble_last/` |
| 5 | test-time 변형 13종 (attention 온도, 온도 앙상블, 길이별 온도, 프레임 IDF, 중복 보정, frame-max 융합, PRF, 시간 평활, 구간 풀링, norm prior …) | attention·짧은 질의 | 기존·본인 혼합 | 3개 (s24에서 선택) | 모두 s24에서 ≤ 기준 | ❌ | seed별로 방향이 엇갈림 (예: 온도 0.75 s0 +1.0, s24 −0.4) → 노이즈 수준 | `final/local_explore/*.jsonl` |
| 6 | 점수 보정 3종: U-Pool 빼기(pmi), 질의별 centering, 갤러리 중심성 | hubness | pmi는 본인, 나머지 기존 | 3개 + soup | s24에서 고른 강도 = 0 | ❌ | 강도를 올리면 단조 하락 | `final/score_correction_last/` |
| 7 | C1: head 학습 수정 (head lr 3.3배, weight decay 0) | head가 거의 안 움직임 (4.3) | 본인 진단 기반 | 24 | 중단 (68%), 같은 step에서 0.5~2 낮음 | ❌ | head를 더 움직이면 과적합 쪽 | Drive `runs/headfree_lr1e4_s24/eval_history.jsonl` |
| 8 | **model soup** (seed 3개 last 가중치 평균) | seed 분산 (인코더) | 기존 (Wortsman+ 2022) | 3개 | **46.4** | ✅ 소폭 | 모든 지표 상승, 추론 비용은 단일 모델과 같음 | `final/soup/` |
| 9 | **weight EMA** (decay 0.9999) | 같은 run 안 가중치 평균 | 기존 (Polyak averaging) | 24 (⏳ 2) | **46.8** (같은 run last 46.4) | ✅ 소폭 | 5개 지표 모두 상승, 학습 1번 | `ema_xpool_s24/`, `final/ema_bootstrap.json` |
| 10 | 8 또는 9 + U-Pool 2단계 (P=20) | 효율 | 본인(U-Pool) + 기존 | | soup 기준 R@1 46.5 | △ | 계산 2%로 R@1 유지, R@10·MnR은 베이스라인보다 나쁨 | `final/soup/soup_twostage.json` |
| 11 | U-Pool 갤러리 이웃 보정 (DBA 방식): U-Pool 벡터로 영상별 이웃 k개 → X-Pool 점수를 이웃 점수와 섞음, test 질의 사용 안 함 | hubness·순위 안정 (X-Pool은 질의 무관 영상 벡터가 없어 원래 불가능) | 본인 (DBA 아이디어를 U-Pool로 X-Pool에 적용) | s24에서 k=5, w=0.1 선택 → s0·s1·soup에 그대로 | s24 46.7→47.1, s0 46.0→46.6, s1 44.7→45.1, soup 46.4→46.7 | △ | 고르지 않은 모델 모두 +0.3~0.6이지만 s0+s1 합쳐 +0.5 [−0.1, +1.1], 24 vs 14 (p=0.14). 대조: 무작위 이웃도 s1에서 45.2, CLIP 평균 이웃이 s0에서 46.8 → U-Pool 고유 효과라고 단정 불가 | `final/dba_upool.json`, `final/dba_controls.json` |
| – | 참고: DSL (test 질의 전체로 정규화) | hubness 상한 | 기존 (CAMoE) | 3개 + soup | 48.8 / 49.9 / 49.2, soup 50.1 | 참고값 | **transductive**라 개선으로 주장 불가 | `final/dsl_check.json` |

- 💭 표 아래 1~2줄: 실패들의 공통점 (head나 점수를 건드린 시도는 모두 실패, 가중치를 평균한 시도만 성공)

#### 4.2 F1 (TA 피드백 대응)
- TA 피드백 원문 요지: query-adaptive hybrid pooling을 발전시키고 EERCF·TCMA와의 차이를 밝힐 것
- EERCF (AAAI'24): 질의 무관 coarse 표현으로 후보를 고르고 fine-grained 표현으로 재정렬. 표현 계층이 다름
- TCMA: 손실 가중치 고정(5:5:1), 문장별 온도를 Softplus(linear)로 예측
- F1의 차이 재료: 같은 풀링 모듈을 두 경로가 공유, 텍스트로 섞는 비율을 질의별로 예측, U-Pool 경로를 2단계 검색의 1단계 인덱스로도 씀
- 결과와 분석: 45.2/45.2, 게이트 b 0.14→0.51, std 0.046, 질의 길이와 Spearman 0.28. 모델 안에서 혼합(45.2)은 자기 x 경로(44.1)보다 +1.1이지만 두 경로가 모두 베이스라인보다 약해짐 `[final/gate/f1_mixed_aux05_s24]`
- 💭 왜 두 경로가 약해졌는지 본인 해석 (aux loss가 공유 모듈을 U-Pool 쪽으로 끌어당김 등)

#### 4.3 head 분석 📊 표 D
| 관찰 | 수치 | 근거 |
|---|---|---|
| 학습 후 head의 선형층 | 대각 ≈ 0.918~0.921, 대각 밖 RMS ≈ 0.004, LayerNorm γ ≈ 0.92 (seed·best/last 무관) | `final/drift/weight_drift.md` |
| weight decay만으로 줄어든 값 | ≈ 0.92 (AdamW decoupled decay 0.2, head lr 3e-5, 28,125 step) | 같음 |
| head를 "줄어든 identity"(c·I, bias 0)로 바꾸면 | R@1 46.7→44.5, 46.0→43.5, 44.7→43.6 | `final/soup/shrink_identity.json` |
| head를 더 움직이게 하면 (C1) | 같은 step에서 대부분 0.5~2 낮음 | C1 eval_history |

- ⚠️ "head가 학습되지 않는다"는 **쓰면 안 돼요** (shrink-identity에서 1.1~2.5 하락). 수치로 뒷받침되는 범위: identity 근처에서 조금만 움직임 / 그 작은 변화도 1~2.5점 / 더 움직이면 나빠짐
- 💭 이 관찰에서 "개선 여지는 인코더 쪽"으로 넘어가는 논리를 본인 말로 (과장 없이)

#### 4.4 인코더 가중치 평균 📊 표 E
| 모델 | t2v R@1 | R@5 | R@10 | MnR | v2t R@1 | 학습 횟수 | 추론 비용 |
|---|---|---|---|---|---|---|---|
| 베이스라인 3-seed 평균 (last) | 45.80 | 71.93 | 82.03 | 13.66 | – | 1 | 1× |
| 점수 앙상블 3개 (last, 전체) | 45.9 | 72.2 | 81.8 | 13.4 | – | 3 | 3× |
| **soup3_last** | **46.4** | 72.2 | 82.3 | 13.4 | 45.3 | 3 | 1× |
| soup3_best | 46.2 | 72.2 | 82.3 | 13.4 | 45.7 | 3 | 1× |
| 같은 run best+last soup (s0 / s1) | 46.2 / 45.0 | | | | | 1 | 1× |
| D1 같은 run last | 46.4 | 72.3 | 81.6 | 13.82 | 45.2 | 1 | 1× |
| **D1 EMA** | **46.8** | 72.9 | 81.8 | 13.55 | 45.9 | 1 | 1× |
| ⏳ seed 2 last / EMA | | | | | | 1 | 1× |
| ⏳ soup4_last / soup2_ema | | | | | | 4 / 2 | 1× |
출처: `final/soup/soup_summary.md`, `final/ensemble_last/ensemble_rerank.md`, `ema_xpool_s24/`
- ⚠️ 앙상블 비교는 **last끼리** (45.9). 예전 메모의 45.7은 best 체크포인트 앙상블 값

### 5장. 최종 방법과 결과

#### 5.1 구성
- **정확도 결과 = 가중치 평균 모델, 전체 계산** (soup3_last, 또는 seed 2 결과에 따라 EMA). 베이스라인 3-seed 평균을 **5개 지표 모두** 넘는 건 soup3 전체 계산뿐 (R@1 46.4 / R@5 72.2 / R@10 82.3 / MnR 13.4 / v2t 45.3 vs 46.17 / 72.03 / 82.03 / 13.64 / 44.63)
- **효율 결과 = 같은 모델 + U-Pool 2단계 (P=20, 계산 2%)**: R@1은 유지(46.5)하지만 ⚠️ **R@10 81.3, MnR 15.3으로 베이스라인보다 나쁨** (20위 밖 순위를 U-Pool이 정하기 때문). "정확도와 효율을 동시에"라고 쓰지 말고 R@1 기준이라고 명시
- EMA s24는 3-seed 평균 대비 R@10만 낮음 (81.8 vs 82.03), 같은 run last 대비로는 5개 모두 높음
- 최종 선택 규칙 (seed 2 결과 후): EMA가 seed 24·2 모두 last보다 높으면 EMA(학습 1번), 아니면 soup3
- 선택: U-Pool 갤러리 이웃 보정(표 C 11번)을 얹으면 soup3 46.7. 단, 효과가 U-Pool 고유라는 근거 약함 → 최종 방법에 넣는다면 대조 실험 결과까지 함께

#### 5.2 정량 📊 출처: `final/soup/soup_twostage.json`, `soup_bootstrap.json`, `final/ema_bootstrap.json`
| 모델 | 전체 X-Pool | U-Pool 단독 | 2단계 P=20 (계산 2%) |
|---|---|---|---|
| seed 24 / 0 / 1 last | 46.7 / 46.0 / 44.7 | 43.3 / 43.4 / 42.9 | 46.7 / 46.4 / 44.6 |
| 3-seed 평균 | 45.8 | 43.2 | 45.9 |
| soup3_last | 46.4 | 43.9 | 46.5 |
| ⏳ EMA (s24, s2) | 46.8 / | 계산 예정 | 계산 예정 |

paired bootstrap (질의 1,000개, 10,000회):
| 비교 | 차이 | 95% CI |
|---|---|---|
| soup3 vs 3-seed 질의별 평균 | +0.6 | [−0.33, +1.57] |
| soup3 + P20 vs 3-seed 평균 | +0.7 | [−0.33, +1.73] |
| soup3 vs s24 / s0 / s1 | −0.3 / +0.4 / +1.7 | s1만 CI가 0 제외 |
| EMA vs 같은 run last | +0.4 | [−0.6, +1.4] (16개 고침 / 12개 망침) |
| ⏳ EMA 두 쌍 합침 | | |

- ⚠️ "유의하게 넘었다"는 쓸 수 없음. 쓸 수 있는 범위: 평균 기준으로 모든 지표에서 일관되게 높음, 신뢰구간은 0을 포함
- ⚠️ EMA s24 vs 3-seed 평균 +1.0은 쓰지 말 것 (가장 좋은 seed를 평균과 비교, 불공정)

#### 5.3 정성 예시 📊 출처: `final/final_qualitative.json` (텍스트 표)
- EMA가 고친 질의 16개는 **모두 정답이 2~4위였던 질의** (2위 13개, 3위 1개, 4위 2개). 망친 12개는 1위 → 2~3위
- 예시 후보 (EMA vs 같은 run last):
  - "a band plays on a stage": 정답 4위 → 1위. 이전 1위 캡션 "a rock band performs on stage" (질의와 코사인 0.961)
  - "a child in pink watches a white bird in an open box": 4위 → 1위. 이전 1위 "a young girl shopping"
  - "a video game car is driving recklessly": 2위 → 1위. 이전 1위 "a boy plays grand theft auto 5"
  - 망친 예: "a man hits another man while wrestling" 1위 → 3위
- soup3: 세 seed가 모두 틀렸는데 soup가 맞힌 질의 1개 ("a man is giving an interview in a tv show", 2위 → 1위), 반대 1개
- 프레임 그림이 필요하면 Colab에서 `analysis/failure_gallery.py`로 해당 질의만 (요청하면 셀 제공)
- 💭 예시마다 왜 바뀌었는지 한 줄 관찰

#### 5.4 왜 좋아졌나 📊 출처: `final/final_breakdown.json`
**① intermediate 실패 유형은 그대로**
| 모델 | ≤6단어 | 7–9 | 10–12 | ≥13 | 한 번도 1위 아닌 영상 | N₁₀ 왜도 | 실패 중 비슷한 캡션(≥0.9) |
|---|---|---|---|---|---|---|---|
| s24 last | 33.9 | 40.6 | 54.3 | 66.3 | 338 | 0.90 | 15.8% |
| s0 last | 32.5 | 42.8 | 54.3 | 61.1 | 346 | 0.92 | 18.5% |
| s1 last | 33.2 | 41.2 | 49.3 | 61.6 | 363 | 0.89 | 16.8% |
| soup3_last | 32.8 | 42.5 | 53.8 | 63.7 | 344 | 0.89 | 17.2% |
| D1 last | 33.2 | 40.9 | 53.8 | 65.8 | 342 | 0.90 | 15.3% |
| D1 EMA | 34.3 | 41.8 | 54.8 | 63.7 | 341 | 0.95 | 16.0% |
- 비슷한 캡션 실패는 거의 못 고침: EMA 82개 중 2개, soup 84개 중 1개 (그 외 실패는 14개 / 23개 고침)
- 길이 구간별 차이는 대부분 CI가 0 포함. EMA는 ≥13단어에서 −2.1 [−4.39, −0.49] (사후 구간 분석이라 약하게)
- ⚠️ 길이 구분은 공백 기준이라 intermediate의 n(273)과 1~2개 다름 (271)

**② 대신 중간 순위 질의의 순위가 일관되게 올라감** (질의별 순위 변화, 부호 검정)
| 비교 | 베이스라인 순위 2–10 | 11–100 | >100 | 전체 (개선 / 악화) |
|---|---|---|---|---|
| EMA vs 같은 run last | 74 / 58 (p 0.19) | **80 / 47 (p 0.004)** | 13 / 14 | **167 / 131 (p 0.042)** |
| soup3 vs s24 last | 99 / 79 (p 0.15) | 81 / 57 (p 0.050) | 17 / 9 | 197 / 172 (p 0.21) |
- MnR: EMA 13.82→13.55, soup 13.79→13.37
- ⚠️ 구간(11–100)은 사후에 나눈 것 → 주 근거는 **전체 부호 검정(EMA p=0.042)**, 구간은 보조
- 💭 해석 재료: 가중치 평균은 특정 실패 유형(hub, 비슷한 캡션)을 고치는 게 아니라 순위 전반을 조금씩 안정화 → R@1 변화는 근소한 차이의 1·2위 뒤바뀜이 대부분 / MnR과 순위 부호 검정에서 더 분명

### 6장. 한계와 향후 방향
- 향상 폭이 작고 R@1 유의성 없음 (CI가 0 포함), 가장 좋은 단일 seed(46.7)는 soup로 못 넘음
- 대부분의 시도가 seed 1개 (F1, H, F1-FT, C1, D1)
- test set으로 모델 선택 (공식 코드, validation 없음) → last도 함께 보고, test-time 강도는 s24에서만 선택
- soup는 학습 3배, EMA는 seed 2 결과 전까지 1쌍
- 비슷한 캡션 실패(약 16%)와 hubness는 그대로 → 평가셋의 정답이 하나뿐인 문제와 연결
- DSL(transductive)은 +2~4점 (soup 50.1)이지만 QB-Norm(학습 캡션 사용)은 실패 → **test 질의 없이 하는 hubness 보정**이 향후 과제
- 💭 향후 방향 1~2개 본인 선택 (예: 다중 정답 평가, 학습 중 false negative 처리)

---

## 3. 표 F. 출처 구분 (7장)
| 요소 | 구분 | 인용 |
|---|---|---|
| U-Pool (균일 attention으로 질의 무관 인덱스, 이득 분해, 1단계) | 본인 (intermediate) | 관련: X-Pool 부록 C, Bain et al. 2022 |
| F1 질의별 혼합 풀링 | 본인 | 비교: EERCF, TCMA |
| pmi 점수 보정 (U-Pool 빼기) | 본인 | – |
| U-Pool 갤러리 이웃 보정 | 본인 적용 (아이디어는 기존 DBA) | Arandjelović & Zisserman, CVPR 2012 ✅ 서지 확인 |
| head 분석 (weight-decay shrink, shrink-identity, C1) | 본인 분석 | L2-SP (Li et al. 2018) 참고 |
| 2단계 검색 | 기존 | X-Pool 부록 C, Bain et al. 2022 |
| model soup | 기존 | Wortsman et al., ICML 2022 |
| weight EMA | 기존 | Polyak & Juditsky 1992 등 ✅ 서지 확인 |
| hard negative mining | 기존 아이디어 | ✅ 인용할 문헌 선택 |
| DSL | 기존 | Cheng et al. 2021 (CAMoE) |
| QB-Norm | 기존 | Bogolin et al., CVPR 2022 |

---

## 4. 제출 zip 계획

**구성 (zip 하나)**
```
JaehyunKim_Assignment2_Final.zip
├── report/JaehyunKim_Assignment2_Final_Report.pdf   (또는 .docx)
└── code/
    ├── README.md            코드 구조, 실행 방법, "실험 → 코드 → 결과 파일" 대응표
    ├── src/ analysis/ proxy/ scripts/ notebooks/ tests/ requirements-colab.txt
    ├── experiments/results/  보고서의 모든 수치 근거 (작은 JSON/MD)
    ├── experiments/LOG.md
    └── docs/BASELINE_XPOOL.md, DATASET_FACTSHEET*.md   재현 메모
```
**넣지 않는 것**
- `third_party/xpool`: 공식 코드. `scripts/setup_xpool.sh`가 고정 커밋(bc88718)으로 clone
- 체크포인트(각 약 600MB), 영상, 프레임 캐시, Drive에만 있는 dump
- 내부 계획·협업 문서 (HANDOFF, COLLAB, ROADMAP, IDEAS, *_OUTLINE, OVERNIGHT_REPORT, RELATED_WORK, CLAUDE.md, AGENTS.md) ⚠️ 보고서 작성 가이드가 zip에 들어가면 "보고서를 AI가 썼다"는 오해 소지

**만드는 방법**
```bash
git pull                                    # 최신 main
python scripts/make_submission.py --dry_run # 들어갈 파일 목록 확인
python scripts/make_submission.py --report <보고서 경로>.pdf
```
- git으로 관리되는 파일만 넣어서 캐시·체크포인트가 섞일 수 없음. 시험 빌드: 약 0.9MB, zip 검사 OK
- 로컬이 없으면: 보고서 파일을 주면 Claude가 같은 스크립트로 만들어서 전달 가능

**제출 전 확인**
- [ ] seed 2 결과 반영 후 `experiments/results/ema_xpool_s2/` 저장소에 추가 (⏳ Claude)
- [ ] zip 안 `code/README.md`의 대응표와 보고서 표 번호가 맞는지
- [ ] 보고서 PDF 그림 깨짐 확인
- [ ] 파일 이름에 학번·이름 (과제 양식이 있으면 따르기)

---

## 5. 작성 시 감점 방지 체크
- [ ] "head가 학습되지 않는다" 쓰지 않기 (4.3 ⚠️)
- [ ] 베이스라인 대비 "유의하게 향상" 쓰지 않기 (CI가 0 포함)
- [ ] 비교 기준을 처음부터 3-seed 평균으로 명시, 4-seed는 추가 열
- [ ] EMA s24 vs 3-seed 평균(+1.0) 같은 불공정 비교 쓰지 않기
- [ ] DSL은 transductive 참고값으로만 (intermediate에서도 "진단용"이라 했음)
- [ ] C1, H는 "중단" 명시, 최종 결과처럼 쓰지 않기
- [ ] seed 1개 결과는 "1 seed" 명시
- [ ] test-time 강도는 s24에서 선택했다고 명시
- [ ] TA 피드백(F1, EERCF·TCMA 차이)에 대한 답이 4.2에 있는지
- [ ] Intermediate에서 예고한 F2(질의 적응형 온도): **학습형은 돌리지 않았고**, test-time 온도·길이별 온도(표 C 5번)로만 시험했다고 정확히 쓰기
- [ ] AI 사용 고지가 실제 사용 범위(코드, 실험 자동화, 논문 이해)와 일치
