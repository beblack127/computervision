import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams['font.family'] = 'Noto Sans CJK KR'; plt.rcParams['axes.unicode_minus'] = False
import os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'experiments', 'results')
# ---------- Figure: head analysis ----------
c1 = [json.loads(l) for l in open(f'{R}/headfree_lr1e4_s24_eval_history_partial.jsonl')]; c1 = sorted({x['global_step']: x for x in c1 if 'R1' in x}.values(), key=lambda x: x['global_step'])
bs = [json.loads(l) for l in open(f'{R}/xpool_9k_s24/eval_history.jsonl')]; bs = sorted({x['global_step']: x for x in bs if 'R1' in x}.values(), key=lambda x: x['global_step'])
sh = json.load(open(f'{R}/final/soup/shrink_identity.json'))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={'width_ratios': [1.6, 1]})
a = ax[0]
a.plot([x['global_step'] for x in bs], [x['R1'] for x in bs], color='#2b6cb0', lw=1.6, label='베이스라인 (seed 24)')
a.plot([x['global_step'] for x in c1], [x['R1'] for x in c1], color='#c05621', lw=1.6, label='head 학습률 ×3.3, weight decay 0 (중단)')
a.axvline(2812, color='gray', ls=':', lw=1); a.text(2900, 39.4, 'warm-up 끝', fontsize=8, color='gray')
a.axvline(c1[-1]['global_step'], color='#c05621', ls='--', lw=0.8); a.text(c1[-1]['global_step'] + 300, 47.0, '중단 (68%)', fontsize=8, color='#c05621')
a.set_xlabel('학습 step'); a.set_ylabel('t2v R@1 (%)'); a.set_title('(a) 풀링 head 학습 조건을 바꾼 경우의 학습 곡선', fontsize=10)
a.set_ylim(39, 47.5); a.legend(fontsize=8, loc='lower right', frameon=False); a.grid(alpha=0.25)
b = ax[1]; seeds = ['xpool_9k_s24_last', 'xpool_9k_s0_last', 'xpool_9k_s1_last']; lab = ['seed 24', 'seed 0', 'seed 1']
import numpy as np; x = np.arange(3); w = 0.36
t = [sh[s]['trained']['R1'] for s in seeds]; s_ = [sh[s]['shrunk_identity']['R1'] for s in seeds]
b.bar(x - w/2, t, w, color='#2b6cb0', label='학습된 head'); b.bar(x + w/2, s_, w, color='#a0aec0', label='축소된 항등 head (c·I)')
for i in range(3):
    b.text(x[i] - w/2, t[i] + 0.1, f'{t[i]:.1f}', ha='center', fontsize=8); b.text(x[i] + w/2, s_[i] + 0.1, f'{s_[i]:.1f}', ha='center', fontsize=8)
b.set_xticks(x); b.set_xticklabels(lab); b.set_ylim(42, 48); b.set_ylabel('t2v R@1 (%)'); b.set_title('(b) 학습된 head vs 축소된 항등 head', fontsize=10)
b.legend(fontsize=8, frameon=False, loc='upper right'); b.grid(axis='y', alpha=0.25)
plt.tight_layout(); plt.savefig('fig_head.png', dpi=220); plt.close()
# ---------- Figure: overall flow ----------
fig, a = plt.subplots(figsize=(10, 5.6)); a.set_xlim(0, 100); a.set_ylim(0, 60); a.axis('off')
C = {'base': '#e2e8f0', 'fail': '#fed7d7', 'part': '#fefcbf', 'ok': '#c6f6d5', 'key': '#bee3f8'}
def box(x, y, w, h, txt, c, fs=8.5, bold=False):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=c, ec='#4a5568', lw=0.8))
    a.text(x + w/2, y + h/2, txt, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', linespacing=1.35)
def arrow(x1, y1, x2, y2):
    a.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color='#4a5568', lw=1))
a.text(1, 57.5, 'Intermediate', fontsize=10, fontweight='bold', color='#2d3748'); a.text(1, 39.5, 'Final', fontsize=10, fontweight='bold', color='#2d3748')
box(1, 47, 24, 8, '베이스라인 재현\n3 seed R@1 46.17 ± 0.76', C['base'])
box(30, 47, 30, 8, '한계 분석\n짧은 질의 · hubness · 비슷한 캡션', C['base'])
box(65, 47, 34, 8, 'U-Pool로 이득 분해, 2단계 검색\n계산 2%로 R@1 유지, 정확도는 그대로', C['key'])
arrow(25.6, 51, 29.4, 51); arrow(60.6, 51, 64.4, 51)
box(1, 25, 46, 12, '① 풀링·점수를 바꾸는 시도\n질의별 혼합 풀링 45.2 × · 이어서 학습 × · 어려운 음성 예시 × (중단)\ntest-time 변형 13종 × · 점수 보정 3종 ×\nU-Pool 이웃 점수 보정 △ (유의하지 않음)', C['fail'], fs=8)
box(53, 25, 46, 12, '② 풀링 head 진단\nhead는 항등 근처에 머묾 (대각 ≈ 0.92)\n그 작은 변화도 R@1 1~2.5점 기여\nhead 학습 조건을 바꾸면 하락 (× , 중단)', C['part'], fs=8)
arrow(82, 46.4, 76, 37.6); arrow(47.6, 31, 52.4, 31)
box(1, 6, 46, 12, '③ 인코더 가중치 평균\n점수 앙상블 45.9 × (추론 3배)\nmodel soup 46.4 ✓ (추론 1배)\nweight EMA 46.8 ✓ (seed 1개, 학습 1번)', C['ok'], fs=8)
box(53, 6, 46, 12, '최종 모델: model soup (seed 3개 가중치 평균)\n3-seed 평균 대비 5개 지표 모두 높음\n효율 변형: + U-Pool 2단계 (계산 2%, R@1 46.5)', C['key'], fs=8, bold=False)
arrow(76, 24.4, 30, 18.6); arrow(47.6, 12, 52.4, 12)
for i, (k, t) in enumerate([('ok', '효과 있음'), ('part', '진단'), ('fail', '효과 없음')]):
    a.add_patch(FancyBboxPatch((66 + i * 11.5, 0.3), 2.2, 1.8, boxstyle='round,pad=0.1', fc=C[k], ec='#4a5568', lw=0.6)); a.text(69 + i * 11.5, 1.2, t, fontsize=7.5, va='center')
plt.savefig('fig_flow.png', dpi=220, bbox_inches='tight'); plt.close()
print('ok')
