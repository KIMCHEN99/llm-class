"""results.json에서 보고서 그래프를 다시 만든다. 실행: python -m models.rnn.figures"""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import ScalarFormatter


def main():
    root = Path(__file__).resolve().parents[2]
    results = json.loads(Path(__file__).with_name('results.json').read_text(encoding='utf-8'))
    # Windows에서는 맑은 고딕, 다른 환경에서는 설치된 한글 글꼴을 사용한다.
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in ('Malgun Gothic', 'Noto Sans CJK KR', 'AppleGothic') if name in available), 'DejaVu Sans')
    plt.rcParams.update({'font.family': font, 'font.size': 12, 'axes.unicode_minus': False,
                         'svg.fonttype': 'path', 'axes.spines.top': False, 'axes.spines.right': False})
    lengths = [r['sequence_length'] for r in results['timing']]
    nested = [r['nested_ms'] for r in results['timing']]
    reverse = [r['reverse_ms'] for r in results['timing']]
    x = list(range(len(lengths)))
    navy, indigo, teal, muted = '#152438', '#6055CD', '#008A80', '#59677A'
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8), gridspec_kw={'width_ratios': [1.25, 1]}, facecolor='#FAFBFE')
    fig.subplots_adjust(left=.07, right=.96, top=.72, bottom=.20, wspace=.27)
    fig.text(.055, .93, '03 / EXPERIMENT', color=teal, fontsize=12, weight='bold')
    fig.text(.055, .845, '같은 기울기, 되돌아가는 계산은 더 적게', color=navy, fontsize=23, weight='bold')
    for ax in axes:
        ax.set_facecolor('#FAFBFE')
        ax.set_xticks(x, lengths)
        ax.set_yscale('log')
        ax.grid(axis='y', which='major', color='#DFE5EF', linewidth=.8)
        ax.spines[['left', 'bottom']].set_color('#C5CDDA')
        ax.tick_params(colors=muted)
        ax.set_xlabel('입력 길이 T', color=muted, labelpad=12)
    ax = axes[0]
    ax.plot(x, nested, '-o', color=indigo, linewidth=2.5, markersize=7, label='중첩 순회')
    ax.plot(x, reverse, '-o', color=teal, linewidth=2.5, markersize=7, label='역순 한 번')
    ax.set_ylabel('역전파 시간 (ms · 로그 눈금)', color=muted)
    ax.set_title('A. CPU에서 측정한 시간', loc='left', fontsize=14, color=navy, pad=17, weight='bold')
    ax.legend(frameon=False, loc='upper left', fontsize=11)
    ax.set_ylim(.15, max(nested)*3.5)
    ax.set_xlim(-.25, 4.7)
    for series, color in ((nested, indigo), (reverse, teal)):
        ax.annotate(f'{series[-1]:,.2f} ms', (4, series[-1]), xytext=(10, 0), textcoords='offset points', va='center', fontsize=10, weight='bold', color=color)
    ax = axes[1]
    ax.plot(x, [t*(t+1)/2 for t in lengths], '-s', color=indigo, linewidth=2.5, markersize=6, label='T(T+1)/2')
    ax.plot(x, lengths, '-s', color=teal, linewidth=2.5, markersize=6, label='T')
    ax.set_ylabel('은닉 계산을 되짚는 횟수 · 로그 눈금', color=muted)
    ax.set_title('B. 반복문 구조에서 센 횟수', loc='left', fontsize=14, color=navy, pad=17, weight='bold')
    ax.legend(frameon=False, loc='upper left', fontsize=11)
    ax.set_ylim(8, 110000)
    fig.text(.055, .055, '측정: 사전 42 · 은닉 32 · 동일한 순전파 결과 · 클리핑 제외 · 길이별 9회 중앙값', color=muted, fontsize=10)
    fig.text(.57, .055, 'B는 이론적 반복 횟수이며, 측정 시간이 아니다.', color=muted, fontsize=10)
    fig.savefig(root / 'assets/rnn-bptt.svg', facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == '__main__':
    main()
