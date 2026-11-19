"""LSTM 결과 JSON으로 셀 경로 예시와 실제 학습 손실 그래프를 만든다."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter


def main():
    root=Path(__file__).resolve().parents[2]
    r=json.loads(Path(__file__).with_name('results.json').read_text(encoding='utf-8'))
    names={f.name for f in font_manager.fontManager.ttflist}
    font=next((f for f in ('Malgun Gothic','Noto Sans CJK KR','AppleGothic') if f in names),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'font.size':12,'axes.unicode_minus':False,
                         'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(13.8,5.8),facecolor='#FAFBFE')
    fig.subplots_adjust(left=.075,right=.97,top=.72,bottom=.20,wspace=.33)
    fig.text(.055,.93,'02 / LSTM EXPERIMENT',color='#008A80',fontsize=12,weight='bold')
    fig.text(.055,.845,'기억의 경로를 이해하고, 실제 손실을 확인하기',color='#152438',fontsize=23,weight='bold')
    for ax in axes:
        ax.set_facecolor('#FAFBFE');ax.grid(axis='y',color='#DFE5EF',linewidth=.8)
        ax.spines[['left','bottom']].set_color('#C5CDDA');ax.tick_params(colors='#59677A')
    path=r['checks']['fixed_gate_cell_path']
    ax=axes[0]
    ax.plot([x['steps'] for x in path],[x['forget_0_5'] for x in path],'-o',color='#6055CD',label='f = 0.5',lw=2.5)
    ax.plot([x['steps'] for x in path],[x['forget_sigmoid_1'] for x in path],'-o',color='#008A80',label='f = sigmoid(1)',lw=2.5)
    ax.set_yscale('log');ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:.0e}'))
    ax.set_xlabel('전달한 시점 수');ax.set_ylabel('셀 직통 경로의 비율 · 로그 눈금')
    ax.set_title('A. 게이트를 고정한 계산 예시',loc='left',fontsize=14,pad=17,weight='bold')
    ax.legend(frameon=False,fontsize=11)
    loss=r['application']['losses'];ax=axes[1]
    ax.plot([x['epoch'] for x in loss],[x['train_mean_loss'] for x in loss],'-o',color='#008A80',lw=2.5)
    ax.set_xlabel('학습 epoch');ax.set_ylabel('위치당 평균 학습 손실')
    ax.set_title('B. 점검 문장 9개로 실제 학습',loc='left',fontsize=14,pad=17,weight='bold')
    ax.set_ylim(0,2.4)
    ax.annotate(f"{loss[-1]['train_mean_loss']:.3f}",(loss[-1]['epoch'],loss[-1]['train_mean_loss']),xytext=(-15,18),textcoords='offset points',color='#008A80',weight='bold')
    fig.text(.055,.055,'A는 고정 게이트의 이론적 경로 비율이다. 학습 모델의 전체 기울기·정확도가 아니다.',color='#59677A',fontsize=10)
    fig.text(.61,.055,'B: 은닉 16 · 시드 13 · 학습률 0.1',color='#59677A',fontsize=10)
    fig.savefig(root/'assets/lstm-results.svg',facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=='__main__':main()
