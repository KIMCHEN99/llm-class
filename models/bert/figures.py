"""실제 BERT 학습·검증 손실과 고정 인코더 캐시 실험의 그래프."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager


def main():
    root=Path(__file__).resolve().parents[2]
    r=json.loads(Path(__file__).with_name('results.json').read_text(encoding='utf-8'))
    names={f.name for f in font_manager.fontManager.ttflist}
    font=next((f for f in ('Malgun Gothic','Noto Sans CJK KR','AppleGothic') if f in names),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'font.size':12,'axes.unicode_minus':False,
                         'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(13.8,5.8),facecolor='#FAFBFE',gridspec_kw={'width_ratios':[1.15,1]})
    fig.subplots_adjust(left=.075,right=.96,top=.72,bottom=.20,wspace=.32)
    fig.text(.055,.93,'03 / BERT EXPERIMENT',color='#008A80',fontsize=12,weight='bold')
    fig.text(.055,.845,'학습 손실과 새 질문의 결과를 구분하기',color='#152438',fontsize=23,weight='bold')
    for ax in axes:
        ax.set_facecolor('#FAFBFE');ax.spines[['left','bottom']].set_color('#C5CDDA');ax.tick_params(colors='#59677A')
    h=r['improved']['history'];ax=axes[0]
    ax.plot([x['epoch'] for x in h],[x['train_loss'] for x in h],color='#008A80',lw=2.3,label='학습 12개')
    ax.plot([x['epoch'] for x in h],[x['validation_loss'] for x in h],color='#6055CD',lw=2.3,label='검증 6개')
    best=r['improved']['best_epoch'];ax.axvline(best,color='#B5822B',ls='--',lw=1.5,label=f'선택: {best} epoch')
    ax.set_xlabel('pooler·분류층 학습 epoch');ax.set_ylabel('평균 Cross-Entropy 손실')
    ax.set_title('A. 고정 인코더 모델의 학습 기록',loc='left',fontsize=14,pad=17,weight='bold')
    ax.legend(frameon=False,fontsize=10);ax.grid(axis='y',color='#DFE5EF',lw=.8)
    ax=axes[1];b=r['improved']['benchmark']
    values=[b['recompute_ms_per_update'],b['cache_ms_per_update']]
    ax.barh([1,0],values,color=['#6055CD','#008A80'],height=.42)
    ax.set_yticks([1,0],['특징 재계산','특징 캐시'])
    ax.set_xscale('log');ax.set_xlim(.5,max(values)*3.8)
    ax.set_xlabel('12문장 head 갱신 1회 (ms · 로그 눈금)')
    ax.set_title('B. 같은 인코더 고정 조건의 시간',loc='left',fontsize=14,pad=17,weight='bold')
    for y,value in zip([1,0],values):
        ax.text(value*1.08,y,f'{value:.2f} ms',va='center',fontsize=11,weight='bold',color='#152438')
    ax.set_ylim(-.65,1.65)
    fig.text(.055,.055,'A: 검증 손실이 가장 낮은 상태를 복원했다. 평가 질문은 epoch 선택에 쓰지 않았다.',color='#59677A',fontsize=10)
    fig.text(.61,.055,'B: CPU · 3회 중앙값 · 캐시 생성 비용 제외',color='#59677A',fontsize=10)
    fig.savefig(root/'assets/bert-results.svg',facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=='__main__':main()
