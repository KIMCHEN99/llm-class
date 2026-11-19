from pathlib import Path
from html import escape

ROOT = Path(__file__).resolve().parents[1] / 'assets'
NAVY, MUTED, TEAL, PURPLE, LINE = '#152438', '#5B687A', '#008A80', '#6055CD', '#DFE5EF'

def svg(w,h,content):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img"><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{MUTED}"/></marker></defs><rect width="{w}" height="{h}" rx="20" fill="#FAFBFE"/><g font-family="Malgun Gothic, Noto Sans KR, sans-serif">{content}</g></svg>'''

def text(x,y,s,size=22,color=NAVY,weight='normal',anchor='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>'

def rect(x,y,w,h,fill='#FFFFFF',stroke=LINE):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{fill}" stroke="{stroke}"/>'

def arrow(x1,y1,x2,y2,color=MUTED):
    return f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" fill="none" stroke-width="2" marker-end="url(#arrow)"/>'

p = text(45,50,'01 / THE RNN CELL',19,TEAL,'bold')
p += text(45,100,'현재 단어 + 이전 기억 → 새 기억 → 다음 단어',32,weight='bold')
p += text(45,140,'수업 수식의 Wₓ = 원본 U  ·  Wₕ = 원본 W  ·  원본은 편향을 생략',21,MUTED)
p += rect(45,192,245,137) + text(68,228,'현재 단어 xₜ',23,TEAL,'bold') + text(68,266,'xs[i]  ·  42×1',21) + text(68,300,'해당 단어 자리만 1',19,MUTED)
p += rect(45,365,245,137) + text(68,401,'이전 기억 hₜ₋₁',23,PURPLE,'bold') + text(68,439,'hs[i−1]  ·  100×1',21) + text(68,473,'이전 단어까지의 요약',19,MUTED)
p += arrow(290,258,420,290) + text(310,232,'U 곱하기',19,TEAL,'bold')
p += arrow(290,433,420,385) + text(310,465,'W 곱하기',19,PURPLE,'bold')
p += rect(425,228,320,232,'#EDF7F5','#B6DCD5') + text(452,273,'두 결과를 더하고 tanh',23,TEAL,'bold')
p += text(452,315,'hₜ = tanh(Uxₜ + Whₜ₋₁)',22) + text(452,364,'새 기억 hs[i]',27,weight='bold') + text(452,409,'100×1',22,MUTED)
p += arrow(745,335,818,335) + text(770,310,'V',21,TEAL,'bold')
p += rect(823,228,330,232) + text(847,273,'다음 단어 후보 42개',23,weight='bold')
p += text(847,315,'ys[i] = V @ hs[i]',22) + text(847,360,'softmax → ps[i]',22,TEAL,'bold') + text(847,409,'점수 → 합이 1인 확률',20,MUTED)
p += '<path d="M585 460 V535 H150 V510" stroke="#6055CD" stroke-width="2" fill="none" marker-end="url(#arrow)"/>'
p += text(425,575,'다음 단어를 읽을 때는 이 새 기억이 ‘이전 기억’이 된다.',22,PURPLE,'bold')
p += text(45,628,'코드: hs[i] = np.tanh(np.dot(U, xs[i]) + np.dot(W, hs[i - 1]))',23)
(ROOT/'rnn-flow.svg').write_text(svg(1200,670,p),encoding='utf-8')

p = text(45,50,'02 / TRAINING & GENERATION',19,TEAL,'bold') + text(45,101,'학습할 때와 생성할 때, 무엇이 다음 입력일까?',32,weight='bold')
for y,title,subtitle,color in [(155,'학습','실제 원문의 단어를 읽고, 다음 단어를 정답으로 채점한다.',TEAL),(352,'생성','방금 고른 예측 단어를 다음 입력으로 넣는다. 가중치는 고정한다.',PURPLE)]:
    p += text(45,y,title,24,color,'bold') + text(145,y,subtitle,20,MUTED)
    labels = ['나라의','말이','중국과'] if title=='학습' else ['시작 단어','예측 단어 1','예측 단어 2']
    for i,label in enumerate(labels):
        x=65+i*365
        p += rect(x,y+28,270,68,'#EDF7F5' if title=='학습' else '#F1EFFB') + text(x+135,y+72,label,23,color,'bold','middle')
        if i<2:p+=arrow(x+280,y+61,x+355,y+61)
    if title=='학습':
        for i,label in enumerate(['정답: 말이','정답: 중국과','정답: 달라']):p+=text(200+i*365,y+132,label,21,MUTED,anchor='middle')
    else:p+=text(65,y+132,'반복마다 h는 바뀌고, U·W·V는 바뀌지 않는다.',21,PURPLE)
p += rect(45,543,1110,152,'#FFF8EC','#E8D7B8') + text(70,582,'원본에서 찾은 상태 전달 문제',23,'#8F601A','bold')
p += text(70,626,'구간: A B C → B C D    |    기억은 C까지 읽은 상태로 B에 전달',23)
p += text(70,666,'수정: 문장 안에서는 한 번씩 순서대로 읽고, 새 문장은 기억 0에서 시작',21,MUTED)
(ROOT/'rnn-sequence.svg').write_text(svg(1200,735,p),encoding='utf-8')

p = '<rect x="0" y="0" width="1200" height="300" rx="20" fill="#152438"/>'
p += text(55,58,'LLM CLASS / LEARNING NOTEBOOK',19,'#6BD4C1','bold') + text(55,125,'수식에서 코드로, 코드에서 실험으로',38,'#FFFFFF','bold')
p += text(55,174,'수업 원본을 읽고 · 작은 숫자로 이해하고 · 수정한 내용을 실행으로 확인한다',22,'#C7D3E2')
for i,(label,color) in enumerate([('01  RNN','#6BD4C1'),('02  LSTM','#A9A3ED'),('03  BERT','#C9D3DF')]):
    p+=text(55+i*280,250,label,26,color,'bold')
(ROOT/'llm-class.svg').write_text(svg(1200,300,p),encoding='utf-8')
print('구조 그림 3개 작성 완료')
