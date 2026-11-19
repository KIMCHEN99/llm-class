"""보고서의 LSTM·BERT 구조도를 만든다. 실행: python assets/build_sequence_diagrams.py"""
from html import escape
from pathlib import Path

ROOT=Path(__file__).resolve().parent
NAVY,MUTED,TEAL,PURPLE,LINE='#152438','#5B687A','#008A80','#6055CD','#DFE5EF'

def text(x,y,value,size=22,color=NAVY,weight='normal',anchor='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>'

def rect(x,y,w,h,fill='#FFFFFF',stroke=LINE):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{fill}" stroke="{stroke}"/>'

def arrow(x1,y1,x2,y2,color=MUTED):
    return f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" fill="none" stroke-width="2" marker-end="url(#arrow)"/>'

def save(name,height,content):
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}" role="img"><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10Z" fill="{MUTED}"/></marker></defs><rect width="1200" height="{height}" rx="20" fill="#FAFBFE"/><g font-family="Malgun Gothic, Noto Sans KR, sans-serif">{content}</g></svg>'
    (ROOT/name).write_text(svg,encoding='utf-8')


def lstm():
    p=text(45,50,'02 / LSTM CELL',19,TEAL,'bold')+text(45,102,'무엇을 남기고, 넣고, 보여 줄까?',33,weight='bold')
    p+=rect(45,142,1110,82,'#EDF7F5','#B6DCD5')
    p+=text(70,176,'공통 입력 X[t] = [HS[t−1]; x[t]]',24,TEAL,'bold')
    p+=text(70,207,'이전 h 25칸 + 현재 단어 원핫 42칸 = 67칸. 같은 입력으로 네 계산을 한다.',21,MUTED)
    names=[('F · forget','남길 비율','sigmoid(Wf @ X + bf)',TEAL),('I · input','추가할 비율','sigmoid(Wi @ X + bi)',TEAL),('C · candidate','새 후보 내용','tanh(Wc @ X + bc)','#94621E'),('O · output','드러낼 비율','sigmoid(Wo @ X + bo)',PURPLE)]
    for i,(name,meaning,code,color) in enumerate(names):
        x=45+i*283
        p+=arrow(x+130,224,x+130,268)
        p+=rect(x,273,260,140)+text(x+18,312,name,22,color,'bold')
        p+=text(x+18,347,meaning+' · 25칸',20)+text(x+18,384,code,18,MUTED)
    p+=rect(45,458,1110,135,'#F2EFFB','#D4CEEC')
    p+=text(70,496,'셀 상태 CS · 누적 기억',24,PURPLE,'bold')
    p+=text(70,539,'CS[t] = F[t] × CS[t−1] + I[t] × C[t]',30,weight='bold')
    p+=text(70,573,'남긴 이전 기억 + 비율을 조절해 추가한 후보 기억. ×는 같은 위치끼리 곱한다.',21,MUTED)
    p+=arrow(458,413,458,451)+text(480,440,'F · I · C 사용',18,MUTED)
    p+=arrow(1070,413,1070,634,PURPLE)
    p+=rect(45,641,1110,113)+text(70,680,'은닉 상태 HS · 밖으로 보여 줄 기억',24,TEAL,'bold')
    p+=text(70,724,'HS[t] = O[t] × tanh(CS[t])',27,weight='bold')+text(575,724,'→ Wy @ HS[t] + by → 후보 점수 42개',22,MUTED)
    p+=arrow(458,593,458,634,PURPLE)
    p+=text(45,802,'주의: 코드의 C는 후보이고, 수업 수식의 실제 셀 상태 Cₜ는 코드의 CS다.',23,PURPLE,'bold')
    save('lstm-flow.svg',845,p)


def evaluation():
    p=text(45,50,'02 / INPUTS AT EVALUATION',19,TEAL,'bold')+text(45,101,'평가와 생성은 다음 입력이 다르다',32,weight='bold')
    for y,title,subtitle,labels,color in [(160,'원본 test','원문의 실제 단어들을 계속 넣는다.',['나라의','실제: 말이','실제: 중국과'],TEAL),(363,'추가한 generate','방금 예측한 단어를 다시 넣는다.',['나라의','예측: 말이','예측: 중국과'],PURPLE)]:
        p+=text(45,y,title,24,color,'bold')+text(265,y,subtitle,21,MUTED)
        for i,label in enumerate(labels):
            x=65+i*365
            p+=rect(x,y+30,270,70,'#EDF7F5' if color==TEAL else '#F2EFFB')+text(x+135,y+75,label,24,color,'bold','middle')
            if i<2:p+=arrow(x+280,y+65,x+355,y+65)
        p+=text(65,y+137,'h와 셀 상태를 이어 전달한다. 다음 단어를 고를 때 가중치는 바뀌지 않는다.' if color==PURPLE else '각 위치에서 맞힌 다음 단어를 정답과 비교한다.',21,MUTED)
    p+=rect(45,565,1110,95,'#FFF8EC','#E8D7B8')
    p+=text(70,604,'이번 원본 학습에서는 둘 다 42/42였지만, 계산 방식은 다르다.',23,'#8F601A','bold')
    p+=text(70,640,'생성 중 한 번 틀리면 다음 입력도 바뀐다. 두 결과 모두 학습한 문장을 확인한 값이다.',20,MUTED)
    save('lstm-evaluation.svg',700,p)


def bert():
    p=text(45,50,'03 / BERT CLASSIFICATION',19,TEAL,'bold')+text(45,102,'질문 전체를 읽고, 주제 점수 3개로',33,weight='bold')
    p+=rect(45,143,1110,92)+text(70,181,'질문 12개 → 모델용 tokenizer',24,TEAL,'bold')
    p+=text(70,216,'input_ids · attention_mask · token_type_ids   (12,19)     |     labels는 별도 (12,)',21,MUTED)
    p+=arrow(600,235,600,266)
    p+=rect(45,272,1110,80,'#EDF7F5','#B6DCD5')+text(70,307,'Token + Position + Segment 임베딩',24,TEAL,'bold')
    p+=text(70,337,'각 토큰을 768개 숫자로 표현 → (12,19,768)',21,MUTED)
    p+=arrow(600,352,600,383)
    p+=rect(45,389,1110,188,'#F2EFFB','#D4CEEC')+text(70,426,'BERT Encoder × 12 · model(**inputs) 안의 계산',25,PURPLE,'bold')
    stages=[('양방향 Attention','head 12 × 64'),('Add & LayerNorm','입력 + 새 결과'),('Linear → GELU → Linear','768 → 3072 → 768'),('Add & LayerNorm','출력 (12,19,768)')]
    for i,(a,b) in enumerate(stages):
        x=65+i*276
        p+=rect(x,450,245,97)+text(x+122,488,a,19,NAVY,'bold','middle')+text(x+122,526,b,19,MUTED,anchor='middle')
        if i<3:p+=arrow(x+249,499,x+271,499)
    p+=arrow(600,577,600,608)
    bottom=[('[CLS] 대표 위치','(12,768)'),('pooler · Linear+tanh','(12,768)'),('문장 분류 Linear','(12,3)')]
    for i,(a,b) in enumerate(bottom):
        x=45+i*380
        p+=rect(x,615,350,102)+text(x+175,655,a,23,TEAL if i==2 else NAVY,'bold','middle')+text(x+175,692,b,21,MUTED,anchor='middle')
        if i<2:p+=arrow(x+355,667,x+375,667)
    p+=text(45,769,'0 도서관 · 1 장학금 · 2 수강신청   |   다음 단어를 생성하는 출력이 아니다.',23,TEAL,'bold')
    save('bert-flow.svg',815,p)


if __name__=='__main__':
    lstm();evaluation();bert()
    print('LSTM·BERT 구조도 3개 생성 완료')
