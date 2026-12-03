"""Generate Korean assignment PDF from actual outputs/metrics.json.
Set GITHUB_URL env var to embed your real repository address before submitting.
"""
from pathlib import Path
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
                                PageBreak, KeepTogether, HRFlowable)
from reportlab.lib.units import mm
import os,json,pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'
DATA=json.loads((OUT/'metrics.json').read_text(encoding='utf-8'))
comp=pd.DataFrame(DATA['comparison'])
GH=os.getenv('GITHUB_URL','').strip()
REPORT=ROOT/'Titanic_특성공학_분석보고서.pdf'
FONT_DIR=Path('/usr/share/fonts/truetype/nanum')
pdfmetrics.registerFont(TTFont('NanumSquare',str(FONT_DIR/'NanumSquareR.ttf')))
pdfmetrics.registerFont(TTFont('NanumSquare-Bold',str(FONT_DIR/'NanumSquareB.ttf')))
pdfmetrics.registerFontFamily('NanumSquare',normal='NanumSquare',bold='NanumSquare-Bold',italic='NanumSquare',boldItalic='NanumSquare-Bold')
NAVY=colors.HexColor('#18334F'); BLUE=colors.HexColor('#346A92'); PALE=colors.HexColor('#EFF4F8')
INK=colors.HexColor('#253343'); MUTED=colors.HexColor('#596C7B'); LINE=colors.HexColor('#D6E0E8')
ACCENT=colors.HexColor('#B47D42')
STYLES={
    'coverKicker':ParagraphStyle('coverKicker',fontName='NanumSquare-Bold',fontSize=11,leading=17,textColor=BLUE,spaceAfter=20),
    'coverTitle':ParagraphStyle('coverTitle',fontName='NanumSquare-Bold',fontSize=27,leading=37,textColor=NAVY,spaceAfter=12),
    'coverSub':ParagraphStyle('coverSub',fontName='NanumSquare',fontSize=12,leading=20,textColor=INK),
    'h1':ParagraphStyle('h1',fontName='NanumSquare-Bold',fontSize=17,leading=24,textColor=NAVY,spaceAfter=11),
    'h2':ParagraphStyle('h2',fontName='NanumSquare-Bold',fontSize=11.3,leading=17,textColor=BLUE,spaceBefore=11,spaceAfter=7),
    'body':ParagraphStyle('body',fontName='NanumSquare',fontSize=9.5,leading=16,textColor=INK,spaceAfter=7,wordWrap='CJK'),
    'small':ParagraphStyle('small',fontName='NanumSquare',fontSize=8.3,leading=13.5,textColor=INK,spaceAfter=4,wordWrap='CJK'),
    'tiny':ParagraphStyle('tiny',fontName='NanumSquare',fontSize=7.3,leading=10.5,textColor=INK,wordWrap='CJK'),
    'tinyhead':ParagraphStyle('tinyhead',fontName='NanumSquare-Bold',fontSize=7.7,leading=11,textColor=colors.white,wordWrap='CJK'),
    'figcap':ParagraphStyle('figcap',fontName='NanumSquare',fontSize=8.2,leading=12,textColor=INK,alignment=TA_CENTER,spaceBefore=3,spaceAfter=9),
    'note':ParagraphStyle('note',fontName='NanumSquare',fontSize=8.6,leading=14,textColor=MUTED,spaceAfter=7,wordWrap='CJK'),
    'bullet':ParagraphStyle('bullet',fontName='NanumSquare',fontSize=9,leading=15,textColor=INK,leftIndent=13,firstLineIndent=-10,spaceAfter=4,wordWrap='CJK')
}
PAGE_W,PAGE_H=A4
LEFT=39;RIGHT=39;TOP=44;BOTTOM=42
CW=PAGE_W-LEFT-RIGHT
story=[]

def add(p,style='body'):
    # Supplementary gray editorial notes intentionally omitted in submitted version.
    if style == 'note':
        return
    story.append(Paragraph(str(p),STYLES[style]))

def head(n,title):
    add(f'{n}. {title}','h1')
    story.append(HRFlowable(width='100%',thickness=.65,color=LINE,spaceAfter=11))

def sub(s):add(s,'h2')
def bullet(s): add('• '+s,'bullet')
def fmt(v,n=4):return f'{v:.{n}f}'
def fc(exp,mod):
    return comp[(comp.experiment==exp)&(comp.model==mod)].iloc[0]

def tbl(headers,rows,widths=None,fs='tiny',pad=6):
    contents=[[Paragraph(str(v),STYLES['tinyhead']) for v in headers]]
    contents += [[Paragraph(str(v),STYLES[fs]) for v in row] for row in rows]
    t=Table(contents,colWidths=widths or [CW/len(headers)]*len(headers),hAlign='LEFT',repeatRows=1)
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),NAVY),('VALIGN',(0,0),(-1,-1),'MIDDLE'),
        ('LINEBELOW',(0,0),(-1,0),.8,NAVY),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F6F8FA')]),
        ('LINEBELOW',(0,1),(-1,-1),.3,LINE),('LEFTPADDING',(0,0),(-1,-1),pad),
        ('RIGHTPADDING',(0,0),(-1,-1),pad),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)
    ]))
    story.append(t)

def fig(name,caption=None,width=CW,height_cap=250):
    import PIL.Image
    path=OUT/name
    with PIL.Image.open(path) as img: iw,ih=img.size
    w=min(CW,width);h=min(w*ih/iw,height_cap)
    w=min(w,h*iw/ih)
    story.append(Image(str(path),width=w,height=h,hAlign='CENTER'))
    if caption:add(caption,'figcap')

def page():story.append(PageBreak())

def footer(canvas,doc):
    canvas.saveState()
    canvas.setStrokeColor(LINE);canvas.setLineWidth(.5)
    canvas.line(LEFT,31,PAGE_W-RIGHT,31)
    canvas.setFont('NanumSquare',8);canvas.setFillColor(INK)
    canvas.drawRightString(PAGE_W-RIGHT,18,str(doc.page))
    canvas.restoreState()

# COVER
story.append(Spacer(1,48))
add('BIG DATA ANALYTICS  /  FEATURE ENGINEERING','coverKicker')
add('Titanic 생존 예측<br/>특성 공학 파이프라인<br/>비교·분석 보고서','coverTitle')
story.append(Spacer(1,13))
add('EDA → 결측치 처리 → 범주형 인코딩 → 스케일링 → 파생 변수 → 특성 선택 → 분류 모델 평가','coverSub')
story.append(Spacer(1,35))
story.append(HRFlowable(width='100%',thickness=1.4,color=BLUE,spaceAfter=20))
tbl(['데이터','비교 실험','선정 기준','최종 테스트'],[
    ['891명 / 원본 12열','총 21개 모델·전략 조합','5-fold CV F1-score',f"Accuracy {DATA['test_metrics']['accuracy']*100:.2f}% / F1 {DATA['test_metrics']['f1']:.4f}"]
],widths=[110,134,128,CW-372],pad=7)
story.append(Spacer(1,23))
add('과제 유형  |  지도학습 이진 분류 / Kaggle Titanic','body')
add('학습·검증  |  Train 712명 (5-fold CV), 최종 Holdout Test 179명','body')
add('재현성  |  random_state = 42, scikit-learn Pipeline / GridSearchCV','body')
add('작성일  |  2026년 12월 3일','body')
add('학번 / 이름  |  2343538  조민형','body')
story.append(Spacer(1,14))
if GH:
    add(f'소스코드 GitHub 주소  |  {GH}','small')
else:
    add('소스코드 GitHub 주소  |  ______________________________','body')
add('※ 이 보고서는 제공된 CSV의 실제 분석 결과로 작성됨. GitHub 저장소는 아직 생성·연결되지 않았으므로 임의의 주소를 기재하지 않음.','note')
page()

# P2 dataset
head('1','과제 목표와 데이터셋 소개')
add('목표는 Titanic 승객의 생존 여부를 예측하면서 결측치 대체, 범주형 인코딩, 스케일링, 파생 변수 생성 및 변수 선택이 분류 성능에 미치는 영향을 비교하는 것이다. 모델·전략 비교는 학습 데이터 내 교차검증으로 수행하고, 최종 테스트 데이터는 모델 선택 후 1회 평가에만 사용하였다.')
sub('데이터셋 개요')
tbl(['항목','내용'],[
    ['공개 자료','Kaggle Titanic - Machine Learning from Disaster, train.csv 형식'],
    ['형태','891행 × 12열 / 실제 승객 기록 기반 공개 교육용 데이터'],
    ['타깃','Survived (0=사망, 1=생존)'],
    ['독립변수','나이·운임 등의 수치형 + 성별·객실 등급·승선항 등의 범주형'],
    ['분할','학습 712명(80%), 테스트 179명(20%), 클래스 비율 유지'],
    ['누수 방지','Pipeline 내부에서 결측 대체·스케일러·변수 선택을 학습 fold에만 적합']
],widths=[111,CW-111])
sub('컬럼 설명')
cols=[('PassengerId','승객 ID; 모델 제외'),('Survived','생존 여부; 정답'),('Pclass','객실 등급(1/2/3); 범주형'),
 ('Name','이름; Title 추출 후 제외'),('Sex','성별'),('Age','나이(세)'),('SibSp','동승 형제/배우자 수'),
 ('Parch','동승 부모/자녀 수'),('Ticket','승선권 번호; 모델 제외'),('Fare','운임'),
 ('Cabin','객실 번호; HasCabin 추출 후 제외'),('Embarked','승선항(C/Q/S)')]
rows=[[cols[i][0],cols[i][1],cols[i+1][0] if i+1<len(cols) else '',cols[i+1][1] if i+1<len(cols) else ''] for i in range(0,len(cols),2)]
tbl(['변수','의미','변수','의미'],rows,widths=[80,176,80,CW-336],pad=5)
sub('타깃 분포')
total=sum(int(v) for v in DATA['target_distribution'].values())
neg=int(DATA['target_distribution']['0']);pos=int(DATA['target_distribution']['1'])
add(f'사망 {neg}명({neg/total*100:.1f}%), 생존 {pos}명({pos/total*100:.1f}%). 완전히 균형적인 데이터는 아니나 극단적인 클래스 불균형 수준은 아니다. 따라서 정확도뿐 아니라 생존 클래스의 Precision, Recall, F1, ROC-AUC를 함께 평가하였다.','small')
page()

# P3 EDA
head('2','EDA: 결측치와 분포')
sub('결측치 비율')
fig('01_missingness.png','그림 1. 원본 데이터의 열별 결측치 비율',height_cap=192)
tbl(['변수','결측 개수','결측률','처리 전략'],[
    ['Age',str(DATA['missing']['Age']['count']),f"{DATA['missing']['Age']['percentage']:.2f}%",'Mean / Median / Most Frequent'],
    ['Cabin',str(DATA['missing']['Cabin']['count']),f"{DATA['missing']['Cabin']['percentage']:.2f}%",'원문 미사용; HasCabin(0/1) 생성'],
    ['Embarked',str(DATA['missing']['Embarked']['count']),f"{DATA['missing']['Embarked']['percentage']:.2f}%",'범주 최빈값 대체']
],widths=[72,81,75,CW-228])
sub('수치형 변수 분포')
fig('02_histogram.png','그림 2. Age와 Fare 히스토그램',height_cap=193)
add(f"Age는 결측이 {DATA['missing']['Age']['count']}건이며 분포가 연속적이다. Fare는 오른쪽 꼬리가 긴 비대칭 분포를 보이며, IQR 규칙(Q1−1.5×IQR 또는 Q3+1.5×IQR)에서 {DATA['outliers']['Fare']['outliers_iqr']}건({DATA['outliers']['Fare']['rate_pct']:.2f}%)의 이상치 후보가 확인된다. 이 값들을 오류라고 단정하거나 임의 제거하지 않고 유지하였다.",'small')
page()

# P4 EDA
head('2','EDA: 이상치·상관관계·타깃')
fig('03_boxplot.png','그림 3. 생존 여부별 Fare 박스플롯 및 이상치 후보',height_cap=210)
fig('04_heatmap.png','그림 4. 주요 수치형 변수의 Pearson 상관계수',height_cap=240)
add(f"Survived와의 Pearson 상관계수는 Pclass {DATA['correlation_target']['Pclass']:+.3f}, Fare {DATA['correlation_target']['Fare']:+.3f}이다. Pclass는 순서형 번호로 표현되어 있으므로 계수의 부호를 등급 숫자와의 관계로 해석해야 하며, 단순 상관관계가 인과관계를 뜻하지는 않는다.",'small')
page()

# P5 EDA+ FE
head('3','특성 공학 및 실험 설계')
fig('05_countplot.png','그림 5. 생존 분포(Countplot)와 성별 생존율(Barplot)',height_cap=180)
sub('필수 파생 변수 5개')
tbl(['파생 변수','생성 방법','기대 효과'],[
    ['FamilySize','SibSp + Parch + 1','동반 가족 규모 반영'],
    ['FarePerPerson','Fare / FamilySize','가족 수를 고려한 1인당 운임'],
    ['IsAlone','FamilySize == 1 이면 1','혼자 탑승 여부 반영'],
    ['HasCabin','Cabin 값이 기록되면 1','객실 기록 유무를 지표화'],
    ['Title','Name에서 Mr/Mrs/Miss/Master/Other 추출','이름 속 사회적 호칭 정보']
],widths=[102,214,CW-316],pad=5)
sub('전처리·모델 학습 원칙')
bullet('수치형: Mean / Median / Most Frequent 대체, Standard / MinMax / Robust 스케일링 비교.')
bullet('범주형: 최빈값 대체 후 One-Hot 또는 Ordinal 인코딩(특성에 대한 Label-style 숫자 변환).')
bullet('변수 선택: SelectKBest(ANOVA F-test), 변환 후 상위 8개 특성 선택.')
bullet('모델: Logistic Regression 및 Random Forest. 모든 전략에 동일한 5개 CV 분할 적용.')
add('기본 기준선(Base)은 수치형 원자료만 사용하고 별도 결측 대체·인코딩·스케일링·선택은 수행하지 않았다. Age의 결측값은 HistGradientBoostingClassifier의 내장 결측 처리 기능을 이용하므로 다른 두 모델과 직접적인 전처리 효과 비교로 해석하지 않는다.','note')
page()

# P6 required configurations
head('4','필수 조합별 성능 비교')
tbl(['실험','결측치 처리','인코딩','스케일링','변수 선택'],[
    ['Base','없음 (모델 내부 처리)','없음 (수치형만)','없음','없음'],
    ['Exp-1','Mean','One-Hot','Standard','X'],
    ['Exp-2','Median','Ordinal','MinMax','O (Top 8)'],
    ['Exp-3','Most Frequent','One-Hot','Robust','O (Top 8)'],
],widths=[59,140,94,91,CW-384],pad=5)
add('Exp-1/2/3은 모두 5개 파생 변수를 사용한다. Base는 다른 모델(HistGradientBoosting)이므로 기준선으로만 표시한다. 모든 결과는 테스트가 아닌 학습 712명의 동일한 5-fold CV 평균이다.','note')
sub('필수 조합 결과 — 분류 지표')
rows=[]
for exp,model in [('Base','HistGradientBoosting'),('Exp-1','LogisticRegression'),('Exp-1','RandomForest'),('Exp-2','LogisticRegression'),('Exp-2','RandomForest'),('Exp-3','LogisticRegression'),('Exp-3','RandomForest')]:
    z=fc(exp,model)
    modelname={'LogisticRegression':'Logistic','RandomForest':'RF','HistGradientBoosting':'HistGB'}[model]
    rows.append([exp,modelname,*[fmt(float(z['cv_'+c]),3) for c in ['accuracy','precision','recall','f1','roc_auc']]])
tbl(['실험','모델','Acc','Prec','Recall','F1','AUC'],rows,widths=[57,70,73,73,73,73,CW-419],pad=4)
fig('07_experiments.png','그림 6. 필수 Exp-1~3의 모델별 CV F1 비교',height_cap=215)
add('3개 필수 조합 중에서는 Exp-1이 양 모델에서 가장 높은 F1을 보였다. 그러나 여러 전처리 요소가 동시에 바뀌므로, 어떤 요소 때문인지 해석하려면 다음 페이지의 통제 실험이 필요하다.','small')
page()

# P7 controlled 20
head('5','통제 실험: 전체 성능 비교표')
add('Exp-1(Mean + One-Hot + Standard + 파생 변수 O + 변수 선택 X)을 기준으로 A- 실험에서는 한 요소만 변경했다. 모든 값은 5-fold CV 평균이며 Gap = Train F1 − CV F1이다.','small')
rows=[]
for exp in [v['experiment'] for v in [{'experiment':'Exp-1'},{'experiment':'Exp-2'},{'experiment':'Exp-3'}]]+['A-NoDerived','A-Ordinal','A-MinMax','A-Robust','A-Select8','A-Median','A-MostFreq']:
    for model in ['LogisticRegression','RandomForest']:
        z=fc(exp,model)
        rows.append([exp,'LR' if model=='LogisticRegression' else 'RF',
                     fmt(float(z.cv_accuracy),3),fmt(float(z.cv_f1),3),
                     fmt(float(z.cv_roc_auc),3),fmt(float(z.train_cv_gap),3)])
tbl(['실험','모델','CV Acc','CV F1','CV AUC','Gap'],rows,widths=[115,63,78,78,79,CW-413],pad=4)
story.append(Spacer(1,7))
add('최고 CV F1은 A-MinMax + Logistic Regression 0.7815였다. 개별 실험의 작은 차이는 분할 변동의 영향을 받을 수 있으므로 반복 검증 없이 일반적 우월성을 단정하지 않는다.','note')
page()

# P8 FE analyze
head('6','실험 해석: 전처리의 실제 효과')
LR='LogisticRegression';RF='RandomForest'
def v(exp,m):return float(fc(exp,m).cv_f1)
sub('6-1. 결측값 처리')
add(f"다른 조건을 동일하게 통제하면 LR의 F1은 Mean {v('Exp-1',LR):.4f}, Median {v('A-Median',LR):.4f}, Most Frequent {v('A-MostFreq',LR):.4f}이다. RF는 각각 {v('Exp-1',RF):.4f}, {v('A-Median',RF):.4f}, {v('A-MostFreq',RF):.4f}였다. 따라서 최빈값 대체가 모든 모델에서 항상 좋지는 않았다.")
sub('6-2. One-Hot Encoding이 항상 좋은가?')
add(f"LR에서 One-Hot은 {v('Exp-1',LR):.4f}, Ordinal은 {v('A-Ordinal',LR):.4f}로 차이가 관측되었다. RF에서는 One-Hot {v('Exp-1',RF):.4f}, Ordinal {v('A-Ordinal',RF):.4f}로 거의 같았다. Ordinal Encoding은 원래 순서가 없는 Sex/Embarked/Title에 임의의 숫자 순서를 만들 수 있으므로 특히 선형 모델에서 해석에 주의해야 한다.")
sub('6-3. 스케일링의 모델별 영향')
add(f"LR의 F1은 Standard {v('Exp-1',LR):.4f}, MinMax {v('A-MinMax',LR):.4f}, Robust {v('A-Robust',LR):.4f}였고, RF는 {v('Exp-1',RF):.4f}, {v('A-MinMax',RF):.4f}, {v('A-Robust',RF):.4f}로 차이가 작았다. 스케일링은 로지스틱 회귀처럼 크기에 민감한 모델에서 더 의미가 있을 수 있다.")
sub('6-4. 파생 변수 생성 효과')
add(f"원본 특성만 사용할 때와 대비한 F1 변화: LR {v('A-NoDerived',LR):.4f} → {v('Exp-1',LR):.4f} (차이 {v('Exp-1',LR)-v('A-NoDerived',LR):+.4f}), RF {v('A-NoDerived',RF):.4f} → {v('Exp-1',RF):.4f} (차이 {v('Exp-1',RF)-v('A-NoDerived',RF):+.4f}). 두 모델에서 파생 변수 생성 후 평균 F1이 개선되었다.")
sub('6-5. 변수 선택과 과적합')
add(f"상위 8개 선택 전후 F1은 LR {v('Exp-1',LR):.4f} → {v('A-Select8',LR):.4f}, RF {v('Exp-1',RF):.4f} → {v('A-Select8',RF):.4f}였다. Train–CV gap은 LR {float(fc('Exp-1',LR).train_cv_gap):.4f} → {float(fc('A-Select8',LR).train_cv_gap):.4f}, RF {float(fc('Exp-1',RF).train_cv_gap):.4f} → {float(fc('A-Select8',RF).train_cv_gap):.4f}로 감소했으나, 예측 F1도 떨어졌다. 이는 과적합 완화 가능성과 동시에 정보 손실·과소적합 가능성을 시사한다.")
page()

# P9 selection graph
head('7','특성 선택 및 중요도')
add('SelectKBest(ANOVA F-test)를 학습 Pipeline 안에 배치해 교차검증 fold마다 독립적으로 8개 특성을 선택했다. 아래 변수 목록은 Exp-1 전처리를 전체 학습 712명에 적합한 대표 예시이며, CV fold마다 선택 결과가 달라질 수 있다.','small')
sub('선정된 8개 변환 후 특성')
add(' · '.join(DATA['selected_features']),'body')
fig('06_feature_selection.png','그림 7. 상위 8개 선택 전후 두 모델의 CV F1',height_cap=243)
sub('사후 설명: 원본 변수의 Permutation Importance')
fig('09_importance.png','그림 8. 최종 모델에서 입력 원본 열을 섞었을 때의 F1 변화',height_cap=223)
add('Name의 중요도는 이름 문자열 자체가 아니라 그로부터 생성한 Title의 효과다. PassengerId 및 Ticket은 모델에 투입하지 않았으므로 중요도 0이다. Permutation Importance는 최종 테스트 세트를 사용한 사후 설명이며 학습이나 모델 선택에 활용하지 않았다.','small')
page()

# P10 final test
head('8','모델 선택 · GridSearchCV · 최종 평가')
add(f"학습 데이터의 5-fold CV F1 기준 최고 조합은 <b>{DATA['best_experiment']} + {DATA['best_model']}</b>였다. 이 파이프라인에서 모델 하이퍼파라미터를 GridSearchCV로 최적화했다. 최적 파라미터는 {DATA['tuned_params']}, 최적 CV F1은 {DATA['tuned_cv_f1']:.4f}다.")
tm=DATA['test_metrics']
tbl(['홀드아웃 평가','결과','홀드아웃 평가','결과'],[
    ['Accuracy',fmt(tm['accuracy'],4),'Precision',fmt(tm['precision'],4)],
    ['Recall',fmt(tm['recall'],4),'F1-score',fmt(tm['f1'],4)],
    ['ROC-AUC',fmt(tm['roc_auc'],4),'테스트 표본',f"{DATA['test_rows']}명"],
],widths=[133,100,144,CW-377])
fig('08_final_model.png','그림 9. 최종 테스트 혼동행렬 및 ROC 곡선',height_cap=250)
cm=DATA['test_confusion_matrix']
add(f"혼동행렬은 TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}다. 생존자 탐지율(Recall)은 {tm['recall']:.3f}이며, 생존 예측의 누락(FN) {cm[1][0]}건이 관찰된다.",'small')
add(f"항상 사망으로 예측하는 단순 기준선의 테스트 정확도는 {DATA['majority_accuracy']:.4f}다. 선정 모델의 정확도는 그보다 높지만, 이 수치는 하나의 홀드아웃 분할에서 측정한 결과이므로 일반화 성능을 보장하지 않는다.",'small')
page()

# P11 shap
head('9','SHAP 기반 설명 가능성 분석')
if (OUT/'10_shap_beeswarm.png').exists():
    add('선정된 로지스틱 회귀 모델에 SHAP LinearExplainer를 적용했다. 각 점은 하나의 테스트 표본이며, 가로축은 예측 로그 오즈(log-odds)에 대한 특성 기여도를 나타낸다. 오른쪽은 생존 방향, 왼쪽은 사망 방향으로의 기여다.','body')
    fig('10_shap_beeswarm.png','그림 10. 최종 모델 변환 특성의 SHAP 분포 (테스트 데이터 일부)',height_cap=345)
    add('이 분석은 예측 방향에 기여한 변수를 설명하는 것이며, 특성이 생존에 인과적으로 영향을 주었다는 증거는 아니다. SHAP는 전처리 이후 변환된 변수 기준, Permutation Importance는 원본 변수 기준이므로 중요도 순위가 반드시 일치하지 않는다.','small')
else:
    add('SHAP 이미지는 실행 환경에서 생성되지 않아 본 보고서에는 제외했다. Feature Importance와 Pipeline, GridSearchCV를 이용한 추가 분석은 포함되어 있다.','small')
sub('분석의 제약')
bullet('Titanic 공개 학습 데이터 891명만 사용하며 Kaggle test.csv의 정답 없는 데이터를 평가에 사용하지 않았다.')
bullet('5-fold CV와 홀드아웃 테스트 1회는 표본 분할에 민감할 수 있다. 반복 CV/외부 검증이 추가되면 신뢰도가 높아진다.')
bullet('ANOVA 기반 SelectKBest는 변수 간 상호작용을 직접 평가하지 못한다. 범주 인코딩 방식에 따른 중요도 해석에도 주의가 필요하다.')
bullet('결측치 유형(MAR·MCAR·MNAR)은 표면적인 결측 비율만으로 판정할 수 없으며, 결측 발생 원인 분석이 별도로 필요하다.')
page()

# P12 conclusion/repro
head('10','최종 결론 및 재현성')
sub('최종 결론')
add(f"실제 공개 Titanic 승객 데이터에서 21개의 모델·전처리 조합을 비교한 결과, 5-fold CV F1 기준 최적 전략은 <b>평균 결측 대체 + One-Hot Encoding + MinMaxScaler + 파생 변수 생성 + 변수 선택 없음 + Logistic Regression</b>이었다(CV F1={DATA['best_cv_f1']:.4f}). 최종 테스트 성능은 정확도 {tm['accuracy']*100:.2f}%, F1 {tm['f1']:.4f}, ROC-AUC {tm['roc_auc']:.4f}였다.")
add('전처리의 정답은 하나로 고정되지 않는다. One-Hot은 로지스틱 회귀에서 더 유리했으나 랜덤 포레스트에서는 Ordinal과 거의 동률이었다. 파생 변수는 두 모델의 CV F1을 개선했다. 상위 8개 특성 선택은 학습-검증 격차를 줄였지만 F1도 낮아졌으므로 반드시 성능을 향상시키는 방법은 아니었다.')
sub('코드 실행·재현 방법')
tbl(['항목','내용'],[
    ['코드 파일','Titanic_Feature_Engineering.ipynb / Titanic_Feature_Engineering.py'],
    ['데이터 파일','data/titanic.csv (891행, 12열)'],
    ['환경','Python, pandas, numpy, matplotlib, seaborn, scikit-learn, scipy, shap (선택)'],
    ['실행','노트북: 위에서 아래로 모두 실행 / 스크립트: python Titanic_Feature_Engineering.py'],
    ['결과 파일','outputs/experiment_comparison.csv, outputs/metrics.json 및 그래프 10종'],
    ['고정 시드','42 (데이터 분할, CV, RandomForest, 순열 중요도)']
],widths=[109,CW-109])
sub('데이터·코드 출처')
add('공식 Titanic 데이터 설명: https://www.kaggle.com/competitions/titanic/data','small')
add('실습용 데이터 CSV는 환경에 포함된 Titanic 공개 데이터 복사본이며, 과제 아카이브의 data/titanic.csv로 함께 제공하였다. 독립 실험 코드와 결과 수치는 본 과제에서 직접 생성하였다.','small')
if GH:
    add(f'제출용 소스코드 GitHub: {GH}','body')
else:
    add('제출용 소스코드 GitHub: ______________________________','body')
    add('중요: 사용자 GitHub 계정에 접근하거나 저장소를 생성하지 않았으므로, PDF의 GitHub 주소는 제출 전에 보완해야 한다.','note')


doc=SimpleDocTemplate(str(REPORT),pagesize=A4,leftMargin=LEFT,rightMargin=RIGHT,
                      topMargin=TOP,bottomMargin=BOTTOM,author='Feature Engineering Analysis',
                      title='Titanic Feature Engineering - EDA and Pipeline Comparison',
                      allowSplitting=1)
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(REPORT,REPORT.stat().st_size,'bytes')
