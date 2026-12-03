# %% [markdown]
# # Titanic 생존 예측: Feature Engineering 파이프라인 비교
# 실제 Titanic Kaggle train.csv 형식(891명, 12개 컬럼) 데이터 사용.
# 모든 실험에서 동일한 80:20 층화 분할을 사용하고, 학습 세트 안에서만 5-fold CV로 전략을 비교함.
# Source: https://www.kaggle.com/competitions/titanic/data
# 의존성: pandas, numpy, matplotlib, seaborn, scikit-learn, scipy, jupyter
# 재현: python Titanic_Feature_Engineering.py (데이터는 data/titanic.csv)

# %%
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, RocCurveDisplay, ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance

SEED = 42
ROOT = Path.cwd()
DATA = ROOT / 'data' / 'titanic.csv'
OUT = ROOT / 'outputs'
OUT.mkdir(parents=True, exist_ok=True)
FONT = '/usr/share/fonts/truetype/nanum/NanumSquareR.ttf'
if Path(FONT).exists():
    from matplotlib import font_manager
    font_manager.fontManager.addfont(FONT)
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 190, 'axes.unicode_minus': False, 'font.size': 10})
sns.set_style('whitegrid')
# set_style does not remove requested font family
if Path(FONT).exists():
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=FONT).get_name()
print('실험 시작 | random_state =', SEED, '| 원본 데이터:', DATA)

# %% [markdown]
# ## STEP 01. 데이터 준비
# 타깃 Survived: 사망 0 / 생존 1. PassengerId와 Ticket은 식별/고유번호이므로 예측 특성에서 제외함.
# Name은 오직 Title을 추출하는 데에만 이용하고 원문 자체는 모델에 넣지 않음.
# Cabin은 결측률이 높아 원문을 학습하지 않고 HasCabin 지표만 파생함.

# %%
df = pd.read_csv(DATA)
assert df.shape == (891, 12), f'예상하지 못한 데이터 크기: {df.shape}'
assert df['Survived'].notna().all()
assert df['PassengerId'].is_unique
COLUMN_DESCRIPTIONS = {
    'PassengerId': '승객 고유번호 (학습 제외)',
    'Survived': '생존 여부 (타깃: 0 사망 / 1 생존)',
    'Pclass': '객실 등급 (1/2/3등급; 범주형으로 처리)',
    'Name': '승객 이름 (Title 파생에만 사용)',
    'Sex': '성별', 'Age': '나이 (세)',
    'SibSp': '동승 형제자매·배우자 수', 'Parch': '동승 부모·자녀 수',
    'Ticket': '승선권 번호 (학습 제외)', 'Fare': '운임',
    'Cabin': '객실 번호 (HasCabin 파생에만 사용)', 'Embarked': '승선항 (C/Q/S)'
}
print('데이터 shape:', df.shape)
print('타깃 비율:\n', (df['Survived'].value_counts(normalize=True) * 100).round(2))
print('컬럼 설명:')
display(pd.DataFrame([{'컬럼': k, '설명': v} for k, v in COLUMN_DESCRIPTIONS.items()]))
print('기초 행 5개:')
display(df.head())

# %% [markdown]
# ## STEP 02. EDA (원본 데이터 기준)
# 결측 비율, 이상치(IQR), 히스토그램, 박스플롯, 상관계수 히트맵, 생존 분포와 그룹별 생존율을 확인.
# EDA는 기술통계와 원본 분포를 확인하기 위해 수행; 예측 파이프라인의 결측 대체·인코딩·스케일링은 CV 훈련 fold 내에서만 학습.

# %%
missing = pd.DataFrame({'결측 개수': df.isna().sum(), '결측률(%)': df.isna().mean() * 100})
missing = missing.sort_values('결측률(%)', ascending=False)
print('결측치 분석:')
display(missing.round(2))
fig, ax = plt.subplots(figsize=(9, 3.4))
sns.barplot(x=missing.index, y=missing['결측률(%)'], ax=ax, color='#3B6F9B')
ax.set(title='원본 변수별 결측률', xlabel='변수', ylabel='결측률 (%)', ylim=(0, 85))
for i, value in enumerate(missing['결측률(%)']):
    if value > 0: ax.text(i, value + 1, f'{value:.1f}%', ha='center', fontsize=9)
fig.tight_layout(); fig.savefig(OUT/'01_missingness.png'); plt.close(fig)

outliers = {}
for col in ['Age','Fare','SibSp','Parch']:
    series = df[col].dropna()
    q1, q3 = series.quantile([0.25, 0.75]); iqr = q3-q1
    mask = (series < q1-1.5*iqr) | (series > q3+1.5*iqr)
    outliers[col] = {'outliers_iqr': int(mask.sum()), 'rate_pct': round(100*mask.mean(), 2),
                     'min': round(float(series.min()), 3), 'max': round(float(series.max()), 3)}
print('IQR 기준 이상치 탐색:')
display(pd.DataFrame(outliers).T)
fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.5))
sns.histplot(df['Age'].dropna(), bins=22, ax=axes[0], color='#3B6F9B')
axes[0].set(title='Age 분포', xlabel='나이 (세)')
sns.histplot(df['Fare'].dropna(), bins=32, ax=axes[1], color='#C08C4A')
axes[1].set(title='Fare 분포', xlabel='운임')
fig.tight_layout(); fig.savefig(OUT/'02_histogram.png'); plt.close(fig)
fig, ax = plt.subplots(figsize=(7.6, 3.5))
sns.boxplot(data=df, x='Survived', y='Fare', ax=ax, color='#78A5CA', showfliers=True)
ax.set(title='생존 여부별 운임 분포와 이상치', xlabel='생존 여부 (0 사망 / 1 생존)', ylabel='Fare')
fig.tight_layout(); fig.savefig(OUT/'03_boxplot.png'); plt.close(fig)
fig, ax = plt.subplots(figsize=(8.3, 4.6))
heat_cols = ['Survived','Pclass','Age','SibSp','Parch','Fare']
sns.heatmap(df[heat_cols].corr(), annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            vmin=-1,vmax=1, linewidths=.4, ax=ax)
ax.set_title('수치형 변수 상관계수 히트맵 (Pearson)')
fig.tight_layout(); fig.savefig(OUT/'04_heatmap.png'); plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.65))
sns.countplot(data=df,x='Survived',ax=axes[0],color='#4577A2')
axes[0].set(title='생존/사망 인원',xlabel='생존 여부', ylabel='인원')
sex_rate = df.groupby('Sex')['Survived'].mean().sort_values(ascending=False)*100
sns.barplot(x=sex_rate.index,y=sex_rate.values,ax=axes[1],color='#C08C4A')
axes[1].set(title='성별 생존율',xlabel='성별',ylabel='생존율 (%)',ylim=(0,100))
for i,v in enumerate(sex_rate.values): axes[1].text(i,v+2,f'{v:.1f}%',ha='center')
fig.tight_layout();fig.savefig(OUT/'05_countplot.png');plt.close(fig)

# %% [markdown]
# ## STEP 03. 특성 공학 + 전처리 파이프라인
# 파생 변수: FamilySize = SibSp+Parch+1, FarePerPerson = Fare/FamilySize,
# IsAlone = 1(FamilySize==1), HasCabin = Cabin 기재 여부, Title = Name의 호칭.
# 결측값: Mean / Median / Most Frequent. 범주형 결측값은 항상 Most Frequent로 처리.
# 인코딩: One-Hot / Ordinal(범주를 정수로 변환하는 label-style 대응).
# 스케일링: Standard / MinMax / Robust. Feature Selection: SelectKBest(f_classif) 상위 8개.

# %%
RAW_NUM = ['Age','SibSp','Parch','Fare']
RAW_CAT = ['Pclass','Sex','Embarked']
DERIVED_NUM = ['FamilySize','FarePerPerson','IsAlone','HasCabin']
DERIVED_CAT = ['Title']

class TitanicFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, derived=True): self.derived = derived
    def fit(self, X, y=None): return self
    def transform(self, X):
        x = X.copy()
        x['Pclass'] = x['Pclass'].astype(str)
        if self.derived:
            x['FamilySize'] = x['SibSp'] + x['Parch'] + 1
            x['FarePerPerson'] = x['Fare'] / x['FamilySize'].clip(lower=1)
            x['IsAlone'] = (x['FamilySize']==1).astype(int)
            x['HasCabin'] = x['Cabin'].notna().astype(int)
            titles = x['Name'].str.extract(r',\s*([^.]*)\.',expand=False).fillna('Other').str.strip()
            x['Title'] = titles.where(titles.isin(['Mr','Mrs','Miss','Master']), 'Other')
        nums = RAW_NUM + (DERIVED_NUM if self.derived else [])
        cats = RAW_CAT + (DERIVED_CAT if self.derived else [])
        return x[nums+cats].copy()

def build_pipeline(derived, missing, encoding, scaler, selection, model):
    nums = RAW_NUM + (DERIVED_NUM if derived else [])
    cats = RAW_CAT + (DERIVED_CAT if derived else [])
    numeric_steps = [('imputer',SimpleImputer(strategy=missing))]
    if scaler == 'Standard': numeric_steps.append(('scaler',StandardScaler()))
    elif scaler == 'MinMax': numeric_steps.append(('scaler',MinMaxScaler()))
    elif scaler == 'Robust': numeric_steps.append(('scaler',RobustScaler()))
    categorical_steps = [('imputer',SimpleImputer(strategy='most_frequent'))]
    if encoding == 'One-Hot':
        categorical_steps.append(('encoder',OneHotEncoder(handle_unknown='ignore',sparse_output=False)))
    elif encoding == 'Ordinal':
        categorical_steps.append(('encoder',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1)))
    else: raise ValueError('지원하지 않는 인코딩')
    prep = ColumnTransformer([('num',Pipeline(numeric_steps),nums),('cat',Pipeline(categorical_steps),cats)],
                             remainder='drop',verbose_feature_names_out=False)
    steps = [('features',TitanicFeatures(derived=derived)),('prep',prep)]
    if selection: steps.append(('select',SelectKBest(score_func=f_classif,k=8)))
    steps.append(('model',model))
    return Pipeline(steps)

X=df.drop(columns=['Survived'])
y=df['Survived'].astype(int)
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.20,random_state=SEED,stratify=y)
cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
print('학습 데이터:', X_train.shape, '최종 테스트 데이터:', X_test.shape)
print('파생 변수 예시:')
display(TitanicFeatures(derived=True).transform(X_train).head(3))

# %% [markdown]
# ## STEP 04-05. 두 모델, 전처리 전략, 변수 선택 비교 (학습 데이터 5-fold CV)
# 공정한 비교를 위해 모든 실험은 동일한 CV fold와 기본 모델 하이퍼파라미터를 사용.
# Base: '없음/없음/없음/없음'은 직접 입력 가능한 수치 변수만 사용하며,
# 나이 결측을 **모델이 내부에서 처리**하는 HistGradientBoostingClassifier의 순정 기준선.
# 즉 Base와 두 주력 모델은 알고리즘이 다르므로 Base와의 차이를 전처리 효과로 해석하지 않음.
# Exp-1~3 및 통제 실험은 LogisticRegression / RandomForest 2개 모델에서 각각 수행.

# %%
configurations = [
    {'experiment':'Exp-1','derived':True,'missing':'mean','encoding':'One-Hot','scaler':'Standard','selection':False},
    {'experiment':'Exp-2','derived':True,'missing':'median','encoding':'Ordinal','scaler':'MinMax','selection':True},
    {'experiment':'Exp-3','derived':True,'missing':'most_frequent','encoding':'One-Hot','scaler':'Robust','selection':True},
    {'experiment':'A-NoDerived','derived':False,'missing':'mean','encoding':'One-Hot','scaler':'Standard','selection':False},
    {'experiment':'A-Ordinal','derived':True,'missing':'mean','encoding':'Ordinal','scaler':'Standard','selection':False},
    {'experiment':'A-MinMax','derived':True,'missing':'mean','encoding':'One-Hot','scaler':'MinMax','selection':False},
    {'experiment':'A-Robust','derived':True,'missing':'mean','encoding':'One-Hot','scaler':'Robust','selection':False},
    {'experiment':'A-Select8','derived':True,'missing':'mean','encoding':'One-Hot','scaler':'Standard','selection':True},
    {'experiment':'A-Median','derived':True,'missing':'median','encoding':'One-Hot','scaler':'Standard','selection':False},
    {'experiment':'A-MostFreq','derived':True,'missing':'most_frequent','encoding':'One-Hot','scaler':'Standard','selection':False},
]
models = {
    'LogisticRegression': LogisticRegression(max_iter=1600,C=1.0,solver='liblinear',random_state=SEED),
    'RandomForest': RandomForestClassifier(n_estimators=100,min_samples_leaf=2,random_state=SEED,n_jobs=1)
}
scorings = {'accuracy':'accuracy','precision':'precision','recall':'recall','f1':'f1','roc_auc':'roc_auc'}
records = []

# Base: 결측 허용 모델 + 수치형 입력만 사용; 결측 처리/인코딩/스케일링/변수선택 없음
baseline = HistGradientBoostingClassifier(max_iter=130,l2_regularization=1.0,random_state=SEED)
base_cols = ['Pclass','Age','SibSp','Parch','Fare']
base_scores = cross_validate(baseline,X_train[base_cols],y_train,cv=cv,scoring=scorings,
                             return_train_score=True,n_jobs=1)
records.append({'experiment':'Base','model':'HistGradientBoosting','derived':False,
                'missing':'None (native)','encoding':'None (numeric)','scaler':'None','selection':False,
                **{f'cv_{m}':np.mean(base_scores['test_'+m]) for m in scorings},
                'train_f1':np.mean(base_scores['train_f1']),
                'cv_f1_std':np.std(base_scores['test_f1'])})

for config in configurations:
    for name, algo in models.items():
        pipe = build_pipeline(**{k:config[k] for k in ['derived','missing','encoding','scaler','selection']},model=clone(algo))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Features .* are constant')
            warnings.filterwarnings('ignore',message='invalid value encountered')
            scores = cross_validate(pipe,X_train,y_train,cv=cv,scoring=scorings,
                                    return_train_score=True,n_jobs=1,error_score='raise')
        records.append({'experiment':config['experiment'],'model':name,
                        'derived':config['derived'],'missing':config['missing'],
                        'encoding':config['encoding'],'scaler':config['scaler'],
                        'selection':config['selection'],
                        **{f'cv_{m}':float(np.mean(scores['test_'+m])) for m in scorings},
                        'train_f1':float(np.mean(scores['train_f1'])),
                        'cv_f1_std':float(np.std(scores['test_f1']))})
        print(f'{config["experiment"]:<13} {name:<20} CV F1={np.mean(scores["test_f1"]):.4f}',flush=True)
comparison=pd.DataFrame(records)
comparison['train_cv_gap']=comparison['train_f1']-comparison['cv_f1']
comparison.to_csv(OUT/'experiment_comparison.csv',index=False,encoding='utf-8-sig')
print('총 비교:',len(comparison),'모델-전략 조합')
display(comparison[['experiment','model','cv_accuracy','cv_precision','cv_recall','cv_f1','cv_roc_auc','train_cv_gap']].round(4))

# %% [markdown]
# ## STEP 04. 중요도 상위 8개 선정 및 제거 전후 성능
# SelectKBest(f_classif)는 **학습 fold 내에서만** 선택되도록 Pipeline에 배치함.
# 선택된 컬럼 이름은 CV 결과에서 선택된 조합 중 Exp-1+SelectKBest 대표 사례로 출력.

# %%
select_demo=build_pipeline(True,'mean','One-Hot','Standard',True,clone(models['LogisticRegression']))
with warnings.catch_warnings():
    warnings.filterwarnings('ignore',message='Features .* are constant')
    select_demo.fit(X_train,y_train)
all_features=select_demo.named_steps['prep'].get_feature_names_out()
mask=select_demo.named_steps['select'].get_support()
selected_features=list(all_features[mask])
print('선정된 상위 8개 변수(Exp-1 기준 SelectKBest):')
print(selected_features)

fig, axes = plt.subplots(1,2,figsize=(11.3,3.7))
for j, name in enumerate(models):
    sub=comparison[(comparison.model==name) & (comparison.experiment.isin(['Exp-1','A-Select8']))]
    sub=sub.set_index('experiment').loc[['Exp-1','A-Select8']]
    axes[j].bar(['선택 전','상위 8개만'],sub['cv_f1'],color=['#3F7097','#C18F54'])
    for i,val in enumerate(sub['cv_f1']):axes[j].text(i,val+.005,f'{val:.3f}',ha='center',fontsize=10)
    axes[j].set_ylim(0,1.03);axes[j].set(title=f'{name} | 선택 전후 5-fold F1',ylabel='CV F1')
fig.tight_layout();fig.savefig(OUT/'06_feature_selection.png');plt.close(fig)

# %% [markdown]
# ## 모델별 전처리 비교와 통제 실험
# Exp-1,2,3은 전체 전략의 비교. A- 접두어는 Exp-1에서 **단 하나의 요소만 교체**한 실험.
# 특히 One-Hot과 Ordinal, Standard/MinMax/Robust, 파생변수 유무, 변수선택 전후를 동일한 fold에서 비교.

# %%
primary_order=['Exp-1','Exp-2','Exp-3']
fig, ax = plt.subplots(figsize=(10,4.4))
sub=comparison[comparison.experiment.isin(primary_order)&comparison.model.isin(models)]
pivot=sub.pivot(index='experiment',columns='model',values='cv_f1').loc[primary_order]
pivot.plot.bar(ax=ax,color=['#4A77A1','#BF8A52'],width=.72)
ax.set(title='필수 3개 전처리 조합: 모델별 5-fold F1',ylabel='CV F1',xlabel='전처리 실험',ylim=(0,1))
ax.tick_params(axis='x',labelrotation=0)
ax.legend(title='모델');ax.grid(axis='y',alpha=.25)
fig.tight_layout();fig.savefig(OUT/'07_experiments.png');plt.close(fig)

# %% [markdown]
# ## GridSearchCV + 최종 홀드아웃 평가
# 5-fold CV F1 기준으로 20개의 주력 모델-전략 중 1개를 선택.
# 선택된 학습 파이프라인의 **모델 하이퍼파라미터만** GridSearchCV로 튜닝하고,
# 학습 세트와 분리해 둔 20% 테스트 세트는 최종 1회 평가에만 사용.

# %%
candidates=comparison[comparison.model.isin(models)]
best_row=candidates.sort_values(['cv_f1','cv_roc_auc'],ascending=False).iloc[0]
best_cfg=next(v for v in configurations if v['experiment']==best_row['experiment'])
best_pipe=build_pipeline(**{k:best_cfg[k] for k in ['derived','missing','encoding','scaler','selection']},
                         model=clone(models[best_row['model']]))
if best_row['model']=='LogisticRegression':
    grid={'model__C':[0.3,1.0,3.0]}
else:
    grid={'model__n_estimators':[100,160],'model__min_samples_leaf':[1,2,4]}
search=GridSearchCV(best_pipe,grid,scoring='f1',cv=cv,refit=True,n_jobs=1,return_train_score=True)
with warnings.catch_warnings():
    warnings.filterwarnings('ignore',message='Features .* are constant')
    search.fit(X_train,y_train)
final_model=search.best_estimator_
final_pred=final_model.predict(X_test)
final_prob=final_model.predict_proba(X_test)[:,1]
metrics={'accuracy':float(accuracy_score(y_test,final_pred)),
         'precision':float(precision_score(y_test,final_pred,zero_division=0)),
         'recall':float(recall_score(y_test,final_pred,zero_division=0)),
         'f1':float(f1_score(y_test,final_pred,zero_division=0)),
         'roc_auc':float(roc_auc_score(y_test,final_prob))}
# 타깃 분포만으로 예측하는 오염되지 않은 단순 비교 기준 (항상 사망 예측)
majority_prediction=np.zeros(len(y_test),dtype=int)
majority_acc=float(accuracy_score(y_test,majority_prediction))
print('학습 CV에서 선정된 전략:',best_row['experiment'],'+',best_row['model'])
print('튜닝 최적 파라미터:',search.best_params_)
print('GridSearchCV Best CV F1:',round(search.best_score_,4))
print('최종 홀드아웃 테스트 성능:',{k:round(v,4) for k,v in metrics.items()})
print('다수 클래스 단순 예측 정확도:',round(majority_acc,4))

fig,axes=plt.subplots(1,2,figsize=(10.4,4.3))
ConfusionMatrixDisplay(confusion_matrix(y_test,final_pred),display_labels=['사망','생존']).plot(ax=axes[0],cmap='Blues',colorbar=False)
axes[0].set_title('최종 홀드아웃 혼동행렬')
RocCurveDisplay.from_predictions(y_test,final_prob,ax=axes[1],name='선택 모델')
axes[1].plot([0,1],[0,1],ls='--',color='gray',lw=1)
axes[1].set_title('최종 홀드아웃 ROC 곡선')
fig.tight_layout();fig.savefig(OUT/'08_final_model.png');plt.close(fig)

# %% [markdown]
# ## 설명 가능성 분석: Permutation Importance
# 파이프라인 전체를 사용해 **입력 원본 변수 단위** 순열 중요도를 측정.
# 최종 테스트 성능에 대한 사후 설명용으로만 사용하고, 모델 선택에는 사용하지 않음.

# %%
perm = permutation_importance(final_model,X_test,y_test,n_repeats=12,random_state=SEED,
                              scoring='f1',n_jobs=1)
imp=pd.DataFrame({'원본 특성':X_test.columns,'중요도':perm.importances_mean,
                  '표준편차':perm.importances_std}).sort_values('중요도',ascending=False)
imp.to_csv(OUT/'permutation_importance.csv',index=False,encoding='utf-8-sig')
print('최종 모델 원본 변수 순열 중요도:')
display(imp.round(4))
fig,ax=plt.subplots(figsize=(9,4.6))
top=imp.head(10).sort_values('중요도')
ax.barh(top['원본 특성'],top['중요도'],xerr=top['표준편차'],color='#4D7C9E',alpha=.9)
ax.axvline(0,color='black',lw=.8)
ax.set(xlabel='F1 감소량(순열 전후)',title='최종 모델 특성 중요도 (Permutation Importance)')
fig.tight_layout();fig.savefig(OUT/'09_importance.png');plt.close(fig)

# %% [markdown]
# ## 결과 저장 및 재현성
# 결과 해석 시, 모든 점수는 공개 학습 데이터의 무작위 분할에 따른 추정치이며,
# 변수 선택이 과적합을 **항상** 줄인다고 단정하지 않음. 특히 변수 선택 효과는 모델마다 다를 수 있음.
# GridSearchCV도 단일 분할 5-fold CV의 최고값을 선택하므로 과도한 모델 탐색 편향이 있을 수 있음.

# %%
metrics_out={
    'seed':SEED,'dataset_shape':list(df.shape),
    'train_rows':len(X_train),'test_rows':len(X_test),
    'target_distribution':df['Survived'].value_counts().sort_index().to_dict(),
    'missing':{col:{'count':int(df[col].isna().sum()),'percentage':float(df[col].isna().mean()*100)} for col in df.columns},
    'outliers':outliers,
    'correlation_target':{col:float(df[heat_cols].corr().loc['Survived',col]) for col in heat_cols if col!='Survived'},
    'sex_survival_rate':{k:float(v) for k,v in df.groupby('Sex')['Survived'].mean().items()},
    'selected_features':selected_features,
    'comparison':json.loads(comparison.to_json(orient='records')),
    'best_experiment':str(best_row['experiment']),
    'best_model':str(best_row['model']),
    'best_cv_f1':float(best_row['cv_f1']),
    'tuned_cv_f1':float(search.best_score_),
    'tuned_params':search.best_params_,
    'test_metrics':metrics,
    'majority_accuracy':majority_acc,
    'test_confusion_matrix':confusion_matrix(y_test,final_pred).tolist(),
    'importance':json.loads(imp.to_json(orient='records')),
    'versions':{'pandas':pd.__version__, 'numpy':np.__version__}
}
with (OUT/'metrics.json').open('w',encoding='utf-8') as f:
    json.dump(metrics_out,f,ensure_ascii=False,indent=2)
print('산출물 폴더:',OUT)
print('산출물:',', '.join(sorted(p.name for p in OUT.iterdir())))
print('연구 설계 주의: Titanic 전체 891개 공개 정답 행에서 80:20 홀드아웃 및 CV 사용. Kaggle 공식 test.csv는 정답이 없으므로 성능 평가에 사용하지 않았음.')

# %% [markdown]
# ## 선택 가산점: SHAP 설명 가능성 시각화
# Logistic Regression이 최종 선정되면 변환 후 특성의 계수 기여도를 SHAP으로 해석.
# SHAP이 설치되어 있지 않아도 필수 과제 분석은 그대로 완료되도록 예외 처리.

# %%
try:
    import shap
    preprocess=final_model.named_steps['prep']
    train_pre=preprocess.transform(final_model.named_steps['features'].transform(X_train))
    test_pre=preprocess.transform(final_model.named_steps['features'].transform(X_test))
    feature_names=preprocess.get_feature_names_out()
    if 'select' in final_model.named_steps:
        select_mask=final_model.named_steps['select'].get_support()
        train_pre=train_pre[:,select_mask]
        test_pre=test_pre[:,select_mask]
        feature_names=feature_names[select_mask]
    if isinstance(final_model.named_steps['model'],LogisticRegression):
        bg=train_pre[:120]
        explainer=shap.LinearExplainer(final_model.named_steps['model'],bg,
                                      feature_names=list(feature_names))
        explanation=explainer(test_pre[:120])
        shap.plots.beeswarm(explanation,max_display=12,show=False)
        plt.gcf().set_size_inches(10,5.7)
        plt.tight_layout()
        plt.savefig(OUT/'10_shap_beeswarm.png',dpi=190,bbox_inches='tight')
        plt.close('all')
        print('SHAP 분석 완료: outputs/10_shap_beeswarm.png')
    else:
        print('선정 모델은 LR이 아니므로 SHAP LinearExplainer는 생략')
except Exception as ex:
    print('SHAP 선택 가산점 섹션을 생략:',str(ex)[:150])

# %% [markdown]
# ## 생성 그래프 전체 보기
# 아래 이미지는 모두 동일 노트북을 실행하며 생성된 실제 분석 결과.

# %%
from IPython.display import Image as NotebookImage
for title, fn in [
    ('결측치 비율','01_missingness.png'), ('히스토그램','02_histogram.png'),
    ('박스플롯','03_boxplot.png'), ('상관계수 히트맵','04_heatmap.png'),
    ('타깃 분포와 성별 생존율','05_countplot.png'),
    ('변수 선택 전후 비교','06_feature_selection.png'),
    ('전처리 조합 비교','07_experiments.png'),
    ('혼동행렬과 ROC','08_final_model.png'),
    ('변수 중요도','09_importance.png'),
    ('SHAP','10_shap_beeswarm.png')]:
    path=OUT/fn
    if path.exists():
        print('\n###',title)
        display(NotebookImage(filename=str(path),width=780))
