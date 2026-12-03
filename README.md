# Titanic Feature Engineering - 제출 패키지

## 과제 개요
- 실제 공개 Titanic `train.csv` 형식 데이터 891행 × 12열, 생존 예측 이진 분류.
- EDA: 결측 비율, 이상치(IQR), 히스토그램, 박스플롯, 상관관계 히트맵, 생존 분포/성별 생존율.
- 전처리 3×2×3 계열 비교 및 파생 변수 5개, SelectKBest 상위 8개 선정 전후 비교.
- Logistic Regression / Random Forest, Pipeline / 5-fold CV / GridSearchCV, SHAP 설명 분석.
- 21개 모델·전략 조합 비교(수치형 입력 전용 native-missing Base 1개 포함).

## 파일
- `Titanic_특성공학_분석보고서.pdf`: PDF 최종 제출 보고서 (12쪽).
- `Titanic_Feature_Engineering.ipynb`: **실행 결과와 그래프가 저장된** Jupyter Notebook.
- `Titanic_Feature_Engineering.py`: 노트북과 동일한 실험의 재현 스크립트.
- `data/titanic.csv`: 공개 Titanic 891행·12열 CSV.
- `outputs/`: 실험 수치 CSV, JSON, EDA/비교/SHAP 차트 총 10종.
- `build_report.py`: PDF를 다시 만드는 재현 코드.
- `requirements.txt`: 재현 환경 패키지 목록.

## 실행
프로젝트 폴더를 작업 디렉터리로 사용합니다.

```bash
pip install -r requirements.txt
python Titanic_Feature_Engineering.py
```

또는 Jupyter에서 `Titanic_Feature_Engineering.ipynb`를 열어 위에서 아래로 모두 실행합니다. `data/titanic.csv` 경로를 유지하세요. 모든 실험은 `random_state=42`를 사용합니다.

## 제출 전 반드시 확인
1. PDF 표지의 **작성자·학번**을 입력해야 합니다(현재 빈칸).
2. 수업 지시대로 **소스코드를 본인 GitHub 저장소에 업로드**하고 실제 URL을 PDF에 추가해야 합니다. 임의의 GitHub URL을 만들지 않았습니다.
3. 재생성하려면 NanumSquare 글꼴이 있는 환경에서 다음과 같이 실행할 수 있습니다.

```bash
GITHUB_URL='https://github.com/<your-user>/<your-repo>' python build_report.py
```

실제 저장소가 없다면 PDF에는 'GitHub 주소 삽입 필요'가 명시되어 있습니다. 보고서의 학번/이름은 직접 수정하거나, `build_report.py`의 표지 문장을 수정해서 재생성하세요.

## 데이터 출처 및 모델 유효성
- Kaggle Titanic - Machine Learning from Disaster: https://www.kaggle.com/competitions/titanic/data
- 이 패키지의 CSV는 실행 환경의 Gradio 예제 데이터에 포함된 Titanic `train.csv` 형식 공개 파일을 복사한 것입니다. `Age` 177 / `Cabin` 687 / `Embarked` 2건 결측이 원본에서 확인됩니다.
- Kaggle의 라벨 없는 `test.csv`가 아닌, 891행 공개 학습 데이터에서 stratified 80:20 분할 및 학습 5-fold CV를 사용했습니다.
- CV로 모델을 선정하고 최종 홀드아웃을 1회 평가했습니다. 분할 및 모델별 변동으로 결과는 환경/버전에 따라 달라질 수 있습니다.
- `Base`는 결측·범주형 전처리가 없는 수치 입력만 비교하기 위한 HistGradientBoostingClassifier 기준선이며, 핵심 비교 모델인 Logistic Regression/Random Forest와 알고리즘이 다르므로 전처리 성능 효과를 Base와 단순 차감하지 않습니다.
