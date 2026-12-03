# 스트리밍 알고리즘 2종 구현 및 정확도·메모리 트레이드오프 분석

- 학번: 2343538
- 이름: 조민형
- 데이터: MovieLens 1M (`ratings.dat`, 1,000,209 records)
- 구현: Bloom Filter, Count-Min Sketch

## 실행 방법

1. GroupLens 공식 페이지에서 MovieLens 1M을 다운로드합니다.
   https://files.grouplens.org/datasets/movielens/ml-1m.zip
2. 압축을 풀어 `data/ml-1m/ratings.dat` 경로에 둡니다.
3. Python 3.9 이상에서 실행합니다.

```bash
python streaming_algorithms.py --ratings data/ml-1m/ratings.dat --output outputs
```

추가 패키지 없이 Python 표준 라이브러리로 구현했습니다.

## 구현 요약

- Bloom Filter: `(UserID, MovieID)` 쌍의 존재 여부를 근사 판정합니다.
- Count-Min Sketch: `MovieID`별 평점 기록 수를 근사 추정합니다.
- Ground Truth는 별도 평가 패스로 정확한 set/Counter를 생성합니다.
- 각 알고리즘의 실제 업데이트 패스는 파일을 한 줄씩 읽어 전체 파일을 메모리에 올리지 않습니다.
- Ground Truth의 메모리는 스트리밍 자료구조 메모리 측정에서 제외합니다.

## 참고
MovieLens 데이터는 GroupLens Research에서 제공하며, 원본 데이터의 재배포는 라이선스 조건을 확인해야 합니다.
