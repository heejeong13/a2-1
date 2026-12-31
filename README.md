# AI가 어떻게 학습하는지 수학으로 직접 풀어보기

NumPy로 행렬 변환, 수치 미분, 2층 신경망의 순전파·역전파, 경사하강법을 계산한다. Matplotlib으로 계산 결과를 시각화하고, Jupyter 노트북에서 최대우도추정과 손실 함수의 관계를 유도한다.

## 실행 방법

저장소 루트에서 Python 3.8 이상으로 실행한다. 난수가 쓰이는 실험의 시드는 42다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
MPLBACKEND=Agg python src/linear_algebra.py
MPLBACKEND=Agg python src/calculus.py
MPLBACKEND=Agg python src/optimizer.py
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

`jupyter notebook`으로 노트북을 열어 셀 단위로 실행할 수도 있다. 생성된 그림은 `outputs/`에 저장된다.

## 필수 과제 결과

| 항목 | 결과 |
|---|---|
| [행렬 변환과 SVD](src/linear_algebra.py) | 세 변환의 면적비가 모두 $|\det A|=1$과 일치했다. Power Iteration은 29회에 수렴해 지배 고유값 $4.61803399$를 구했다. |
| [수치 미분과 Gradient](src/calculus.py) | 중심차분법으로 $f'(3)=6$을 허용 오차 $10^{-4}$ 안에서 검증했다. Gradient와 등고선 접선의 내적은 0이다. |
| [역전파 유도](notebooks/backprop_derivation.ipynb) | 2→2→1 신경망의 순전파와 BCE 역전파를 shape과 함께 유도했다. 모든 손계산 체크포인트가 NumPy 계산과 소수점 네 자리까지 일치했다. |
| [최적화](src/optimizer.py) | 초기점 $(5,5)$에서 원형 함수의 Vanilla GD는 학습률 0.1로 100회 안에 반경 0.1에 들어갔다. 타원형 함수에서 학습률 0.01을 공유했을 때 Momentum은 100회 안에 반경 0.1에 정착했고 Vanilla GD는 반경 밖에 남았다. |
| [확률과 손실](notebooks/probability_loss.ipynb) | 정규분포 PDF와 베르누이 PMF를 각각 한 그림에 비교했다. 안정적인 소프트맥스의 합을 검증하고, 정규분포의 MLE에서 MSE를, 베르누이·카테고리 분포의 MLE에서 교차 엔트로피를 유도했다. |

## 실험 조건과 해석

- **선형 변환.** 회전은 방향을 바꾸고, 스케일링은 가로를 2배로 늘리면서 세로를 절반으로 줄인다. 전단은 $x$를 $x+y$로 바꾼다. 면적 변화율은 $|\det A|$이며, 그림의 면적은 변환된 원을 다각형으로 근사해 신발끈 공식으로 계산했다. 고유벡터 방향의 벡터는 변환 후에도 같은 직선 위에 놓이며 고유값만큼 배율이 바뀐다.
- **SVD.** 시드 42로 생성한 64×64 흑백 이미지를 썼다. 앞쪽 특잇값과 특이벡터만 저장하면 행렬을 저랭크로 근사할 수 있다. $k=10$에서 1,290개 값으로 원본 4,096개 값을 근사했고 RMSE는 0.032255였다. $k=50$의 RMSE는 0.002880이며 저장량은 원본보다 크다. $k=100$ 요청은 이미지 크기에 따라 $k=64$로 제한되어 원본을 수치 정밀도 내에서 복원한다.
- **역전파.** 문제 본문에서 비어 있는 정답은 결과 예시를 따라 $y=1$로 사용했다. 주어진 가중치로 계산하면 $z_2=0.6072$, $\partial L/\partial z_1=[-0.0440,-0.0517]$이다.
- **학습률.** 원형 함수의 Vanilla GD 업데이트는 $w_{t+1}=(1-2\eta)w_t$다. $\eta=0.5$에서 한 번에 원점에 도달하고, $\eta=1$에서 같은 반경을 오가며, $\eta>1$에서 발산한다. 이 세 경우를 각각 0.5, 1.0, 1.1로 실험했다. 타원형 함수에서는 $y$ 방향 곡률이 $x$ 방향의 10배다. 선택한 공통 학습률에서 Momentum은 낮은 곡률 방향으로 이동을 가속했다.
- **정규분포 표기.** $\mathcal{N}(2,0.5)$의 두 번째 인자는 분산으로 해석했다.

## 그림

- [단위 원의 회전·스케일링·전단](outputs/matrix_transforms.png) · [SVD 복원 비교](outputs/svd_comparison.png)
- [등고선과 Gradient](outputs/gradient.png)
- [Vanilla GD와 Momentum 경로](outputs/optimizer_comparison.png) · [학습률과 발산](outputs/gd_stability.png)
- [정규분포 PDF](outputs/normal_pdf.png) · [베르누이 PMF](outputs/bernoulli_pmf.png)
