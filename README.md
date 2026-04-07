# 🚗 SLAM 불안정 환경별 ATE 변화량 실시간 예측을 위한 시계열 회귀 분석

> SLAM 수행 중 발생하는 위치 오차(ATE)의 변화량을 기반으로  
> 불안정 환경에서 SLAM Failure를 사전에 예측하는 시계열 회귀 모델

---

## 📌 Overview

SLAM(Simultaneous Localization and Mapping)은 자율주행 및 로봇 시스템에서  
핵심적인 위치 추정 기술이지만, 실제 환경에서는 센서 노이즈, 반사, 특징 부족 등의 이유로  
성능 저하 및 Failure가 발생할 수 있습니다.

본 연구에서는 SLAM 수행 중 발생하는 위치 오차인 ATE(Absolute Trajectory Error)의  
**변화량(ΔATE)** 을 예측하여, SLAM Failure를 사전에 감지하는 프레임워크를 제안합니다.

---

## ❗ Problem Definition

기존 SLAM 시스템의 한계:

- SLAM Failure는 대부분 **사후 분석으로만 확인 가능**
- 실시간 대응이 어려워 **자율주행 안정성 저하**
- 기존 연구는 KITTI, TUM 등 **일반 환경 데이터셋에 의존**
- 복도, 유리벽 등 **불안정 환경이 충분히 반영되지 않음**

👉 따라서, **SLAM Failure를 사전에 예측하는 모델이 필요**

---

## 💡 Key Idea

> SLAM Failure는 갑작스럽게 발생하는 것이 아니라,  
> **ATE 변화량(ΔATE)의 증가 패턴으로 사전에 감지 가능하다**

- ATE: 위치 오차
- ΔATE: 오차 증가 정도

👉 오차가 급격히 증가하는 패턴을 학습하여 Failure 예측


---

## 💻 Development Environment

### 🔹 System Environment

- OS: Ubuntu 22.04 (ROS2 Humble 권장 환경)
- CPU: Intel i7 / Ryzen 7 이상
- GPU: NVIDIA GPU (CUDA 지원, 선택)
- RAM: 16GB 이상

---

### 🔹 Simulation & Robotics

- ROS2 Humble
- Gazebo Simulator
- TurtleBot3 Burger
- LIO-SAM (LiDAR + IMU 기반 SLAM)

---

### 🔹 Programming & Libraries

- Python 3.8+
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

---

### 🔹 Machine Learning

- Decision Tree
- Random Forest
- XGBoost
- LightGBM

---

### 🔹 Data Handling

- ROS2 rosbag (데이터 수집)
- LiDAR scan data (/scan)
- TF transform (/tf)

---

### 🔹 Development Tools

- VS Code
- Jupyter Notebook
- Git / GitHub

---

### 🔹 Optional (Performance & Logging)

- Weights & Biases (실험 로그)
- TensorBoard

---

### 🔹 Installation

```bash
# ROS2 Humble 설치 (Ubuntu 기준)
sudo apt update
sudo apt install ros-humble-desktop

# Python 환경
pip install numpy pandas scikit-learn matplotlib

# ML 라이브러리
pip install xgboost lightgbm

# 기타
pip install rosbag

```

### 🔹 Pipeline

1. LiDAR Scan 데이터 수집
2. 시계열 특징 추출
3. Proxy ATE 계산
4. Sliding Window 기반 특징 집계
5. 회귀 모델 학습 및 예측

---

## 🧪 Experimental Setup

- **Simulator**: Gazebo (ROS2 Humble)
- **Robot**: TurtleBot3 Burger
- **SLAM Algorithm**: LIO-SAM

### 🔹 Environment Design

#### 1. Corridor (복도 환경)
- 특징점 부족
- 대칭 구조 → SLAM 혼동 발생

#### 2. Glass Wall (유리 환경)
- LiDAR 반사 및 투과 발생
- 설정:
  - `laser_retro = 0.1`
  - `transparency = 0.6`

👉 SLAM Failure를 유도하는 환경을 직접 설계

---

## ⚙️ Data Processing

### 🔹 1. Time-Series Feature Extraction

- 평균, 분산
- 프레임 간 변화율
- entropy (복잡도)
- scan 대칭성

👉 LiDAR 패턴 변화 = SLAM 이상 신호

---

### 🔹 2. Proxy ATE (핵심 개념)

실시간 환경에서는 ground truth가 없기 때문에  
ATE를 직접 계산할 수 없음

👉 해결: Proxy ATE 사용
ATE_t = || p̂_t - p̂_ref ||


- 현재 위치 vs 기준 위치 차이

---

### 🔹 3. Sliding Window

- Window Size: 20
- Step: 5

각 window에서:
- 평균
- 표준편차
- 중앙값
- IQR

👉 Target: ΔATE = window_end - window_start


---

## 🤖 Models

실시간성을 고려하여 경량 모델 사용

- Decision Tree
- Random Forest
- XGBoost
- LightGBM

👉 딥러닝 대신 트리 기반 모델 선택

---

## 📊 Results

### 🔹 Evaluation Metrics

- MAE (Mean Absolute Error)
- RMSE (Root Mean Square Error)
- Inference Time (ms/sample)

---

### 🔹 Corridor Environment

| Model          | MAE  | RMSE | Time (ms) |
|---------------|------|------|----------|
| DecisionTree  | 1.80 | 3.41 | 0.0131 |
| RandomForest  | 1.87 | 3.23 | 2.4580 |

👉 DecisionTree가 속도 + 성능 모두 우수

---

### 🔹 Glass Environment

| Model          | MAE  | RMSE | Time (ms) |
|---------------|------|------|----------|
| RandomForest  | 2.26 | 3.97 | 1.7766 |
| XGBoost       | 2.65 | 4.18 | 0.0647 |

👉 RandomForest: 정확도 우수  
👉 XGBoost: 속도 + 정확도 균형

---

## 📈 Key Insights

### 🔥 1. 환경에 따라 최적 모델이 달라짐

- 복도 → 단순 → DecisionTree
- 유리 → 노이즈 많음 → RandomForest

---

### 🔥 2. SLAM Failure는 "센서 문제가 아니라 패턴 문제"

> LiDAR 시계열 데이터의 변화 패턴으로 사전 감지 가능

---

### 🔥 3. 실시간 시스템에서는 경량 모델이 더 적합

---

## 🚀 Contribution

- SLAM 불안정 환경 직접 설계
- Proxy ATE 기반 실시간 예측 방식 제안
- ΔATE 시계열 회귀 프레임워크 구축
- 정확도 + 속도 trade-off 분석

---

## 👨‍💻 My Contribution

- Gazebo 기반 복도/유리 환경 설계
- 데이터 수집 및 rosbag 기록
- 시계열 feature engineering
- Sliding window 기반 데이터 생성
- 모델 비교 실험 및 결과 분석

---

## 🔥 Future Work

- 실시간 SLAM Failure 경고 시스템 개발
- TinyML 기반 경량화 모델 적용
- 실제 자율주행 환경 적용 및 검증

---

## 🛠️ Tech Stack

- Python
- PyTorch / Scikit-learn
- ROS2 (Humble)
- Gazebo
- LIO-SAM

---

## 📂 Project Structure
SLAM-Failure-Prediction/
│
├── README.md
├── data/
│ ├── raw/
│ ├── processed/
│
├── src/
│ ├── preprocessing/
│ ├── model/
│ ├── inference/
│
├── experiments/
│ ├── results/
│ ├── logs/
│
├── docs/
│ ├── images/
│ ├── ppt/
│
├── requirements.txt
└── config.yaml



---

## 📌 Key Takeaway

> SLAM Failure는 사후 문제가 아니라,  
> **시계열 데이터 패턴을 통해 사전에 예측 가능한 문제이다**
