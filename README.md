# ⚙️ PredictAI – AI-Based Predictive Maintenance System

An intelligent machine learning application that predicts potential machine failures using sensor readings. PredictAI helps demonstrate how machine learning can support predictive maintenance and reduce unexpected industrial downtime.

## 📌 Project Overview

Predictive maintenance uses machine data and machine learning techniques to identify potential equipment failures before they occur.

This project uses the **AI4I 2020 Predictive Maintenance Dataset** to train and evaluate multiple machine learning algorithms. A Streamlit web application allows users to enter machine sensor readings and receive a machine failure prediction.

## 🎯 Project Objectives

- Analyze machine sensor data to identify patterns related to machine failures.
- Perform data preprocessing and exploratory data analysis (EDA).
- Handle imbalanced data using SMOTE.
- Train and compare five machine learning algorithms.
- Select a suitable model based on evaluation metrics.
- Build an interactive web application using Streamlit.

## ✨ Key Features

- **Interactive Dashboard:** Explore machine failure distribution and sensor data.
- **Exploratory Data Analysis:** Visualize sensor readings and understand data patterns.
- **Model Comparison:** Compare five machine learning algorithms using evaluation metrics.
- **Machine Failure Prediction:** Enter sensor values and predict machine failure.
- **Prediction Probability:** View the model's estimated probabilities for failure and normal classes.
- **User-Friendly Interface:** Dark-themed Streamlit application with simple navigation.

## 📊 Dataset Information

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

**Total Records:** 10,000

**Selected Features:** 5 sensor features

**Target Variable:** Machine failure

### Input Features

| Feature | Description |
|---|---|
| Air temperature [K] | Air temperature in Kelvin |
| Process temperature [K] | Process temperature in Kelvin |
| Rotational speed [rpm] | Machine rotational speed |
| Torque [Nm] | Machine torque |
| Tool wear [min] | Tool wear in minutes |

### Target Variable

- `0` – No Machine Failure
- `1` – Machine Failure

The original dataset is highly imbalanced, with approximately 96.61% normal records and 3.39% failure records.

**Note:** The AI4I dataset is a synthetic predictive maintenance dataset. This project demonstrates machine learning predictions using prepared sensor data; it does not connect to live industrial machines.

## 🔍 Project Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Selection
5. Train-Test Split
6. Feature Scaling using StandardScaler
7. Handling Class Imbalance using SMOTE
8. Model Training
9. Model Evaluation
10. Model Saving using Joblib
11. Streamlit Application Development

### Data Preprocessing

- Checked missing values and duplicate records.
- Analyzed outliers using the IQR method.
- Visualized feature relationships using a correlation heatmap.
- Split the dataset into training and testing sets using an 80:20 ratio.
- Applied StandardScaler to scale numerical features.
- Applied SMOTE only to the training data to handle class imbalance.

## 🤖 Machine Learning Algorithms

Five classification algorithms were trained and evaluated:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)

### Model Evaluation Results

The following results were obtained on the test dataset:

| Algorithm | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 84.00% | 13.73% | 80.33% | 23.44% |
| Decision Tree | 96.15% | 41.30% | 62.30% | 49.67% |
| Random Forest | 97.05% | 51.09% | 77.05% | 61.44% |
| KNN | 94.45% | 31.62% | 70.49% | 43.65% |
| SVM | 92.15% | 26.00% | 85.25% | 39.85% |

### Selected Model: Random Forest

Random Forest was selected because it achieved:

- Accuracy: 97.05%
- Precision: 51.09%
- Recall: 77.05%
- F1-Score: 61.44%

Random Forest provided the best F1-score among the evaluated models while also achieving the highest test accuracy.

**Important:** SVM achieved higher failure-class recall (85.25%). Random Forest was selected as a balance between precision and recall. Accuracy alone does not represent the model's ability to detect failures.

## 🛠️ Technologies Used

### Programming Language
- Python

### Libraries
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Joblib

### Machine Learning
- Logistic Regression
- Decision Tree
- Random Forest
- KNN
- SVM
- SMOTE
- StandardScaler

### Web Application
- Streamlit

### Development Tools
- Jupyter Notebook
- VS Code
- Git
- GitHub

## 📁 Project Structure

```text
AI_Predictive_Maintenance/
│
├── app.py
├── requirements.txt
├── README.md
│
├── predictive_maintenance_correct.csv
├── ai4i2020.csv
│
├── models/
│   ├── random_forest_model.pkl
│   └── scaler.pkl
│
└── Predictive maintenance system.ipynb
```

**Note:** Include `ai4i2020.csv` only if it is required by your notebook or application. The Streamlit application uses `predictive_maintenance_correct.csv` and the saved model files.



## 🖥️ Application Pages

### 1. Home
Provides an introduction to the PredictAI system and its main capabilities.

### 2. Dashboard
Displays dataset statistics, machine failure distribution, sensor visualizations, and dataset records.

### 3. Model Comparison
Compares the performance of five machine learning algorithms using accuracy, precision, recall, and F1-score.

### 4. Predict Failure
Allows users to enter five sensor readings and receive a machine failure prediction with class probabilities.

## 🔮 Future Enhancements

- Integration with real-time industrial sensor data.
- IoT-based machine monitoring.
- Remaining Useful Life (RUL) prediction.
- Model performance monitoring.
- Automated maintenance alerts.
- Model retraining with updated industrial datasets.

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes. Predictions are based on a synthetic dataset and trained machine learning models. The application should not be used as the sole basis for real-world industrial safety or maintenance decisions.

## 👩‍💻 Author

**PredictAI – AI-Based Predictive Maintenance System**

Developed as a machine learning project using Python, Scikit-learn, and Streamlit.
