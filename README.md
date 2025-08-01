# 💳 Credit Card Fraud Detection

A machine learning project where I built a fraud detection model using supervised learning techniques on real-world transactional data.  
The goal was to accurately classify whether a credit card transaction is fraudulent based on numeric features derived from transaction and user data.

---

## 📊 Features

- Loaded and processed real-world bank transaction data (`fraudTrain.csv`)
- Preprocessed the data by selecting only numeric features
- Handled class imbalance using:
  - `class_weight='balanced'`
  - Oversampling with **SMOTE**
- Trained and evaluated 3 classification models:
  - Logistic Regression
  - Decision Tree
  - Random Forest
- Achieved strong performance with ROC-AUC up to **0.96**
- Evaluated model performance using:
  - Confusion Matrix
  - Classification Report
  - ROC-AUC Score

---

## 🛠️ Technologies Used

- **Python**
- **NumPy**, **Pandas** — data loading and preprocessing
- **Matplotlib**, **Seaborn** — visualization
- **Scikit-learn** — models and evaluation
- **imbalanced-learn (SMOTE)** — handling class imbalance

---

**📥 Dataset not included** due to size.  
Download from: https://www.kaggle.com/datasets/kartik2112/fraud-detection  
Place `fraudTrain.csv` in the project root folder.
