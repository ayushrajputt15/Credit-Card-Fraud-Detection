import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

from imblearn.over_sampling import SMOTE

df = pd.read_csv("Credit Card Fraud/fraudTrain.csv")

print("Data Shape:", df.shape)
print(df['is_fraud'].value_counts())

sns.countplot(x='is_fraud', data=df)
plt.title("Fraud vs Legitimate Transactions")
plt.show()

X = df.drop("is_fraud", axis=1)
y = df["is_fraud"]

# Optional: Drop non-numeric columns for now
X = X.select_dtypes(include=[np.number])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)

print("\n==== Logistic Regression ====")
lr = LogisticRegression(class_weight='balanced')
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print(confusion_matrix(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))
print("ROC AUC:", roc_auc_score(y_test, lr.predict_proba(X_test)[:, 1]))

print("\n==== Decision Tree ====")
dt = DecisionTreeClassifier(max_depth=6, class_weight='balanced')
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

print(confusion_matrix(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt))
print("ROC AUC:", roc_auc_score(y_test, dt.predict_proba(X_test)[:, 1]))

print("\n==== Random Forest ====")
rf = RandomForestClassifier(n_estimators=100, max_depth=8, class_weight='balanced')
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))
print("ROC AUC:", roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1]))

print("\n==== SMOTE + Logistic Regression ====")
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X_train, y_train)

lr_sm = LogisticRegression()
lr_sm.fit(X_res, y_res)
y_pred_sm = lr_sm.predict(X_test)

print(confusion_matrix(y_test, y_pred_sm))
print(classification_report(y_test, y_pred_sm))
print("ROC AUC:", roc_auc_score(y_test, lr_sm.predict_proba(X_test)[:, 1]))
