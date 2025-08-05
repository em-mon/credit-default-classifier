# Credit Card Default Prediction
# Current model: Logistic Regression (might fine tune later)
# Dataset: 30,000 Taiwan credit card clients

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns

# Get data
data = pd.read_csv('data/credit_card_clients.csv')

# Remove irrelavant data and separate features from target
x = data.drop(['ID', 'dpnm'], axis=1)
y = data['dpnm']

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=111,
    stratify=y
)

# Feature engineer based on top 10 important features
# Payment behavior features
x['avg_pay_status'] = x[['PAY_1', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']].mean(axis=1)
x['max_pay_delay'] = x[['PAY_1', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']].max(axis=1)
x['late_payments_count'] = (x[['PAY_1', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']] > 0).sum(axis=1)

# Financial stress indicators
bill_cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
pay_cols = ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']

x['avg_bill_amt'] = x[bill_cols].mean(axis=1)
x['avg_pay_amt'] = x[pay_cols].mean(axis=1)
x['bill_to_limit_ratio'] = x['avg_bill_amt'] / x['LIMIT_BAL']
x['pay_to_bill_ratio'] = x['avg_pay_amt'] / (x['avg_bill_amt'] + 1)  # +1 to avoid division by zero

# Credit utilization
x['credit_utilization'] = x['BILL_AMT1'] / x['LIMIT_BAL']

x.drop(['PAY_1', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6'], axis=1)
x.drop(['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6'],axis=1)

# Step 1: Start scaling
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# Step 2: Train logistic regression model
# Customize weights to reduce costly false negatives
model = LogisticRegression(
    random_state=111,
    class_weight={0: 1, 1: 3},
    max_iter=1000
)
model.fit(x_train_scaled, y_train)

# class_weights = compute_class_weight(
#     'balanced',
#     classes=np.unique(y_train),
#     y=y_train
# )

# print("Weights used by 'balanced':")
# print(f"Class 0 (No Default): {class_weights[0]:.3f}")
# print(f"Class 1 (Default): {class_weights[1]:.3f}")

# Step 3: Predict
y_pred = model.predict(x_test_scaled)

# Step 4: Evaluate!
accuracy = accuracy_score(y_test, y_pred)
print("Model accuracy: " + str(accuracy))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# VISUALIZATIONS

# 1. Confusion Matrix Heatmap
from sklearn.metrics import confusion_matrix

plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Default', 'Default'],
            yticklabels=['No Default', 'Default'])
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. ROC Curve
from sklearn.metrics import roc_curve, roc_auc_score

y_pred_proba = model.predict_proba(x_test_scaled)[:, 1]  # Get probabilities
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
auc_score = roc_auc_score(y_test, y_pred_proba)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {auc_score:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Credit Default Prediction')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. Feature Importance (Coefficients)
# feature_names = x.columns
# coefficients = model.coef_[0]
# feature_importance = pd.DataFrame({
#     'feature': feature_names,
#     'coefficient': coefficients,
#     'abs_coefficient': np.abs(coefficients)
# }).sort_values('abs_coefficient', ascending=False)

# plt.figure(figsize=(10, 8))
# top_features = feature_importance.head(10)
# colors = ['red' if coef < 0 else 'green' for coef in top_features['coefficient']]
# plt.barh(range(len(top_features)), top_features['coefficient'], color=colors, alpha=0.7)
# plt.yticks(range(len(top_features)), top_features['feature'])
# plt.xlabel('Coefficient Value')
# plt.title('Top 10 Most Important Features\n(Red = Decreases Default Risk, Green = Increases Default Risk)')
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
# plt.show()

print(f"\nROC AUC Score: {auc_score:.4f}")
print(f"\nTop 5 Most Important Features:")
#print(feature_importance.head().to_string(index=False))