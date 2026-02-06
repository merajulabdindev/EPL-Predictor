import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# 1. LOAD DATA
# Ensure final_model_ready_data.csv is in your data/processed/ folder
df = pd.read_csv('data/processed/final_model_ready_data.csv')

# 2. SELECT FEATURES (Pre-match stats + Betting Odds)
features = ['HTP', 'ATP', 'HTGD', 'ATGD', 'DiffPts', 'HTFormPts', 'ATFormPts', 'B365H', 'B365D', 'B365A']
X = df[features]
y = df['FTR_Binary'] # Predicting H (Home Win) vs NH (Non-Home)

# 3. 80:20 CHRONOLOGICAL SPLIT
split_idx = int(len(df) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# 4. STANDARDIZATION (Scaling the data)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Save scaler for future deployment
joblib.dump(scaler, 'scaler.pkl')

# 5. DEFINE THE 5 MODELS
models = {
    "kNN": KNeighborsClassifier(n_neighbors=25),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": GaussianNB(),
    "SVM": SVC(probability=True),
    "Neural Network": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
}

# 6. TRAIN AND EVALUATE
results = {}
for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"✓ {name} Accuracy: {acc:.2%}")

# 7. GENERATE GRAPHS FOR REPORT
print("\nGenerating report graphs...")

# Graph 1: Model Comparison Bar Chart
plt.figure(figsize=(10, 6))
sns.barplot(x=list(results.keys()), y=[v * 100 for v in results.values()], palette="viridis")
plt.axhline(y=65, color='red', linestyle='--', label='65% Target')
plt.title('Final Model Performance Comparison')
plt.ylabel('Accuracy (%)')
plt.ylim(50, 75)
plt.legend()
plt.savefig('model_comparison_plot.png')

# Graph 2: Confusion Matrix for the Best Model (Logistic Regression)
best_model = models["Logistic Regression"]
cm = confusion_matrix(y_test, best_model.predict(X_test_s))
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['H', 'NH'], yticklabels=['H', 'NH'])
plt.title('Confusion Matrix: Logistic Regression')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('best_model_confusion_matrix.png')

# 8. SAVE BEST MODEL FOR DEPLOYMENT
joblib.dump(best_model, 'best_epl_model.pkl')

print("\nDONE! Graphs saved as .png files. Scaler and Model saved as .pkl files.")