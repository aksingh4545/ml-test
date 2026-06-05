import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load data
print("Loading data...")
df = pd.read_csv('data/Heart_Disease_Prediction.csv')
print(f"Dataset shape: {df.shape}")
print(f"\nTarget distribution:\n{df['Heart Disease'].value_counts()}")

# Preprocessing
print("\nPreprocessing data...")
X = df.drop('Heart Disease', axis=1)
y = df['Heart Disease']

# Encode target: Presence=1, Absence=0
y = y.map({'Presence': 1, 'Absence': 0})

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss'),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42)
}

# Train and evaluate
print("\n" + "="*60)
print("TRAINING MODELS")
print("="*60)

results = {}
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    
    results[name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'y_pred': y_pred
    }
    
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  CV Score:  {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

# Find best model
best_model_name = max(results, key=lambda x: results[x]['f1'])
best_model = models[best_model_name]
print(f"\n{'='*60}")
print(f"BEST MODEL: {best_model_name} (F1-Score: {results[best_model_name]['f1']:.4f})")
print(f"{'='*60}")

# Save best model
joblib.dump(best_model, f'models/best_model_{best_model_name.replace(" ", "_")}.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
print(f"\nSaved best model: models/best_model_{best_model_name.replace(' ', '_')}.pkl")
print(f"Saved scaler: models/scaler.pkl")

# Feature importance (if available)
if hasattr(best_model, 'feature_importances_'):
    print(f"\nFeature Importance ({best_model_name}):")
    importances = best_model.feature_importances_
    feature_imp = pd.DataFrame({
        'Feature': X.columns,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    print(feature_imp)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_imp, x='Importance', y='Feature', palette='viridis')
    plt.title(f'Feature Importance - {best_model_name}')
    plt.tight_layout()
    plt.savefig('models/feature_importance.png', dpi=150)
    print("Saved feature importance plot: models/feature_importance.png")

# Confusion Matrix
print(f"\nConfusion Matrix ({best_model_name}):")
cm = confusion_matrix(y_test, results[best_model_name]['y_pred'])
print(cm)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Absence', 'Presence'], yticklabels=['Absence', 'Presence'])
plt.title(f'Confusion Matrix - {best_model_name}')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('models/confusion_matrix.png', dpi=150)
print("Saved confusion matrix plot: models/confusion_matrix.png")

# Model comparison chart
plt.figure(figsize=(10, 6))
model_names = list(results.keys())
metrics = ['accuracy', 'precision', 'recall', 'f1']
x = np.arange(len(model_names))
width = 0.2

for i, metric in enumerate(metrics):
    values = [results[m][metric] for m in model_names]
    plt.bar(x + i*width, values, width, label=metric.capitalize())

plt.xlabel('Models')
plt.ylabel('Score')
plt.title('Model Comparison')
plt.xticks(x + width*1.5, model_names, rotation=15, ha='right')
plt.legend()
plt.ylim(0.5, 1.0)
plt.tight_layout()
plt.savefig('models/model_comparison.png', dpi=150)
print("Saved model comparison plot: models/model_comparison.png")

print("\nDone! All models trained and evaluated.")
