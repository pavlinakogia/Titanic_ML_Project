import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. Φόρτωση καθαρών δεδομένων ─────────────────────────────────────────
df = pd.read_csv('train_clean.csv')

X = df.drop(columns=['Survived'])  # features
y = df['Survived']  # target

# ── 2. Train/Test split ───────────────────────────────────────────────────
# 80% εκπαίδευση, 20% αξιολόγηση
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {X_train.shape[0]} δείγματα")
print(f"Test:  {X_test.shape[0]} δείγματα")

# ── 3. Εκπαίδευση δύο μοντέλων ───────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100,
                                            random_state=42)
}

results = {}

for name, model in models.items():
    # Εκπαίδευση
    model.fit(X_train, y_train)

    # Πρόβλεψη
    y_pred = model.predict(X_test)

    # Μετρικές
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results[name] = {'accuracy': acc, 'f1': f1, 'model': model, 'pred': y_pred}

    print(f"\n{'=' * 40}")
    print(f"{name}")
    print(f"Accuracy: {acc:.3f}")
    print(f"F1-Score: {f1:.3f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=['Πέθανε', 'Επέζησε']))

# ── 4. Confusion Matrix για το καλύτερο μοντέλο ──────────────────────────
best_name = max(results, key=lambda x: results[x]['f1'])
best_pred = results[best_name]['pred']

cm = confusion_matrix(y_test, best_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Πέθανε', 'Επέζησε'],
            yticklabels=['Πέθανε', 'Επέζησε'])
plt.title(f'Confusion Matrix — {best_name}')
plt.ylabel('Πραγματικό')
plt.xlabel('Προβλεπόμενο')
plt.tight_layout()
plt.show()

# ── 5. Feature Importance (μόνο για Random Forest) ───────────────────────
rf = results['Random Forest']['model']
importances = pd.Series(rf.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=True)

plt.figure(figsize=(6, 4))
importances.plot(kind='barh', color='#3498db')
plt.title('Feature Importance — Random Forest')
plt.xlabel('Σημαντικότητα')
plt.tight_layout()
plt.show()