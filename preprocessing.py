import pandas as pd

df = pd.read_csv('train.csv')

# ── 1. Αφαίρεση άχρηστων στηλών ──────────────────────────────────────────
# Cabin: 77% κενά — αφαιρούμε
# Name, Ticket, PassengerId: δεν βοηθούν στην πρόβλεψη
df = df.drop(columns=['Cabin', 'Name', 'Ticket', 'PassengerId'])

print("Στήλες μετά την αφαίρεση:", df.columns.tolist())

# ── 2. Συμπλήρωση ελλειπουσών τιμών ─────────────────────────────────────
# Age: συμπληρώνουμε με τη διάμεσο
df['Age'] = df['Age'].fillna(df['Age'].median())

# Embarked: 2 κενά — συμπληρώνουμε με την πιο συχνή τιμή
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

print("\nΕλλείπουσες τιμές μετά τη συμπλήρωση:")
print(df.isnull().sum())

# ── 3. Κωδικοποίηση κατηγορικών μεταβλητών ───────────────────────────────
# Sex: male→0, female→1
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# Embarked: S/C/Q → one-hot encoding
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

print("\nDataset μετά την κωδικοποίηση:")
print(df.head())
print("\nΤελικές στήλες:", df.columns.tolist())

# ── 4. Αποθήκευση ─────────────────────────────────────────────────────────
df.to_csv('train_clean.csv', index=False)
print("\nΑποθηκεύτηκε ως train_clean.csv")