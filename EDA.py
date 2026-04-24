import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── Φόρτωση δεδομένων ─────────────────────────────────────────────────────
df = pd.read_csv('train.csv')

# ── 1. Πρώτη ματιά ────────────────────────────────────────────────────────
print("=== Πρώτες 5 γραμμές ===")
print(df.head())

print("\n=== Μέγεθος dataset ===")
print(df.shape)  # (γραμμές, στήλες)

print("\n=== Τύποι δεδομένων ===")
print(df.dtypes)

print("\n=== Ελλείπουσες τιμές ===")
print(df.isnull().sum())

print("\n=== Βασικά στατιστικά ===")
print(df.describe())

# ── 2. Οπτικοποίηση ───────────────────────────────────────────────────────

# Πόσοι επέζησαν συνολικά;
plt.figure(figsize=(5, 4))
sns.countplot(x='Survived', hue='Survived', data=df,
              palette={0:'#e74c3c', 1:'#2ecc71'}, legend=False)
plt.xticks([0, 1], ['Πέθανε', 'Επέζησε'])
plt.title('Κατανομή Επιβίωσης')
plt.tight_layout()
plt.show()

# Επιβίωση ανά φύλο
plt.figure(figsize=(5, 4))
sns.countplot(x='Sex', hue='Survived', data=df, palette=['#e74c3c','#2ecc71'])
plt.title('Επιβίωση ανά Φύλο')
plt.legend(['Πέθανε', 'Επέζησε'])
plt.tight_layout()
plt.show()

# Επιβίωση ανά κλάση
plt.figure(figsize=(5, 4))
sns.countplot(x='Pclass', hue='Survived', data=df, palette=['#e74c3c','#2ecc71'])
plt.title('Επιβίωση ανά Κλάση')
plt.legend(['Πέθανε', 'Επέζησε'])
plt.tight_layout()
plt.show()

# Κατανομή ηλικίας
plt.figure(figsize=(7, 4))
df['Age'].dropna().hist(bins=30, color='#3498db', edgecolor='white')
plt.title('Κατανομή Ηλικίας')
plt.xlabel('Ηλικία')
plt.ylabel('Αριθμός επιβατών')
plt.tight_layout()
plt.show()