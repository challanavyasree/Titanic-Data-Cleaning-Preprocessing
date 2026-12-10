"""
Titanic Dataset - Data Cleaning & Preprocessing
Task: Elevate Labs AI & ML Internship - Task 1
Run: python data_preprocessing.py
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
PLOTS = OUTPUT / "visualizations"
OUTPUT.mkdir(exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

# 1. Load and explore the dataset
df = pd.read_csv(ROOT / "Titanic-Dataset.csv")

print("Original dataset shape:", df.shape)
print("\nFirst five rows:\n", df.head())
print("\nDataset information:")
df.info()
print("\nMissing values:\n", df.isnull().sum())
print("\nNumerical summary:\n", df.describe())

# Visualize missing values
plt.figure(figsize=(10, 5))
df.isnull().sum().plot(kind="bar")
plt.title("Missing Values Before Cleaning")
plt.xlabel("Column")
plt.ylabel("Number of missing values")
plt.tight_layout()
plt.savefig(PLOTS / "missing_values_before.png", dpi=150)
plt.close()

# 2. Handle missing values
# Cabin has a very high proportion of missing values, so it is dropped.
df = df.drop(columns=["Cabin"])

# Fill Age with its median and Embarked with its most frequent category.
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Remove identifier/free-text columns that are not used in this basic model-ready table.
df = df.drop(columns=["PassengerId", "Name", "Ticket"])

# 3. Encode categorical variables
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df = pd.get_dummies(df, columns=["Embarked"], prefix="Embarked", dtype=int)

# 4. Detect and remove Fare outliers using the IQR rule.
# Boxplot before outlier removal
plt.figure(figsize=(7, 4))
sns.boxplot(x=df["Fare"])
plt.title("Fare Outliers Before IQR Filtering")
plt.tight_layout()
plt.savefig(PLOTS / "fare_boxplot_before.png", dpi=150)
plt.close()

q1 = df["Fare"].quantile(0.25)
q3 = df["Fare"].quantile(0.75)
iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

before_rows = len(df)
df = df[(df["Fare"] >= lower_bound) & (df["Fare"] <= upper_bound)].copy()
removed_rows = before_rows - len(df)

plt.figure(figsize=(7, 4))
sns.boxplot(x=df["Fare"])
plt.title("Fare After IQR Outlier Removal")
plt.tight_layout()
plt.savefig(PLOTS / "fare_boxplot_after.png", dpi=150)
plt.close()

# 5. Normalize numerical features using Min-Max scaling.
# Keep the target (Survived) unchanged.
feature_columns = [col for col in df.columns if col != "Survived"]
scaler = MinMaxScaler()
df[feature_columns] = scaler.fit_transform(df[feature_columns])

# Save the cleaned dataset
clean_path = OUTPUT / "titanic_cleaned.csv"
df.to_csv(clean_path, index=False)

# Save a short text summary of preprocessing
summary = f"""Titanic preprocessing summary
--------------------------------
Original rows: 891
Rows after preprocessing: {len(df)}
Rows removed by Fare IQR filtering: {removed_rows}
Missing Age values filled with median.
Missing Embarked values filled with mode.
Cabin dropped because it contained many missing values.
PassengerId, Name and Ticket dropped for this basic model-ready dataset.
Sex label encoded: male=0, female=1.
Embarked one-hot encoded.
Features scaled using Min-Max scaling; Survived target was not scaled.
Remaining missing values: {int(df.isnull().sum().sum())}
"""
(OUTPUT / "preprocessing_summary.txt").write_text(summary, encoding="utf-8")

print("\nPreprocessing complete.")
print(summary)
print("Cleaned dataset saved to:", clean_path)
print("Visualizations saved to:", PLOTS)
