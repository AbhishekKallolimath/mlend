
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

# Step 1: Load UCI Dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/breast-cancer-wisconsin.data"

columns = [
    'ID', 'ClumpThickness', 'CellSizeUniformity',
    'CellShapeUniformity', 'MarginalAdhesion',
    'SingleEpithelialCellSize', 'BareNuclei',
    'BlandChromatin', 'NormalNucleoli',
    'Mitoses', 'Class'
]

df = pd.read_csv(url, names=columns, na_values='?')

# Step 2: Display Original Dataset
print("Original Dataset:")
print(df.head())

# Step 3: Identify Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 4: Remove ID Column
df.drop('ID', axis=1, inplace=True)

# Step 5: Convert Columns to Numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Step 6: Separate Numerical and Categorical Columns
numerical_cols = df.columns.drop('Class')

categorical_cols = ['Class']

# Step 7: Mean Imputation for Numerical Columns
num_imputer = SimpleImputer(strategy='mean')
df[numerical_cols] = num_imputer.fit_transform(
    df[numerical_cols]
)

# Step 8: Mode Imputation for Categorical Columns
cat_imputer = SimpleImputer(strategy='most_frequent')
df[categorical_cols] = cat_imputer.fit_transform(
    df[categorical_cols]
)

# Step 9: Display Processed Dataset
print("\nProcessed Dataset:")
print(df.head())

# Step 10: Verify Missing Values
print("\nMissing Values After Imputation:")
print(df.isnull().sum())

print("\nPreprocessing Completed Successfully!")
