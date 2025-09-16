G
# Import necessary libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Error handling for dataset loading
try:
    # Load Iris dataset
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

    # Display first few rows
    print("First 5 rows of the dataset:")
    print(df.head())

    # Check data types and missing values
    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values per column:")
    print(df.isnull().sum())

    # Clean dataset (no missing values in Iris, but here's how you'd handle it)
    df_clean = df.dropna()  # or df.fillna(method='ffill') if needed

except Exception as e:
    print(f"Error loading dataset: {e}")
```

---

## ✅ Task 2: Basic Data Analysis

```python
# Basic statistics
print("\nStatistical summary:")
print(df_clean.describe())

# Grouping by species and computing mean petal length
grouped = df_clean.groupby('species')['petal length (cm)'].mean()
print("\nAverage petal length per species:")
print(grouped)

# Identify patterns
print("\nInteresting findings:")
print("Setosa has the shortest average petal length, while Virginica has the longest.")
```

---

## ✅ Task 3: Data Visualization

```python
# Set Seaborn style
sns.set(style="whitegrid")

# Line chart: simulate time-series by plotting petal length across index
plt.figure(figsize=(8, 5))
plt.plot(df_clean.index, df_clean['petal length (cm)'], label='Petal Length')
plt.title('Petal Length Trend Over Index')
plt.xlabel('Index')
plt.ylabel('Petal Length (cm)')
plt.legend()
plt.show()

# Bar chart: average petal length per species
plt.figure(figsize=(8, 5))
sns.barplot(x=grouped.index, y=grouped.values, palette='viridis')
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.show()

# Histogram: distribution of sepal length
plt.figure(figsize=(8, 5))
sns.histplot(df_clean['sepal length (cm)'], bins=20, kde=True, color='skyblue')
plt.title('Distribution of Sepal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Frequency')
plt.show()

# Scatter plot: sepal length vs petal length
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df_clean, x='sepal length (cm)', y='petal length (cm)', hue='species', palette='deep')
plt.title('Sepal Length vs Petal Length by Species')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.show()

