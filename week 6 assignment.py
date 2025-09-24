# Task: Data Analysis & Visualization using the Iris dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -------------------------
# Step 1: Load the dataset
# -------------------------
try:
    iris = load_iris()
    df = pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    )
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)

    print("Dataset loaded successfully!\n")
    print(df.head())
except Exception as e:
    print(f"Error loading dataset: {e}")

# -------------------------
# Step 2: Basic Statistics
# -------------------------
print("\n--- Basic Statistics ---")
print(df.describe())   # mean, std, min, max, quartiles

# -------------------------
# Step 3: Grouping Analysis
# -------------------------
print("\n--- Mean values per species ---")
group_means = df.groupby("species").mean()
print(group_means)

# -------------------------
# Step 4: Interesting Findings
# -------------------------
# - Iris-virginica generally has the largest petal/sepal measurements
# - Iris-setosa has the smallest values, especially petal length/width
# - Clear separation in petal dimensions suggests strong classification feature

# -------------------------
# Task 3: Data Visualization
# -------------------------

# 1. Line Chart: Sepal length trends (just simulate as if index = time)
plt.figure(figsize=(8, 5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
plt.title("Line Chart: Sepal Length Trend")
plt.xlabel("Index (simulated time)")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart: Average petal length per species
plt.figure(figsize=(8, 5))
sns.barplot(x="species", y="petal length (cm)", data=df, estimator=np.mean, palette="Set2")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram: Distribution of Sepal Width
plt.figure(figsize=(8, 5))
plt.hist(df["sepal width (cm)"], bins=20, color="purple", alpha=0.7, edgecolor="black")
plt.title("Histogram: Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot: Sepal length vs Petal length
plt.figure(figsize=(8, 5))
sns.scatterplot(
    x="sepal length (cm)", 
    y="petal length (cm)", 
    hue="species", 
    style="species", 
    data=df,
    palette="Set1"
)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
