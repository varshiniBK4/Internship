
# WEEK 1: PYTHON FOR MACHINE LEARNING

# Step 1: Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: NumPy Fundamentals
marks = np.array([75, 80, 65, 90, 85, 70, 95, 60])

print("NumPy Array:", marks)
print("Mean:", np.mean(marks))
print("Maximum:", np.max(marks))
print("Minimum:", np.min(marks))
print("Standard Deviation:", np.std(marks))
print("Reshaped Array:\n", marks.reshape(2, 4))

# Step 3: Create Dataset using Pandas
data = {
    "Name": ["A", "B", "C", "D", "E", "F", "G", "H"],
    "Study_Hours": [2, 4, 3, 5, 6, 2, 7, 4],
    "Attendance": [70, 80, 75, 90, 95, 65, 98, 85],
    "Marks": [55, 70, 65, 80, 90, 50, 95, 75]
}

df = pd.DataFrame(data)

# Save and Load Dataset
df.to_csv("student_data.csv", index=False)
df = pd.read_csv("student_data.csv")

# Step 4: Data Inspection
print("\nFirst 5 Rows:\n", df.head())
print("\nLast 5 Rows:\n", df.tail())
print("\nDataset Information:")
df.info()

print("\nStatistics:\n", df.describe())
print("\nMissing Values:\n", df.isnull().sum())

# Step 5: Data Cleaning
df.drop_duplicates(inplace=True)
df.fillna(df.mean(numeric_only=True), inplace=True)

print("\nCleaned Dataset:\n", df)

# Step 6: Exploratory Data Analysis (EDA)
print("\nAverage Marks:", df["Marks"].mean())
print("Highest Marks:", df["Marks"].max())
print("Lowest Marks:", df["Marks"].min())

print("\nCorrelation:\n", df.corr(numeric_only=True))

# Step 7: Data Visualization

# Line Plot
plt.figure(figsize=(6, 4))
plt.plot(df["Name"], df["Marks"], marker="o")
plt.title("Student Marks")
plt.xlabel("Students")
plt.ylabel("Marks")
plt.show()

# Bar Plot
plt.figure(figsize=(6, 4))
sns.barplot(x="Name", y="Marks", data=df)
plt.title("Marks Comparison")
plt.show()

# Scatter Plot
plt.figure(figsize=(6, 4))
sns.scatterplot(x="Study_Hours", y="Marks", data=df)
plt.title("Study Hours vs Marks")
plt.show()

# Histogram
plt.figure(figsize=(6, 4))
sns.histplot(df["Marks"], bins=5, kde=True)
plt.title("Marks Distribution")
plt.show()

# Heatmap
plt.figure(figsize=(6, 4))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

print("\nWEEK 1 COMPLETED SUCCESSFULLY!")
