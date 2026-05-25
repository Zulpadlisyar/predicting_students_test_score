# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor


# LOAD DATASET
train_df = pd.read_csv("dataset/train.csv")
test_df = pd.read_csv("dataset/test.csv")

train_df.head()
train_df.info()
train_df.describe()
train_df.isnull().sum()

# DATA Visualization

# Histogram of exam scores
plt.figure(figsize=(10, 8))
sns.histplot(train_df["exam_score"], bins=30, kde=True)
plt.title("Distribution of Exam Scores")
plt.show()

# Boxplot of exam scores
plt.figure(figsize=(10, 8))

sns.boxplot(x=train_df["exam_score"])
plt.title("Boxplot of Exam Scores")
plt.show()

# Heatmap of correlations
numeric_df = train_df.select_dtypes(include=[np.number])
plt.figure(figsize=(12, 10))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")

plt.title("Correlation Heatmap")
plt.show()

categorical_cols = train_df.select_dtypes(include=["object", "string"]).columns

le = LabelEncoder()

for col in categorical_cols:
    train_df[col] = le.fit_transform(train_df[col])
    test_df[col] = le.transform(test_df[col])

# Split the data into features and target variable  
x = train_df.drop(["id", "exam_score"], axis=1)
y = train_df["exam_score"]

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

# Train the Random Forest Regressor

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

validation_predictions = model.predict(X_test)
mse = mean_squared_error(y_test, validation_predictions)
print(f"Mean Squared Error: {mse}")

model.fit(x, y)

X_test = test_df.drop("id", axis=1)
test_predictions = model.predict(X_test)

submission_df = pd.DataFrame({"id": test_df["id"], "exam_score": test_predictions})
submission_df.to_csv("submission.csv", index=False)



