import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report)

# Load Iris dataset
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target

# Dataset analysis

print("Dataset Analysis:")
print("First 5 rows of the dataset:")
print(df.head())

print("Last 5 rows of the dataset:")
print(df.tail())

print("Dataset shape:")
print(df.shape)

print("Number of rows:")
print(df.shape[0])

print("Number of columns:")
print(df.shape[1])

print("Data types of each column:")
print(df.info())

print("Number of missing values in each column:")
print(df.isnull().sum())

print("Number of duplicated rows:")
print(df.duplicated().sum())

print("Statistical summary of the dataset:")
print(df.describe())

print("Dataset feature names:")
print(iris.feature_names)

print("Dataset target names:")
print(iris.target_names)

# target and features

X = df.drop("species", axis=1)

# Target variable

y = df["species"]

print("\nUNIQUE TARGET VALUES")
print(y.unique())

print("\nTHIS IS A CLASSIFICATION PROBLEM")
print("Because the target variable contains categories.")
print("0 = Setosa")
print("1 = Versicolor")
print("2 = Virginica")

#train test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING DATA SHAPE")
print(X_train.shape)

print("\nTESTING DATA SHAPE")
print(X_test.shape)

#standardization

Scaler = StandardScaler()

X_train_scaled = Scaler.fit_transform(X_train)

X_test_scaled = Scaler.transform(X_test)

# Models

models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier()
}

# Train and evaluate each model

results = []

for model_name, model in models.items():
    
    print("\n" + "=" * 50)
    print(f"Training and Evaluating {model_name}")
    print("=" * 50)
    
    # Train the model
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    
    # calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    precision = precision_score(y_test, y_pred, average="weighted")
    recall = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")
    
    # Store results
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })
    
    # Print evaluation metrics
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    # confusion matrix
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))
    
    