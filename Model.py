import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import load_iris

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

