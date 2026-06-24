import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("car data.csv")

print(df.head())

print("\nShape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

df["Car_Age"] = 2026 - df["Year"]

df = df.drop(
    ["Car_Name", "Year"],
    axis=1
)

print("\nUpdated Dataset:")
print(df.head())

plt.figure(figsize=(10,6))

sns.histplot(
    df["Selling_Price"],
    kde=True
)

plt.title(
    "Distribution of Car Selling Price"
)

plt.show()

plt.figure(figsize=(8,6))

sns.scatterplot(
    x="Present_Price",
    y="Selling_Price",
    data=df
)

plt.title(
    "Present Price vs Selling Price"
)

plt.show()

plt.figure(figsize=(8,6))

sns.boxplot(
    x="Fuel_Type",
    y="Selling_Price",
    data=df
)

plt.title(
    "Fuel Type vs Selling Price"
)

plt.show()

plt.figure(figsize=(8,6))

numeric=df.select_dtypes(
include="number"
)

sns.heatmap(
numeric.corr(),
annot=True,
cmap="coolwarm"
)

plt.title(
"Correlation Heatmap"
)

plt.show()


print(df.head())


plt.figure(figsize=(8,6))

sns.boxplot(
    x="Selling_type",
    y="Selling_Price",
    data=df
)

plt.title(
    "Selling Type vs Selling Price"
)

plt.show()

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


le=LabelEncoder()

df["Fuel_Type"]=le.fit_transform(
    df["Fuel_Type"]
)

df["Selling_type"]=le.fit_transform(
    df["Selling_type"]
)

df["Transmission"]=le.fit_transform(
    df["Transmission"]
)


X=df.drop(
    "Selling_Price",
    axis=1
)

y=df["Selling_Price"]

print("\nFeatures:")
print(X.head())


X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(
"\nTraining:",
X_train.shape
)

print(
"Testing:",
X_test.shape
)


model=LinearRegression()

model.fit(
    X_train,
    y_train
)

print(
"\nModel Trained Successfully"
)



pred=model.predict(
    X_test
)

score=r2_score(
    y_test,
    pred
)

print(
"\nR2 Score:",
round(score,2)
)

print("\nPROJECT COMPLETED SUCCESSFULLY")

print("\nInsights:")

print("- Present Price strongly affects Selling Price")

print("- Older cars generally have lower selling prices")

print("- Fuel type impacts vehicle resale value")

print("- Dealer sales show different pricing patterns")

print("- Model achieved good prediction performance")

print(f"- Final R2 Score: {round(score,2)}")

import pickle

pickle.dump(
    model,
    open(
        "car_price_model.pkl",
        "wb"
    )
)

print("Model Saved Successfully")

