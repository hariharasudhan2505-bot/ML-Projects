# Weather Temperature Prediction using Machine Learning
# Linear Regression Model

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

# Sample Weather Dataset
data = {
    'Day': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Temperature': [30, 32, 31, 35, 36, 38, 40, 39, 41, 42]
}

# Create DataFrame
df = pd.DataFrame(data)

# Input and Output
X = df[['Day']]
y = df['Temperature']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

# Predict Test Data
y_pred = model.predict(X_test)

# Accuracy Check
error = mean_absolute_error(y_test, y_pred)

print("Mean Absolute Error:", error)

# Predict Future Temperature
future_day = [[11]]
future_temp = model.predict(future_day)

print("Predicted Temperature for Day 11:", future_temp[0])

# Graph
plt.scatter(X, y, color='blue', label='Actual Temperature')
plt.plot(X, model.predict(X), color='red', label='Prediction Line')

plt.xlabel("Day")
plt.ylabel("Temperature")
plt.title("Weather Temperature Prediction")
plt.legend()

plt.show()