import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import matplotlib.pyplot as plt
import pandas as pd
data = pd.read_csv('/home/brian/Documents/python/Project1/student_scores.csv')
print(data.head())
#print(data.shape)
#get some stats based on the data
print(data.describe())

plt.scatter(data['Hours'], data['Scores'], color='green')
plt.xlabel('Hours Studied')
plt.ylabel('Scores Obtained')
plt.title('Hours vs Scores')
plt.show()
x=data[['Hours']].values
y=data['Scores'].values

x_train, x_test, y_train, y_test=train_test_split(x,y, test_size=0.2, random_state=42)


model=LinearRegression()
model.fit(x_train, y_train)


# display model parameter
print("\n--- MODEL PARAMETERS ---")
print(f"Intercept: {model.intercept_}")
print(f"Coefficient: {model.coef_[0]}")

plt.scatter(x_train, y_train, color='blue', label='Training Data')
plt.plot(x_train, model.predict(x_train), color='red', label='Regression Line')
plt.xlabel('Hours Studied')
plt.ylabel('Scores Obtained')
plt.legend()
plt.show()

y_pred=model.predict(x_test)


print("\n--- MODEL EVALUATION ---")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))


hours = [[9.26]]
predicted_score = model.predict(hours)
print(f"\nPredicted Score for 9.26 hours of study: {predicted_score[0]:.2f}")