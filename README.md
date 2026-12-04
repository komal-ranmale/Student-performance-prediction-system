
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Sample student dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 2, 5,
                    3, 7, 4, 6, 8, 1, 9, 5, 6, 3],
    'Attendance': [50, 55, 60, 65, 70, 75, 80, 90, 60, 75,
                   65, 85, 70, 80, 95, 45, 98, 72, 88, 58],
    'Previous_Marks': [40, 45, 50, 55, 60, 65, 70, 85, 48, 62,
                       52, 75, 58, 68, 90, 35, 95, 63, 78, 47],
    'Final_Marks': [35, 40, 45, 50, 58, 65, 72, 88, 42, 64,
                    48, 78, 55, 70, 92, 30, 96, 66, 82, 43]
}

df = pd.DataFrame(data)

# Input and output
X = df[['Study_Hours', 'Attendance', 'Previous_Marks']]
y = df['Final_Marks']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train machine learning model
model = LinearRegression()
model.fit(X_train, y_train)

# Model evaluation
predictions = model.predict(X_test)
error = mean_absolute_error(y_test, predictions)

print("Model trained successfully!")
print("Mean Absolute Error:", round(error, 2))

# Take student input
print("\nEnter Student Details")

hours = float(input("Study hours per day: "))
attendance = float(input("Attendance percentage: "))
previous = float(input("Previous marks: "))

# Predict performance
student = pd.DataFrame(
    [[hours, attendance, previous]],
    columns=['Study_Hours', 'Attendance', 'Previous_Marks']
)

result = model.predict(student)[0]

result = max(0, min(100, result))

print("\nPredicted Student Marks:", round(result, 2))

if result >= 75:
    print("Performance: Excellent")
elif result >= 50:
    print("Performance: Average")
else:
    print("Performance: Needs Improvement")
    # Student-performance-prediction-system
An AI/ML-based project designed to analyze student data and predict academic performance using machine learning techniques.
