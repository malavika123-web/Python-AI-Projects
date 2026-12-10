import pandas as pd
from sklearn.linear_model import LinearRegression

# 1. Create a small dataset using Pandas (no square brackets needed!)
data = {
    'Study_Hours': list(range(1, 9)),
    'Attendance': list(range(60, 100, 5)),
    'Exam_Score': list(range(45, 101, 7))[:8]
}
df = pd.DataFrame(data)

# 2. Separate inputs (X) and the target we want to predict (y)
X = df[['Study_Hours', 'Attendance']]
y = df['Exam_Score']

# 3. Create and train the scikit-learn model
model = LinearRegression()
model.fit(X, y)

# 4. Predict a new student's exam score!
new_hours = 6.5
new_attendance = 88
predicted_score = model.predict([[new_hours, new_attendance]])

print(f"Predicted Exam Score: {predicted_score[0]:.2f}%")
