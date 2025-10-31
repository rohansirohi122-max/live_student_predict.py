import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt

# Training data (sample)
data = {
    'Attendance': [80, 60, 85, 90, 40, 55, 95, 30, 70, 65],
    'Marks': [75, 50, 82, 88, 35, 60, 92, 25, 68, 55],
    'Assignments': [8, 5, 9, 10, 3, 6, 10, 2, 7, 5],
    'Result': ['Pass', 'Fail', 'Pass', 'Pass', 'Fail', 'Fail', 'Pass', 'Fail', 'Pass', 'Fail']
}

df = pd.DataFrame(data)

# Train model
X = df[['Attendance', 'Marks', 'Assignments']]
y = df['Result']
model = DecisionTreeClassifier()
model.fit(X, y)

# === USER INPUT ===
print("\n🔹 STUDENT PERFORMANCE PREDICTOR 🔹")
att = int(input("Enter Attendance (%): "))
marks = int(input("Enter Marks (%): "))
assign = int(input("Enter Number of Assignments Submitted (out of 10): "))

# Predict
prediction = model.predict([[att, marks, assign]])
print("\n🎯 Prediction:", prediction[0])

# === OPTIONAL CHART ===
plt.bar(['Attendance', 'Marks', 'Assignments'], [att, marks, assign])
plt.title(f'Performance Overview - {prediction[0]}')
plt.ylim(0, 100)
plt.show()
