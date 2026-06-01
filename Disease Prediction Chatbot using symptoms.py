# Disease Prediction Chatbot using Machine Learning

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# Sample Dataset
data = {
    'fever': [1, 1, 0, 1, 0, 1],
    'cough': [1, 1, 1, 0, 0, 1],
    'headache': [1, 0, 1, 1, 0, 0],
    'fatigue': [1, 1, 1, 0, 0, 1],
    'disease': ['Flu', 'Cold', 'Migraine', 'Flu', 'Healthy', 'Cold']
}

# Create DataFrame
df = pd.DataFrame(data)

# Features and Target
X = df.drop('disease', axis=1)
y = df['disease']

# Encode Disease Labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Chatbot Function
def chatbot():
    print("=== Disease Prediction Chatbot ===")
    print("Answer with yes or no")
    
    fever = input("Do you have fever? ").lower()
    cough = input("Do you have cough? ").lower()
    headache = input("Do you have headache? ").lower()
    fatigue = input("Do you feel fatigue? ").lower()

    # Convert yes/no to 1/0
    symptoms = [[
        1 if fever == 'yes' else 0,
        1 if cough == 'yes' else 0,
        1 if headache == 'yes' else 0,
        1 if fatigue == 'yes' else 0
    ]]

    # Predict Disease
    prediction = model.predict(symptoms)
    disease = label_encoder.inverse_transform(prediction)

    print("\nPredicted Disease:", disease[0])

# Run Chatbot
chatbot()