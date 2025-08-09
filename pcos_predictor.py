# pcos_predictor.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings("ignore")

# Load dataset
df = pd.read_csv("pcos_infertility.csv")

# Fix inconsistent column names
df.columns = df.columns.str.strip()

# Drop unnecessary columns
df.drop(['Sl. No', 'Patient File No.'], axis=1, inplace=True)

# Fix inconsistent values (like 'a' in 'FSH' column if any)
df = df.replace('a', np.nan)
df = df.dropna()

# Convert all columns to float
df = df.astype(float)

# Separate features and target
X = df.drop('PCOS (Y/N)', axis=1)
y = df['PCOS (Y/N)']

# Normalize the features
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Create and train the neural network
model = MLPClassifier(hidden_layer_sizes=(20, 10), max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# -------- USER INPUT SECTION --------
print("\n--- PCOS Risk Predictor ---")
feature_names = X.columns.tolist()
user_input = []

for feature in feature_names:
    value = float(input(f"Enter value for {feature}: "))
    user_input.append(value)

# Normalize user input same as training
user_input_scaled = scaler.transform([user_input])

# Predict
prediction = model.predict(user_input_scaled)[0]

if prediction == 1:
    print("\n🔴 High Risk of PCOS (Predicted: YES)")
else:
    print("\n🟢 Low Risk of PCOS (Predicted: NO)")
