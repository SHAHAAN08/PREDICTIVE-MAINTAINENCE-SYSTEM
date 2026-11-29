
import pandas as pd
import joblib

# 1. Load trained XGBoost pipeline
model = joblib.load("machine_failure_model.pkl")

# 2. Create new testing data
new_data = pd.DataFrame({
    "Type": ["M", "L", "H", "M", "L",
             "H", "M", "L", "H", "M"],

    "Air temperature [K]": [
        298.1, 298.2, 300.5, 301.2, 302.5,
        299.5, 303.0, 297.5, 300.0, 301.0
    ],

    "Process temperature [K]": [
        308.6, 308.7, 310.8, 311.5, 312.8,
        309.8, 313.2, 307.9, 310.2, 311.0
    ],

    "Rotational speed [rpm]": [
        1551, 1408, 1800, 1250, 1350,
        2200, 1200, 1600, 1450, 2000
    ],

    "Torque [Nm]": [
        42.8, 46.3, 25.5, 65.0, 70.0,
        15.0, 72.0, 38.0, 50.0, 20.0
    ],

    "Tool wear [min]": [
        0, 3, 35, 180, 220,
        210, 240, 80, 250, 120
    ]
})

# 3. Make predictions
predictions = model.predict(new_data)

# 4. Get failure probabilities
probabilities = model.predict_proba(new_data)[:, 1]

# 5. Create result DataFrame
results = new_data.copy()

results["Predicted_Failure"] = predictions
results["Failure_Probability"] = probabilities.round(4)

results["Status"] = results["Predicted_Failure"].map({
    0: "No Machine Failure",
    1: "Machine Failure"
})

# 6. Display results
print("\nXGBoost Machine Failure Predictions")
print("=" * 60)

print(results.to_string(index=False))

# 7. Save predictions
results.to_csv("machine_failure_predictions.csv", index=False)

print("\nPredictions saved successfully!")
