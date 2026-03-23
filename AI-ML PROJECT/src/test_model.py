import pickle
import pandas as pd

# Load model
model = pickle.load(open('sleep_model.pkl', 'rb'))

print("Model Type:", type(model))
print("Model Classes:", model.classes_)
print("Number of Features:", model.n_features_in_)
print("Feature Names:", model.feature_names_in_.tolist() if hasattr(model, 'feature_names_in_') else 'N/A')

# Test cases
test_cases = [
    {"name": "Your input (25, M, 8.5h, stress 1)", "values": [0,25,0,8.5,7,60,1,0,63,10000,125,80]},
    {"name": "Unhealthy (70, F, 2h, stress 10)", "values": [1,70,0,2,4,30,10,2,110,1000,140,90]},
    {"name": "Normal (40, M, 7h, stress 5)", "values": [0,40,0,7,7,60,5,1,75,5000,125,80]},
]

for test in test_cases:
    features = pd.DataFrame([test["values"]], columns=['Gender','Age','Occupation','Sleep Duration','Quality of Sleep','Physical Activity Level','Stress Level','BMI Category','Heart Rate','Daily Steps','Systolic_BP','Diastolic_BP'])
    pred = model.predict(features)[0]
    print(f"\n{test['name']}")
    print(f"Prediction: {pred} ({['None', 'Insomnia', 'Sleep Apnea'][int(pred)]})")
