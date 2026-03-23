from flask import Flask, request, jsonify, render_template
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model
model = pickle.load(open("sleep_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
   
        # get values from frontend
        age = int(data["age"])
        gender = int(data["gender"])
        sleep_duration = float(data["sleep_duration"])
        stress_level = float(data["stress_level"])
        heart_rate = float(data["heart_rate"])
        daily_steps = float(data["daily_steps"])

        # default values - Realistic patterns from training data
        occupation = 0
        bmi_category = 0
        
        # Model learned Insomnia as: Normal sleep (5.9-6.5h) + high stress (7-8) + low quality + elevated BP
        # For SHORT sleep (<5h): likely Sleep Apnea
        # For LONG sleep (>7h): likely No Disorder or Insomnia if very stressed
        
        if sleep_duration < 5:
            # Short sleep = Sleep Apnea pattern
            quality_sleep = max(1, int(sleep_duration))  # Very low quality
            physical_activity = 30  # Low activity
            systolic_bp = 135 + int(stress_level * 2)
        elif sleep_duration < 6.5:
            # Moderate sleep (5-6.5h): Insomnia territory but depends on stress
            # Actual Insomnia cases had stress 7-8
            if stress_level > 7:  # HIGH stress = Insomnia pattern
                quality_sleep = max(3, 5 - int(stress_level / 2))  # Low quality
                physical_activity = max(25, 45 - int(stress_level * 3))
                systolic_bp = 135 + int(stress_level)  # Elevated BP
            else:  # Moderate stress = might be OK
                quality_sleep = max(6, 8 - int(stress_level / 3))  # Better quality
                physical_activity = max(40, 55 - int(stress_level * 2))
                systolic_bp = 120 + int(stress_level * 1.5)  # Moderate BP
        else:
            # Long sleep (>6.5h): likely good with good quality
            quality_sleep = max(6, 9 - int(stress_level / 2))  # Good quality
            physical_activity = max(45, 70 - int(stress_level * 2))
            systolic_bp = 115 + int(stress_level)  # Low-moderate BP
        
        # Calculate diastolic from systolic
        diastolic_bp = systolic_bp - 50
        diastolic_bp = min(100, max(70, diastolic_bp))
        systolic_bp = min(160, max(110, systolic_bp))

        # dataframe with feature names in CORRECT order (must match training data)
        features = pd.DataFrame([[
            gender,
            age,
            occupation,
            sleep_duration,
            quality_sleep,
            physical_activity,
            stress_level,
            bmi_category,
            heart_rate,
            daily_steps,
            systolic_bp,
            diastolic_bp
        ]],
        columns=[
            "Gender",
            "Age",
            "Occupation",
            "Sleep Duration",
            "Quality of Sleep",
            "Physical Activity Level",
            "Stress Level",
            "BMI Category",
            "Heart Rate",
            "Daily Steps",
            "Systolic_BP",
            "Diastolic_BP"
        ])

        prediction = model.predict(features)[0]

        return jsonify({"prediction": int(prediction)})

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)