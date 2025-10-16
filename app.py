from flask import Flask, request, render_template
import numpy as np
import joblib

app = Flask(__name__)

# Load model, scaler, and label encoder
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
le = joblib.load("label_encoder.pkl")

# Features excluding the removed ones
BASE_FEATURES = ['VisITedResources', 'raisedhands', 'AnnouncementsView', 'Discussion']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get base numeric features
        inputs = [float(request.form[f]) for f in BASE_FEATURES]

        # Handle the absence dropdown
        absence = request.form['StudentAbsenceDays']
        if absence == 'Above-7':
            StudentAbsenceDays_Above_7 = 1
            StudentAbsenceDays_Under_7 = 0
        elif absence == 'Under-7':
            StudentAbsenceDays_Above_7 = 0
            StudentAbsenceDays_Under_7 = 1
        else:
            raise ValueError("Invalid absence value selected.")

        # Append the encoded absence features
        inputs.extend([StudentAbsenceDays_Above_7, StudentAbsenceDays_Under_7])

        # Scale and predict
        inputs_scaled = scaler.transform([inputs])
        prediction = model.predict(inputs_scaled)[0]
        class_label = le.inverse_transform([prediction])[0]

        return render_template('index.html', prediction_text=f"Performance: {class_label}")

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {e}")

if __name__ == '__main__':
    app.run(debug=True)
