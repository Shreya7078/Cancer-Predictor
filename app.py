from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model & scaler
model = pickle.load(open('model_top5.pkl', 'rb'))
scaler = pickle.load(open('scaler_top5.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    top5_order = [
        'worst radius',
        'mean concave points',
        'worst concave points',
        'worst texture',
        'worst symmetry'
    ]

    data = {
        'worst radius': float(request.form['worst_radius']),
        'mean concave points': float(request.form['mean_concave_points']),
        'worst concave points': float(request.form['worst_concave_points']),
        'worst texture': float(request.form['worst_texture']),
        'worst symmetry': float(request.form['worst_symmetry'])
    }

    values = [data[f] for f in top5_order]

    final_input = scaler.transform([values])
    prediction = model.predict(final_input)[0]
    prob = model.predict_proba(final_input)[0]
    prob_malignant = prob[0] * 100     
    prob_benign = prob[1] * 100  

    result = "Malignant (Cancer Detected)" if prediction == 0 else "Benign (No Cancer)"

    return render_template("result.html", prediction=result, prob_malignant=prob_malignant, prob_benign=prob_benign)


if __name__ == '__main__':
    app.run(debug=True)
