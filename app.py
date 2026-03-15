from flask import Flask, render_template, request, jsonify

import numpy as np
import joblib

app = Flask(__name__)

# Load model and scaler
model = joblib.load('laptop_price_model.pkl')
scaler = joblib.load('scaler.pkl')

# Lists for categorical mapping (as per your streamlit logic)
brand_list = ['Acer', 'Apple', 'Asus', 'Dell', 'HP', 'Lenovo']
core_list = ['i3', 'i5', 'i7', 'Ryzen 5', 'Ryzen 7']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        actual_p = float(request.form['actual_p'])
        brand_sel = request.form['brand']
        core_sel = request.form['core']
        saving_p = float(request.form['saving_p'])
        ram_val = int(request.form['ram'])
        storage_val = int(request.form['storage'])

        brand_idx = brand_list.index(brand_sel)
        core_idx = core_list.index(core_sel)

        features = np.array([[actual_p, brand_idx, core_idx, saving_p, ram_val, storage_val]])
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]

        return render_template('index.html', prediction_text=f'₹ {prediction:,.2f}')
    except Exception as e:
        return render_template('index.html', prediction_text="Error in Input or Model")

if __name__ == "__main__":
    app.run(debug=True)