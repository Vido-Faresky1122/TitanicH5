from flask import Flask, request, jsonify, render_template, send_file
from joblib import load
import numpy as np
import pandas as pd

app = Flask(__name__,  template_folder='.')

model = load("kneighbors.joblib")
scaler = load("scaler.joblib")
Embarked_encoder = load("Embarked_encoder.joblib")
Sex_encoder = load("Sex_encoder.joblib")

feature_order = [
    'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked'
]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/style.css')
def css():
    return send_file('style.css', mimetype='text/css')

@app.route('/predict', methods=["POST"])
def predict():
    try :
        data_request = request.get_json()
        
        missing = [col for col in feature_order if col not in data_request]
        if missing :
            return jsonify({
                "status": "error",
                "message": f"Missing input fields: {', '.join(missing)}"
            }), 400
        
        numeric_fields = [
            'Pclass', 'Age', 'SibSp', 'Parch', 'Fare'
        ]
        for field in numeric_fields:
            if not isinstance(data_request[field], (int, float)):
                return jsonify({
                    "status": "error",
                    "message": f"Field '{field}' must be a number (int or float)."
                }), 400
                
        allowed_sex = ['male', 'female']
        allowed_embarked = ['C', 'Q', 'S']
        
        if data_request['Sex'] not in allowed_sex:
            return jsonify({
                "status": "error",
                "message": f"Sex must be one of the following values: {', '.join(allowed_sex)}"
            }), 400
            
        if data_request['Embarked'] not in allowed_embarked:
            return jsonify({
                "status": "error",
                "message": f"Embarked must be one of the following values: {', '.join(allowed_embarked)}"
            }), 400
            
        data_frame = pd.DataFrame([data_request], columns=feature_order)

        data_frame["Sex"] = Sex_encoder.transform(data_frame["Sex"])
        data_frame["Embarked"] = Embarked_encoder.transform(data_frame["Embarked"])
        
        scaled = scaler.transform(data_frame)
        
        prediction = model.predict(scaled)[0]
        probability = model.predict_proba(scaled)[0][1]
        
        return jsonify({
            "status": "success",
            "message": "Success to predict chance to survive",
            'prediction': int(prediction),
            'probability_survival': round(float(probability), 3)
        })
    except Exception as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        })


if __name__ == '__main__':  
   app.run(host='0.0.0.0', port=80)