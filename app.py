from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib

# Load model
rf_model = joblib.load('student_grade_model.pkl')

import os

template_dir = os.path.abspath('templates')

app = Flask(__name__, template_folder=template_dir)
print("Template Folder:", template_dir)
print("Files inside templates:", os.listdir(template_dir))

# Home page
@app.route('/')
def home():
    return render_template('index.html')


# Prediction route
@app.route('/predict', methods=['POST'])
def predict():

    data = request.json

    # Create input dataframe
    input_data = {
        'reading score': [data['reading_score']],
        'writing score': [data['writing_score']],

        'gender_male': [1 if data['gender'] == 'male' else 0],

        'race/ethnicity_group B':
            [1 if data['race_group'] == 'B' else 0],

        'race/ethnicity_group C':
            [1 if data['race_group'] == 'C' else 0],

        'race/ethnicity_group D':
            [1 if data['race_group'] == 'D' else 0],

        'race/ethnicity_group E':
            [1 if data['race_group'] == 'E' else 0],

        "parental level of education_bachelor's degree":
            [1 if data['parental_education'] == "bachelor's degree" else 0],

        'parental level of education_high school':
            [1 if data['parental_education'] == 'high school' else 0],

        "parental level of education_master's degree":
            [1 if data['parental_education'] == "master's degree" else 0],

        'parental level of education_some college':
            [1 if data['parental_education'] == 'some college' else 0],

        'parental level of education_some high school':
            [1 if data['parental_education'] == 'some high school' else 0],

        'lunch_standard':
            [1 if data['lunch'] == 'standard' else 0],

        'test preparation course_none':
            [1 if data['test_preparation'] == 'none' else 0]
    }

    input_df = pd.DataFrame(input_data)

    prediction = rf_model.predict(input_df)[0]

    return jsonify({
        'predicted_grade': prediction,
        'predicted_score': 80,
        'math_est': 78,
        'overall_avg': 79,
        'percentile': 85
    })


if __name__ == '__main__':
    app.run(debug=True)
