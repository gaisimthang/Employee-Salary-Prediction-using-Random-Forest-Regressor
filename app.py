from flask import Flask, request, render_template
import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pandas as pd

# Initialize Flask app
app = Flask(__name__)

# Load trained model
model = joblib.load("best_salary_model.pkl")

# Define mappings for categorical features
gender_map = {"Male": 1, "Female": 0}
education_map = {
    "High School": 0,
    "Bachelor's": 1,
    "Master's": 2,
    "PhD": 3
}

# Load dataset to get all job titles
salary_data = pd.read_csv("salary_data.csv")   # adjust path to your dataset
job_titles = salary_data['Job Title'].unique().tolist()

# Fit encoder on all job titles
job_encoder = LabelEncoder()
job_encoder.fit(job_titles)

@app.route('/')
def home():
    # Pass job_titles to HTML template for dropdown
    return render_template('index.html', job_titles=job_titles)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract form values (not JSON)
        age = float(request.form['age'])
        experience = float(request.form['experience'])
        gender = request.form['gender']          # "Male" / "Female"
        education = request.form['degree']       # "Bachelor's", "Master's", etc.
        job_title = request.form['job_title']    # selected job title

        # Map categorical values
        gender_encoded = gender_map.get(gender, 0)
        education_encoded = education_map.get(education, 0)
        job_id = job_encoder.transform([job_title])[0]

        # Prepare input for model
        input_features = np.array([[age, gender_encoded, education_encoded, experience, job_id]])

        # Predict salary
        prediction = model.predict(input_features)[0]

        return render_template(
            'index.html',
            job_titles=job_titles,
            prediction_text=f"💰 Predicted Salary: ₹{round(float(prediction), 2)}"
        )

    except Exception as e:
        return render_template(
            'index.html',
            job_titles=job_titles,
            prediction_text=f"Error: {str(e)}"
        )

if __name__ == "__main__":
    app.run(debug=True)
