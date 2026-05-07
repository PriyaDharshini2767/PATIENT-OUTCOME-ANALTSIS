from flask import Flask, render_template, request, jsonify, redirect, url_for, send_file
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from models import db, Admin, Patient
import joblib
import pandas as pd
import numpy as np
import os
import csv
from fpdf import FPDF
from datetime import datetime

app = Flask(__name__)
app.config['SECRET_KEY'] = 'medical-secure-key-2024'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///healthcare.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Load ML Model and Encoders
MODEL_PATH = 'data/outcome_model.joblib'
ENCODER_PATH = 'data/encoders.joblib'

def load_ml_assets():
    if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH):
        return joblib.load(MODEL_PATH), joblib.load(ENCODER_PATH)
    return None, None

@login_manager.user_loader
def load_user(user_id):
    return Admin.query.get(int(user_id))

# --- Routes ---

@app.route('/')
@login_required
def dashboard():
    return render_template('dashboard.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = Admin.query.filter_by(username=username).first()
        if user and user.password == password: # In production, use hashed passwords
            login_user(user)
            return redirect(url_for('dashboard'))
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/records')
@login_required
def records():
    return render_template('records.html')

@app.route('/predict_page')
@login_required
def predict_page():
    return render_template('predict.html')

# --- API Endpoints ---

@app.route('/api/stats')
@login_required
def get_stats():
    patients = Patient.query.all()
    total = len(patients)
    if total == 0:
        return jsonify({
            'total_patients': 0,
            'icu_rate': 0,
            'mortality_rate': 0,
            'avg_cost': 0,
            'satisfaction': 0
        })
    
    icu_count = len([p for p in patients if p.icu_admission])
    deceased_count = len([p for p in patients if p.outcome == 'Deceased'])
    avg_cost = sum([p.treatment_cost for p in patients]) / total
    
    return jsonify({
        'total_patients': total,
        'icu_rate': round((icu_count / total) * 100, 1),
        'mortality_rate': round((deceased_count / total) * 100, 1),
        'avg_cost': round(avg_cost, 2),
        'satisfaction': 85 # Dummy static value for now
    })

@app.route('/api/patients', methods=['GET', 'POST'])
@login_required
def manage_patients():
    if request.method == 'POST':
        data = request.json
        new_patient = Patient(
            name=data['name'],
            age=data['age'],
            gender=data['gender'],
            department=data['department'],
            severity=data['severity'],
            icu_admission=data['icu_admission'],
            length_of_stay=data['length_of_stay'],
            treatment_cost=data['treatment_cost'],
            outcome=data.get('outcome'),
            prediction_risk=data.get('prediction_risk')
        )
        db.session.add(new_patient)
        db.session.commit()
        return jsonify(new_patient.to_dict())
    
    patients = Patient.query.order_by(Patient.created_at.desc()).all()
    return jsonify([p.to_dict() for p in patients])

@app.route('/api/patients/<int:id>', methods=['PUT', 'DELETE'])
@login_required
def update_delete_patient(id):
    patient = Patient.query.get_or_404(id)
    if request.method == 'DELETE':
        db.session.delete(patient)
        db.session.commit()
        return jsonify({'message': 'Deleted'})
    
    data = request.json
    for key, value in data.items():
        setattr(patient, key, value)
    db.session.commit()
    return jsonify(patient.to_dict())

@app.route('/api/predict', methods=['POST'])
@login_required
def predict():
    model, encoders = load_ml_assets()
    if not model:
        return jsonify({'error': 'Model not trained'}), 500
    
    data = request.json
    try:
        # Prepare input for model
        input_data = pd.DataFrame([{
            'Age': int(data['age']),
            'Gender': encoders['gender'].transform([data['gender']])[0],
            'Department': encoders['dept'].transform([data['department']])[0],
            'Severity': encoders['severity'].transform([data['severity']])[0],
            'ICU_Admission': 1 if data['icu_admission'] else 0,
            'Length_of_Stay': int(data['length_of_stay']),
            'Treatment_Cost': float(data['treatment_cost'])
        }])
        
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        
        outcome_label = encoders['outcome'].inverse_transform([prediction])[0]
        risk_percentage = round(float(np.max(probabilities)) * 100, 2)
        
        return jsonify({
            'outcome': outcome_label,
            'risk_percentage': risk_percentage,
            'all_probabilities': {encoders['outcome'].inverse_transform([i])[0]: round(float(p)*100, 2) for i, p in enumerate(probabilities)}
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/export/csv')
@login_required
def export_csv():
    patients = Patient.query.all()
    file_path = 'data/patients_export.csv'
    with open(file_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['ID', 'Name', 'Age', 'Gender', 'Department', 'Severity', 'ICU', 'LoS', 'Cost', 'Outcome', 'Risk'])
        for p in patients:
            writer.writerow([p.id, p.name, p.age, p.gender, p.department, p.severity, p.icu_admission, p.length_of_stay, p.treatment_cost, p.outcome, p.prediction_risk])
    return send_file(file_path, as_attachment=True)

@app.route('/export/pdf')
@login_required
def export_pdf():
    patients = Patient.query.all()
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(190, 10, "Patient Outcome Report", 0, 1, 'C')
    pdf.ln(10)
    
    pdf.set_font("Arial", 'B', 10)
    pdf.cell(30, 10, "Name", 1)
    pdf.cell(15, 10, "Age", 1)
    pdf.cell(30, 10, "Dept", 1)
    pdf.cell(30, 10, "Outcome", 1)
    pdf.cell(20, 10, "Risk %", 1)
    pdf.cell(30, 10, "Cost", 1)
    pdf.ln()
    
    pdf.set_font("Arial", '', 9)
    for p in patients:
        pdf.cell(30, 10, str(p.name)[:15], 1)
        pdf.cell(15, 10, str(p.age), 1)
        pdf.cell(30, 10, str(p.department), 1)
        pdf.cell(30, 10, str(p.outcome), 1)
        pdf.cell(20, 10, f"{p.prediction_risk}%", 1)
        pdf.cell(30, 10, f"${p.treatment_cost:.2f}", 1)
        pdf.ln()
    
    pdf_path = 'data/patients_report.pdf'
    pdf.output(pdf_path)
    return send_file(pdf_path, as_attachment=True)

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        # Create a default admin if none exists
        if not Admin.query.filter_by(username='admin').first():
            admin = Admin(username='admin', password='password123')
            db.session.add(admin)
            db.session.commit()
    app.run(debug=True)
