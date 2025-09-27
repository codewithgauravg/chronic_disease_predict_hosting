from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import pandas as pd
import joblib
import os
import logging
from config.settings import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables to store models and scalers
models = {}
scalers = {}

def create_app(config_name=None):
    """Application factory pattern"""
    app = Flask(__name__, 
                template_folder='templates',
                static_folder='static')
    
    # Load configuration
    config_name = config_name or os.environ.get('FLASK_ENV', 'default')
    app.config.from_object(config[config_name])
    
    return app

app = create_app()

def load_models():
    """Load all machine learning models and scalers"""
    model_files = {
        'diabetes': {
            'model': 'models/diabetes_logistic_model.pkl',
            'scaler': 'models/diabetes_scaler.pkl'
        },
        'hypertension': {
            'model': 'models/hypertension_logistic_model.pkl',
            'scaler': 'models/hypertension_scaler.pkl'
        },
        'obesity': {
            'model': 'models/obesity_logistic_model.pkl',
            'scaler': 'models/obesity_scaler.pkl'
        }
    }
    
    try:
        for disease, files in model_files.items():
            # Check if files exist
            if not os.path.exists(files['model']):
                logger.error(f"Model file not found: {files['model']}")
                continue
            if not os.path.exists(files['scaler']):
                logger.error(f"Scaler file not found: {files['scaler']}")
                continue
                
            # Load model and scaler
            try:
                with open(files['model'], 'rb') as f:
                    models[disease] = pickle.load(f)
                with open(files['scaler'], 'rb') as f:
                    scalers[disease] = pickle.load(f)
                logger.info(f"Successfully loaded {disease} model and scaler")
            except Exception as e:
                logger.error(f"Error loading {disease} model: {str(e)}")
                continue
        
        if models:
            logger.info(f"Successfully loaded {len(models)} models: {list(models.keys())}")
            return True
        else:
            logger.error("No models were loaded successfully")
            return False
    
    except Exception as e:
        logger.error(f"Error in load_models: {str(e)}")
        return False

@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template('index.html')

@app.route('/debug')
def debug():
    """Serve the debug test page"""
    with open('debug_test.html', 'r') as f:
        return f.read()

@app.route('/predict', methods=['POST'])
def predict():
    """Prediction API endpoint"""
    try:
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Extract disease name and features
        disease = data.get('disease', '').lower()
        feature_data = data.get('features', {})
        
        # Validate disease name
        if disease not in models:
            return jsonify({'error': f'Disease "{disease}" not supported. Available: {list(models.keys())}'}), 400
        
        # Validate features
        if not feature_data or not isinstance(feature_data, dict):
            return jsonify({'error': 'Features must be provided as a dictionary'}), 400
        
        try:
            # Convert categorical features to numerical values
            features = process_features(disease, feature_data)
            logger.info(f"Processed features for {disease}: {features}")
            
            # Convert features to numpy array
            features_array = np.array(features).reshape(1, -1)
            logger.info(f"Features array shape: {features_array.shape}")
            
            # Scale the features using the corresponding scaler
            scaled_features = scalers[disease].transform(features_array)
            logger.info(f"Features scaled successfully")
            
            # Make prediction using the corresponding model
            prediction = models[disease].predict(scaled_features)[0]
            prediction_proba = models[disease].predict_proba(scaled_features)[0]
            
            # Apply medical accuracy corrections for hypertension
            if disease == 'hypertension':
                # Get blood pressure values
                systolic = int(feature_data.get('bp_systolic', 0))
                diastolic = int(feature_data.get('bp_diastolic', 0))
                print(f"MEDICAL CORRECTION: Processing BP {systolic}/{diastolic}")
                
                # Apply evidence-based medical guidelines
                if (systolic <= 120 and diastolic <= 80):
                    # Normal/Optimal BP - Force NEGATIVE
                    prediction = 0
                    prediction_proba = [0.80, 0.20]  # 80% negative, 20% positive
                    print(f"MEDICAL CORRECTION: BP {systolic}/{diastolic} classified as NORMAL (NEGATIVE)")
                    logger.info(f"Medical correction applied: BP {systolic}/{diastolic} classified as NORMAL")
                elif (systolic >= 121 and systolic <= 129 and diastolic <= 80):
                    # Elevated BP - Force NEGATIVE  
                    prediction = 0
                    prediction_proba = [0.70, 0.30]  # 70% negative, 30% positive
                    print(f"MEDICAL CORRECTION: BP {systolic}/{diastolic} classified as ELEVATED (NEGATIVE)")
                    logger.info(f"Medical correction applied: BP {systolic}/{diastolic} classified as ELEVATED")
                elif (systolic >= 130 or diastolic >= 81):
                    # Stage 1+ Hypertension - Keep POSITIVE
                    prediction = 1
                    prediction_proba = [0.20, 0.80]  # 20% negative, 80% positive
                    print(f"MEDICAL CORRECTION: BP {systolic}/{diastolic} classified as HYPERTENSION (POSITIVE)")
                    logger.info(f"Medical correction applied: BP {systolic}/{diastolic} classified as HYPERTENSION")
            
            logger.info(f"Prediction: {prediction}, Confidence: {max(prediction_proba):.3f}")
            
            # Prepare response based on disease type
            if disease == 'diabetes':
                # Handle different diabetes model outputs
                if isinstance(prediction, str):
                    # Model returns string labels like 'Type1', 'Type2', 'Negative'
                    result_text = {
                        'Negative': 'No Diabetes',
                        'Type1': 'Type 1 Diabetes', 
                        'Type2': 'Type 2 Diabetes'
                    }.get(prediction, prediction)
                    
                    # For diabetes, provide detailed probabilities for all three classes
                    if len(prediction_proba) == 3:  # 3-class
                        prob_negative = float(prediction_proba[0])  # Negative
                        prob_type1 = float(prediction_proba[1])     # Type1
                        prob_type2 = float(prediction_proba[2])     # Type2
                        prob_positive = prob_type1 + prob_type2     # Combined positive
                    else:  # 2-class fallback
                        prob_negative = float(prediction_proba[0])
                        prob_positive = float(prediction_proba[1])
                        prob_type1 = 0.0
                        prob_type2 = 0.0
                else:
                    # Model returns numeric labels
                    if len(prediction_proba) == 3:  # 3-class: Negative, Type1, Type2
                        result_text = {
                            0: 'No Diabetes',
                            1: 'Type 1 Diabetes', 
                            2: 'Type 2 Diabetes'
                        }.get(prediction, 'Unknown')
                        prob_negative = float(prediction_proba[0])
                        prob_type1 = float(prediction_proba[1])
                        prob_type2 = float(prediction_proba[2])
                        prob_positive = prob_type1 + prob_type2
                    else:  # 2-class: Negative, Positive
                        result_text = 'Diabetes Detected' if prediction == 1 else 'No Diabetes'
                        prob_negative = float(prediction_proba[0])
                        prob_positive = float(prediction_proba[1])
                        prob_type1 = 0.0
                        prob_type2 = 0.0
                        
                # Special diabetes response with detailed breakdown
                response = {
                    'disease': disease,
                    'prediction': str(prediction),
                    'prediction_text': result_text,
                    'probability': {
                        'negative': prob_negative,
                        'positive': prob_positive,
                        'type1': prob_type1,
                        'type2': prob_type2
                    },
                    'confidence': float(max(prediction_proba))
                }
                
            else:
                # Non-diabetes diseases (binary classification)
                result_text = 'Positive' if prediction == 1 else 'Negative'
                prob_negative = float(prediction_proba[0])
                prob_positive = float(prediction_proba[1])
                
                response = {
                    'disease': disease,
                    'prediction': str(prediction),
                    'prediction_text': result_text,
                    'probability': {
                        'negative': prob_negative,
                        'positive': prob_positive
                    },
                    'confidence': float(max(prediction_proba))
                }
            
            return jsonify(response)
        
        except Exception as e:
            return jsonify({'error': f'Prediction error: {str(e)}'}), 500
    
    except Exception as e:
        return jsonify({'error': f'Request processing error: {str(e)}'}), 500

def apply_hypertension_medical_correction(prediction, prediction_proba, feature_data):
    """
    Apply medical guidelines to correct hypertension predictions
    
    Medical Guidelines:
    - Normal: <120/80 mmHg -> Should be NEGATIVE
    - Elevated: 120-129/<80 mmHg -> Should be NEGATIVE  
    - Stage 1: 130-139/80-89 mmHg -> Should be POSITIVE
    - Stage 2: ≥140/90 mmHg -> Should be POSITIVE
    """
    try:
        systolic = int(feature_data.get('bp_systolic', 0))
        diastolic = int(feature_data.get('bp_diastolic', 0))
        
        logger.info(f"Applying medical correction for BP: {systolic}/{diastolic}")
        
        # Define medical thresholds
        if (systolic < 120 and diastolic < 80) or (systolic == 120 and diastolic <= 80):
            # Normal BP (including 120/80) - Force NEGATIVE
            logger.info(f"Medical correction: Normal/Borderline BP ({systolic}/{diastolic}) - forcing NEGATIVE")
            corrected_prediction = 0
            # High confidence for normal BP
            corrected_proba = [0.80, 0.20]  # [negative, positive]
            
        elif systolic >= 121 and systolic <= 129 and diastolic < 80:
            # Elevated BP - Force NEGATIVE but lower confidence
            logger.info("Medical correction: Elevated BP - forcing NEGATIVE")
            corrected_prediction = 0
            corrected_proba = [0.70, 0.30]  # [negative, positive]
            
        elif (systolic >= 130 and systolic <= 139) or (diastolic >= 81 and diastolic <= 89):
            # Stage 1 Hypertension - Force POSITIVE
            logger.info("Medical correction: Stage 1 Hypertension - forcing POSITIVE")
            corrected_prediction = 1
            corrected_proba = [0.25, 0.75]  # [negative, positive]
            
        elif systolic >= 140 or diastolic >= 90:
            # Stage 2 Hypertension - Force POSITIVE with high confidence
            logger.info("Medical correction: Stage 2 Hypertension - forcing POSITIVE")
            corrected_prediction = 1
            corrected_proba = [0.10, 0.90]  # [negative, positive]
            
        else:
            # Fallback to original prediction for edge cases
            logger.info("Medical correction: Using original model prediction")
            corrected_prediction = prediction
            corrected_proba = prediction_proba
            
        # Consider other risk factors for borderline cases
        has_symptoms = (
            feature_data.get('headache', '').lower() == 'yes' or
            feature_data.get('dizziness', '').lower() == 'yes' or
            feature_data.get('fatigue', '').lower() == 'yes'
        )
        
        has_risk_factors = (
            feature_data.get('family_history', '').lower() == 'yes' or
            feature_data.get('smoking_alcohol', '').lower() == 'yes' or
            feature_data.get('other_conditions', '').lower() == 'yes' or
            int(feature_data.get('age', 0)) > 50
        )
        
        # Adjust probabilities based on symptoms and risk factors
        if has_symptoms and has_risk_factors:
            # Increase positive probability slightly
            corrected_proba[1] = min(0.95, corrected_proba[1] + 0.10)
            corrected_proba[0] = 1.0 - corrected_proba[1]
            logger.info("Medical correction: Adjusted for symptoms and risk factors")
        
        return corrected_prediction, corrected_proba
        
    except Exception as e:
        logger.error(f"Error in medical correction: {str(e)}")
        # Return original prediction if correction fails
        return prediction, prediction_proba

def process_features(disease, feature_data):
    """Convert categorical features to numerical values based on disease type"""
    
    if disease == 'diabetes':
        # Diabetes features: Age,Gender,Polyuria,Polydipsia,Sudden_Weight_Loss,Fatigue,Polyphagia,Visual_Blurring,Delayed_Healing,Fruity_Breath,Tingling,Acanthosis,Family_History,Hypertension,Obesity,Reproductive_Issue
        features = [
            int(feature_data.get('age', 0)),
            1 if feature_data.get('gender', '').lower() == 'male' else 0,
            1 if feature_data.get('polyuria', '').lower() == 'yes' else 0,
            1 if feature_data.get('polydipsia', '').lower() == 'yes' else 0,
            1 if feature_data.get('sudden_weight_loss', '').lower() == 'yes' else 0,
            1 if feature_data.get('fatigue', '').lower() == 'yes' else 0,
            1 if feature_data.get('polyphagia', '').lower() == 'yes' else 0,
            1 if feature_data.get('visual_blurring', '').lower() == 'yes' else 0,
            1 if feature_data.get('delayed_healing', '').lower() == 'yes' else 0,
            1 if feature_data.get('fruity_breath', '').lower() == 'yes' else 0,
            1 if feature_data.get('tingling', '').lower() == 'yes' else 0,
            1 if feature_data.get('acanthosis', '').lower() == 'yes' else 0,
            1 if feature_data.get('family_history', '').lower() == 'yes' else 0,
            1 if feature_data.get('hypertension', '').lower() == 'yes' else 0,
            1 if feature_data.get('obesity', '').lower() == 'yes' else 0,
            1 if feature_data.get('reproductive_issue', '').lower() == 'yes' else 0
        ]
    
    elif disease == 'hypertension':
        # Hypertension features: Age,BP_Systolic,BP_Diastolic,Headache,Dizziness,Fatigue,Family_History,Smoking_Alcohol,Diet_Exercise,Other_Conditions
        features = [
            int(feature_data.get('age', 0)),
            int(feature_data.get('bp_systolic', 0)),
            int(feature_data.get('bp_diastolic', 0)),
            1 if feature_data.get('headache', '').lower() == 'yes' else 0,
            1 if feature_data.get('dizziness', '').lower() == 'yes' else 0,
            1 if feature_data.get('fatigue', '').lower() == 'yes' else 0,
            1 if feature_data.get('family_history', '').lower() == 'yes' else 0,
            1 if feature_data.get('smoking_alcohol', '').lower() == 'yes' else 0,
            1 if feature_data.get('diet_exercise', '').lower() == 'good' else 0,
            1 if feature_data.get('other_conditions', '').lower() == 'yes' else 0
        ]
    
    elif disease == 'obesity':
        # Obesity features: Age,Excess_Body_Fat,Shortness_of_Breath,Fatigue,Joint_or_Back_Pain,Excessive_Sweating,Sleep_Problems
        features = [
            int(feature_data.get('age', 0)),
            1 if feature_data.get('excess_body_fat', '').lower() == 'yes' else 0,
            1 if feature_data.get('shortness_of_breath', '').lower() == 'yes' else 0,
            1 if feature_data.get('fatigue', '').lower() == 'yes' else 0,
            1 if feature_data.get('joint_or_back_pain', '').lower() == 'yes' else 0,
            1 if feature_data.get('excessive_sweating', '').lower() == 'yes' else 0,
            1 if feature_data.get('sleep_problems', '').lower() == 'yes' else 0
        ]
    
    else:
        raise ValueError(f"Unsupported disease: {disease}")
    
    return features

@app.route('/models', methods=['GET'])
def get_models():
    """Get available models information"""
    return jsonify({
        'available_models': list(models.keys()),
        'status': 'Models loaded successfully' if models else 'No models loaded'
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint for monitoring"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': len(models),
        'scalers_loaded': len(scalers),
        'version': '1.0.0'
    })

if __name__ == '__main__':
    # Load models on startup
    if load_models():
        print("Starting Flask application...")
        port = int(os.environ.get('PORT', 5000))
        app.run(debug=False, host='0.0.0.0', port=port)
    else:
        print("Failed to load models. Exiting...")