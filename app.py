from flask import Flask, request, jsonify, render_template, send_from_directory
import pickle
import numpy as np
import os

app = Flask(__name__)

# Global variables to store models and scalers
models = {}
scalers = {}

def load_models():
    """Load all machine learning models and scalers"""
    try:
        # Load diabetes model and scaler
        with open('diabetes_logistic_model.pkl', 'rb') as f:
            models['diabetes'] = pickle.load(f)
        with open('diabetes_scaler.pkl', 'rb') as f:
            scalers['diabetes'] = pickle.load(f)
        
        # Load hypertension model and scaler
        with open('hypertension_logistic_model.pkl', 'rb') as f:
            models['hypertension'] = pickle.load(f)
        with open('hypertension_scaler.pkl', 'rb') as f:
            scalers['hypertension'] = pickle.load(f)
        
        # Load obesity model and scaler
        with open('obesity_logistic_model.pkl', 'rb') as f:
            models['obesity'] = pickle.load(f)
        with open('obesity_scaler.pkl', 'rb') as f:
            scalers['obesity'] = pickle.load(f)
        
        print("All models loaded successfully!")
        return True
    
    except Exception as e:
        print(f"Error loading models: {str(e)}")
        return False

@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template('index.html')

@app.route('/gaurav.png')
def serve_image():
    """Serve the gaurav.png image"""
    return send_from_directory('templates', 'gaurav.png')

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
            print(f"Processed features for {disease}: {features}")
            
            # Convert features to numpy array
            features_array = np.array(features).reshape(1, -1)
            print(f"Features array shape: {features_array.shape}")
            
            # Scale the features using the corresponding scaler
            scaled_features = scalers[disease].transform(features_array)
            print(f"Scaled features: {scaled_features}")
            
            # Make prediction using the corresponding model
            prediction = models[disease].predict(scaled_features)[0]
            prediction_proba = models[disease].predict_proba(scaled_features)[0]
            print(f"Prediction: {prediction}, Probabilities: {prediction_proba}")
            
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

if __name__ == '__main__':
    # Load models on startup
    if load_models():
        print("Starting Flask application...")
        app.run(debug=True, host='127.0.0.1', port=5000)
    else:
        print("Failed to load models. Exiting...")