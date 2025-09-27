# Chronic Disease Prediction System

## Overview
An AI-powered web application that predicts the risk of chronic diseases including Diabetes (Type 1 & Type 2), Hypertension, and Obesity using machine learning models. Built with Flask and featuring a modern, responsive web interface.

## Features
- **Multi-Disease Prediction**: Supports prediction for Diabetes, Hypertension, and Obesity
- **Real-time Analysis**: Instant predictions with confidence scores
- **Interactive UI**: Modern, responsive web interface with dark theme
- **Clinical Accuracy**: Machine learning models trained on medical datasets
- **Probability Breakdown**: Detailed probability analysis for each condition
- **Secure**: Data processing happens locally, ensuring privacy

## Supported Diseases

### 1. Diabetes Prediction
Predicts risk for Type 1 and Type 2 diabetes based on 16 clinical features:
- Age, Gender, Polyuria, Polydipsia, Sudden Weight Loss
- Fatigue, Polyphagia, Visual Blurring, Delayed Healing
- Fruity Breath, Tingling, Acanthosis, Family History
- Hypertension, Obesity, Reproductive Issues

### 2. Hypertension Prediction
Assesses high blood pressure risk using 10 key indicators:
- Age, Systolic/Diastolic BP, Headache, Dizziness
- Fatigue, Family History, Smoking/Alcohol habits
- Diet/Exercise patterns, Other cardiovascular conditions

### 3. Obesity Risk Assessment
Evaluates obesity risk through 7 clinical symptoms:
- Age, Excess Body Fat, Shortness of Breath
- Fatigue, Joint/Back Pain, Excessive Sweating
- Sleep Problems

## Technology Stack
- **Backend**: Flask (Python)
- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap 5
- **Machine Learning**: Scikit-learn
- **Data Processing**: NumPy, Pandas
- **Models**: Logistic Regression with StandardScaler

## Installation

### Prerequisites
- Python 3.7 or higher
- pip (Python package manager)

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/codewithgauravg/chronic_disease_predict.git
   cd chronic_disease_predict
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python app.py
   ```
   Or use the provided batch file on Windows:
   ```bash
   run.bat
   ```

4. **Access the application**
   Open your browser and navigate to `http://127.0.0.1:5000`

## Usage

1. **Select Disease Type**: Choose from Diabetes, Hypertension, or Obesity
2. **Input Patient Data**: Fill in the required clinical features
3. **Get Prediction**: Click "Analyze & Predict" for instant results
4. **Review Results**: View prediction confidence, probability breakdown, and recommendations

## File Structure
```
chronic_disease_predict/
├── app.py                          # Main Flask application
├── requirements.txt                # Python dependencies
├── run.bat                        # Windows batch file to run the app
├── .gitignore                     # Git ignore file
├── README.md                      # Project documentation
├── templates/
│   ├── index.html                 # Main web interface
│   └── gaurav.png                 # Profile image
├── static/
│   └── gaurav.png                 # Static image assets
└── models/
    ├── diabetes_logistic_model.pkl    # Trained diabetes model
    ├── diabetes_scaler.pkl            # Diabetes feature scaler
    ├── hypertension_logistic_model.pkl # Trained hypertension model
    ├── hypertension_scaler.pkl        # Hypertension feature scaler
    ├── obesity_logistic_model.pkl     # Trained obesity model
    └── obesity_scaler.pkl             # Obesity feature scaler
```

## API Endpoints

### GET /
Returns the main web interface

### POST /predict
Accepts JSON payload with disease type and features, returns prediction results
```json
{
  "disease": "diabetes",
  "features": {
    "age": 45,
    "gender": "Male",
    "polyuria": "Yes",
    // ... other features
  }
}
```

### GET /models
Returns information about available models

## Model Performance
- **Diabetes Model**: Multi-class classification (Negative, Type 1, Type 2)
- **Hypertension Model**: Binary classification with high accuracy
- **Obesity Model**: Binary classification for risk assessment

## Contributing
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## Disclaimer
This application is for educational and research purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare providers for medical concerns.

## License
This project is licensed under the MIT License - see the LICENSE file for details.

## Author
**Gaurav Gupta**
- GitHub: [@codewithgauravg](https://github.com/codewithgauravg)

## Acknowledgments
- Medical datasets used for training
- Flask and Scikit-learn communities
- Bootstrap for responsive UI components