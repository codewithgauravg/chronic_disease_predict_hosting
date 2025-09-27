@echo off
echo Starting Disease Prediction System...
echo.
echo Installing required packages (if needed)...
pip install -r requirements.txt
echo.
echo Starting Flask server...
echo.
echo Open your browser and go to: http://127.0.0.1:5000
echo.
echo Press Ctrl+C to stop the server
echo.
python app.py