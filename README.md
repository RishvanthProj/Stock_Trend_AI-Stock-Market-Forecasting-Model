Stock_Trend_AI — Stock Market Forecasting Model

Overview

Stock_Trend_AI is a machine learning project that predicts next-day stock prices using historical data. It uses preprocessing, feature engineering, and a Random Forest model to analyze trends and provide predictions.

Features

* Data preprocessing and cleaning
* Feature engineering (lag values, moving averages)
* Machine learning model (Random Forest)
* Model evaluation (MAE, RMSE, R²)
* Simple Flask dashboard for visualization

Tech Stack
* Python
* Pandas, NumPy
* Scikit-learn
* Matplotlib / Seaborn
* Flask

Project Structure
Stock_Trend_AI/
│── data/                # Dataset files  
│── models/              # Saved model & scaler  
│── app.py               # Flask app  
│── train.py             # Model training script  
│── requirements.txt     # Dependencies  
│── README.md            # Project documentation  

 How to Run

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Run the app: `python app.py`
4. Open browser at `http://127.0.0.1:5000`

 Future Improvements

* Add LSTM / deep learning models
* Real-time stock data integration
* Improve UI/UX of dashboard

Conclusion

This project demonstrates how AI can be used for stock trend analysis and prediction in a simple and practical way.
