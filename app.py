from flask import Flask, render_template
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import seaborn as sns
import os

app = Flask(__name__)

df = pd.read_csv("AAPL.csv")
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values("date")
df = df.ffill()

# Feature Engineering
for i in range(1,6):
    df[f'lag_{i}'] = df['close'].shift(i)

df['target'] = df['close'].shift(-1)
df = df.dropna()

features = ['lag_1','lag_2','lag_3','lag_4','lag_5']

X = df[features]
y = df['target']

split = int(len(df)*0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# Model Training
model = RandomForestRegressor(n_estimators=100)
model.fit(X_train,y_train)

pred = model.predict(X_test)

result = pd.DataFrame()
result["Actual"] = y_test.values
result["Predicted"] = pred


if not os.path.exists("static"):
    os.makedirs("static")

# -----------------------------
# Graph 1: Actual Price
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(result["Actual"])
plt.title("Actual Stock Price")
plt.savefig("static/actual.png")
plt.close()

# -----------------------------
# Graph 2: Predicted Price
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(result["Predicted"],color="orange")
plt.title("Predicted Stock Price")
plt.savefig("static/predicted.png")
plt.close()

# -----------------------------
# Graph 3: Combined Graph
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(result["Actual"],label="Actual")
plt.plot(result["Predicted"],label="Predicted")
plt.legend()
plt.title("Actual vs Predicted")
plt.savefig("static/combined.png")
plt.close()

# -----------------------------
# Graph 4: Data Distribution
# -----------------------------
plt.figure(figsize=(8,5))
sns.histplot(df["close"],bins=40,kde=True)
plt.title("Stock Price Distribution")
plt.savefig("static/distribution.png")
plt.close()

# -----------------------------
# Graph 5: High vs Low Analysis
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(df["high"],label="High")
plt.plot(df["low"],label="Low")
plt.legend()
plt.title("High vs Low Stock Price")
plt.savefig("static/highlow.png")
plt.close()

# -----------------------------
# Graph 6: Outlier Analysis
# -----------------------------
plt.figure(figsize=(8,5))
sns.boxplot(x=df["close"])
plt.title("Outlier Detection")
plt.savefig("static/outliers.png")
plt.close()

# -----------------------------
# Advanced Insights
# -----------------------------
df["MA20"] = df["close"].rolling(20).mean()

if df["MA20"].iloc[-1] > df["MA20"].iloc[-5]:
    trend = "Upward"
else:
    trend = "Downward"

volatility_val = df["close"].std()

if volatility_val < 2:
    volatility = "Low"
elif volatility_val < 5:
    volatility = "Moderate"
else:
    volatility = "High"

if result["Predicted"].iloc[-1] > result["Actual"].iloc[-1]:
    signal = "Buy Signal"
    advice = "Hold or Buy cautiously"
else:
    signal = "Sell Signal"
    advice = "Consider Selling"

# -----------------------------
# Dashboard Route
# -----------------------------
@app.route("/")
def dashboard():

    table = df.tail(10).to_html(classes="table table-striped")

    return render_template(
        "index.html",
        table=table,
        trend=trend,
        volatility=volatility,
        signal=signal,
        advice=advice
    )

# -----------------------------
# Run Server
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)