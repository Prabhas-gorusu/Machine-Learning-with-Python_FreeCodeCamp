# project4_stock_predictor.py
import pandas as pd
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

# Load stock data
df = pd.read_csv("AAPL.csv")  # ensure Close column exists
prices = df["Close"].values.reshape(-1,1)

# Scale
scaler = MinMaxScaler()
prices_scaled = scaler.fit_transform(prices)

# Create sequences
seq_len = 60
X, y = [], []
for i in range(seq_len, len(prices_scaled)):
    X.append(prices_scaled[i-seq_len:i])
    y.append(prices_scaled[i])
X, y = np.array(X), np.array(y)

# Model
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(X.shape[1],1)),
    LSTM(50),
    Dense(1)
])

model.compile(optimizer="adam", loss="mse")
model.fit(X, y, epochs=5, batch_size=32)
