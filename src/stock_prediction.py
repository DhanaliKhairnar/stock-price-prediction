import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

# LOAD DATA
df = pd.read_csv("../data/prices.csv")

# FILTER COMPANY
company = df[df['symbol'] == 'AAPL']

# SELECT CLOSE PRICE
data = company.filter(['close'])

dataset = data.values

# TRAINING SIZE
training_data_len = int(np.ceil(len(dataset) * 0.8))

# SCALE DATA
scaler = MinMaxScaler(feature_range=(0,1))

scaled_data = scaler.fit_transform(dataset)

# TRAIN DATA
train_data = scaled_data[0:int(training_data_len), :]

x_train = []
y_train = []

# PREPARE DATA
for i in range(60, len(train_data)):
    x_train.append(train_data[i-60:i, 0])
    y_train.append(train_data[i, 0])

x_train, y_train = np.array(x_train), np.array(y_train)

# RESHAPE
x_train = np.reshape(
    x_train,
    (x_train.shape[0], x_train.shape[1], 1)
)

# BUILD MODEL
model = Sequential()

model.add(
    LSTM(
        128,
        return_sequences=True,
        input_shape=(x_train.shape[1], 1)
    )
)

model.add(LSTM(64))

model.add(Dense(25))

model.add(Dense(1))

# COMPILE
model.compile(
    optimizer='adam',
    loss='mean_squared_error'
)

# TRAIN
model.fit(
    x_train,
    y_train,
    batch_size=16,
    epochs=5
)

# TEST DATA
test_data = scaled_data[training_data_len - 60:, :]

x_test = []
y_test = dataset[training_data_len:, :]

for i in range(60, len(test_data)):
    x_test.append(test_data[i-60:i, 0])

x_test = np.array(x_test)

x_test = np.reshape(
    x_test,
    (x_test.shape[0], x_test.shape[1], 1)
)

# PREDICT
predictions = model.predict(x_test)

predictions = scaler.inverse_transform(predictions)

# PLOT
train = data[:training_data_len]
valid = data[training_data_len:]

valid['Predictions'] = predictions

plt.figure(figsize=(16,8))

plt.title('Stock Price Prediction')

plt.xlabel('Date')

plt.ylabel('Close Price')

plt.plot(train['close'])

plt.plot(valid[['close', 'Predictions']])

plt.legend(['Train', 'Actual', 'Predictions'])

plt.show()

print(valid.head())