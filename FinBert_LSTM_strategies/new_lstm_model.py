## Train on new data -> Binance BTC data
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.preprocessing import MinMaxScaler
import joblib

# Check devices
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
print(tf.config.list_physical_devices())

## Prepare new data

df = pd.read_feather("./binance/BTC_USDT-15m.feather")

df['date'] = pd.to_datetime(df['date'])  # convert to datetime

data = df[df['date'] < '2025-01-01']

print(data.head())
print(data.tail())

## Set up training hyperparams
split = 0.75
sequence_length = 10
epochs = 50
learning_rate = 0.001
column = ['close']
len_data = data.shape[0]

# Manual split data
train_examples = int(len_data * split)
train = data.get(column).values[:train_examples]
test = data.get(column).values[train_examples:]
len_train = train.shape[0]
len_test = test.shape[0]

# Preprocess and save scaler
scaler = MinMaxScaler()
train = scaler.fit_transform(train)
test = scaler.transform(test)
joblib.dump(scaler, "scaler.save")
print("Scaler saved!")

## Prepare train data
X_train = []
for i in range(len_train - sequence_length):
    X_train.append(train[i : i + sequence_length])
X_train = np.array(X_train).astype(float)
y_train = np.array(train[sequence_length:]).astype(float)

## Prepare test data
X_test = []
for i in range(len_test - sequence_length):
    X_test.append(test[i : i + sequence_length])
X_test = np.array(X_test).astype(float)
y_test = np.array(test[sequence_length:]).astype(float)
y_test = scaler.inverse_transform(y_test)

X_train = np.array(X_train).reshape(-1, sequence_length, 1)
X_test = np.array(X_test).reshape(-1, sequence_length, 1)

# Creating LSTM model and set up training framework
def model_create():
    tf.random.set_seed(1234)
    callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    model = tf.keras.models.Sequential(
        [
            tf.keras.Input(shape = (X_train.shape[1], 1)),
            tf.keras.layers.LSTM(units = 50, activation = "tanh", return_sequences = True),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.LSTM(units = 30, activation = "tanh", return_sequences = True),
            tf.keras.layers.Dropout(0.1),
            tf.keras.layers.LSTM(units = 20, activation = "tanh", return_sequences = False),
            tf.keras.layers.Dropout(0.05),
            tf.keras.layers.Dense(units = 1, activation = "linear")
        ]
    )
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.MeanSquaredError(),
        metrics=[tf.keras.metrics.MeanSquaredError()]
    )


    model.fit(
        X_train, y_train,
        epochs = epochs,
        callbacks = [callback],
        validation_split = 0.2,
        batch_size=64,
    )
    return model

def predict(model):
    predictions = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions.reshape(-1,1)).reshape(-1,1)
    return predictions

def evaluate(predictions):
    mae = mean_absolute_error(predictions, y_test)
    mape = mean_absolute_percentage_error(predictions, y_test)
    return mae, mape, (1 - mape)

def run_model(n):
    total_mae = total_mape = total_acc = 0
    for i in range(n):
        model = model_create()
        predictions = predict(model)
        mae, mape, acc = evaluate(predictions)
        total_mae += mae
        total_mape += mape 
        total_acc += acc
        model.save(f"./models/new_binance_lstm_model_{i}.keras") 
    return (total_mae / n), (total_mape / n), (total_acc / n), predictions.tolist()

mae, mape, acc, preds = run_model(1)
print(f"Mean Absolute Error = {mae}")
print(f"Mean Absolute Percentage Error = {mape}%")
print(f"Accuracy = {acc}")