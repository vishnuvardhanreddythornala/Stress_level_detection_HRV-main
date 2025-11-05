import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
from tensorflow.keras.models import load_model
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Load Dataset
df = pd.read_csv("test.csv")  # Update with actual filename

# Handle Missing Values
df.dropna(inplace=True)

# Encode Labels (No Stress = 0, Time Pressure = 1, Interruption = 2)
label_encoder = LabelEncoder()
df['condition'] = label_encoder.fit_transform(df['condition'])

# Feature Selection (Remove non-numeric columns if any)
X = df.drop(columns=['condition'])
y = df['condition']

# Normalize Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Reshape for 1D CNN (samples, time steps, features)
X_reshaped = np.expand_dims(X_scaled, axis=2)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_reshaped, y, test_size=0.2, random_state=42)

# Build 1D CNN Model
model = Sequential([
    Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)),
    MaxPooling1D(pool_size=2),
    Conv1D(filters=128, kernel_size=3, activation='relu'),
    MaxPooling1D(pool_size=2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(3, activation='softmax')  # 3 output classes
])

# Compile Model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])


# Train Model
# Train Model & Capture History
history = model.fit(X_train, y_train, epochs=10, batch_size=16, validation_data=(X_test, y_test))

# Save Model & Preprocessing Objects
model.save("stress_model.h5")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

# Save Training History
history_dict = history.history
joblib.dump(history_dict, "history.pkl")

print("Model training complete and saved!")

