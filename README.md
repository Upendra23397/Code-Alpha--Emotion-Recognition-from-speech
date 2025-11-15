Objective

Recognize human emotions (happy, angry, sad, neutral, etc.) from speech audio using deep learning and speech signal processing techniques.

Approach

Use MFCC (Mel-Frequency Cepstral Coefficients) for feature extraction and train a deep learning model such as LSTM for emotion classification.

Key Features

Extract MFCCs from audio files

Use LSTM neural network for classification

Evaluate model using accuracy, confusion matrix, and classification report

Works with datasets like RAVDESS, TESS, or EMO-DB

Project Structure
audio_data/
    angry/
    happy/
    sad/
    neutral/

train_emotion_model.py
README.md

Installation
pip install librosa soundfile numpy matplotlib scikit-learn tensorflow

Code (train_emotion_model.py)
import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Dataset path
DATA_PATH = "audio_data"

# Extract MFCC features
def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc = np.mean(mfcc.T, axis=0)
    return mfcc

# Load dataset
def load_data():
    features = []
    labels = []

    for emotion in os.listdir(DATA_PATH):
        emotion_path = os.path.join(DATA_PATH, emotion)

        if not os.path.isdir(emotion_path):
            continue

        for file in os.listdir(emotion_path):
            file_path = os.path.join(emotion_path, file)
            try:
                mfcc = extract_features(file_path)
                features.append(mfcc)
                labels.append(emotion)
            except:
                pass
    
    return np.array(features), np.array(labels)

X, y = load_data()

# Encode labels
lb = LabelEncoder()
y = lb.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build LSTM Model
model = Sequential()
model.add(tf.keras.layers.Reshape((40, 1), input_shape=(40,)))
model.add(LSTM(128, return_sequences=False))
model.add(Dropout(0.3))
model.add(Dense(64, activation='relu'))
model.add(Dense(len(np.unique(y)), activation='softmax'))

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train model
model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2)

# Evaluate
y_pred = np.argmax(model.predict(X_test), axis=1)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save the model
model.save("emotion_model_lstm.h5")

How to Run
python train_emotion_model.py

Output

Trained model: emotion_model_lstm.h5

Accuracy

Confusion matrix

Classification report
