# project6_sms_classifier_nn.py
import tensorflow as tf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("spam.csv", encoding="latin-1")[["v1","v2"]]
df.columns = ["label", "message"]

# Encode labels
le = LabelEncoder()
y = le.fit_transform(df["label"])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(df["message"], y, test_size=0.2)

# Text vectorization
vectorizer = tf.keras.layers.TextVectorization(max_tokens=2000, output_sequence_length=100)
vectorizer.adapt(X_train.values)

X_train = vectorizer(X_train)
X_test = vectorizer(X_test)

# Model
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(2000, 64),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))
