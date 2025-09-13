# project2_cat_dog_classifier
import tensorflow as tf
from tensorflow.keras import layers, models
import tensorflow_datasets as tfds

# Load dataset
(ds_train, ds_test), ds_info = tfds.load(
    "cats_vs_dogs", split=["train[:80%]", "train[80%:]"],
    as_supervised=True, with_info=True
)

def format_image(image, label):
    image = tf.image.resize(image, (128, 128)) / 255.0
    return image, label

ds_train = ds_train.map(format_image).batch(32).prefetch(1)
ds_test = ds_test.map(format_image).batch(32).prefetch(1)

# Model
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation="relu", input_shape=(128,128,3)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation="relu"),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(ds_train, epochs=5, validation_data=ds_test)
