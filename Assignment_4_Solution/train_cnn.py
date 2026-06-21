"""
Run this script ONCE before starting app.py, to produce models/gender_model.h5.

Given a tiny dataset (10-15 images), there's no need for Colab/GPU - this
will finish in seconds on a normal CPU. Just put your images into:

    dataset/train/female/   dataset/train/male/
    dataset/test/female/    dataset/test/male/

Aim for at least 2 images per class in the test/ folders so the accuracy
number printed at the end actually means something (with zero test images
of a class, you can't evaluate that class at all).
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image_dataset_from_directory

train_dir = "dataset/train"
test_dir = "dataset/test"

batch_size = 8      # small dataset -> small batch size
img_size = (128, 128)

train_dataset = image_dataset_from_directory(
    train_dir,
    image_size=img_size,
    batch_size=batch_size,
    label_mode="int",
)

test_dataset = image_dataset_from_directory(
    test_dir,
    image_size=img_size,
    batch_size=batch_size,
    label_mode="int",
)

# IMPORTANT: this is the order app.py's CLASS_NAMES list needs to match.
# image_dataset_from_directory sorts folder names alphabetically.
print("Classes detected (label index order):", train_dataset.class_names)

num_classes = len(train_dataset.class_names)

normalization_layer = layers.Rescaling(1./255)
train_dataset = train_dataset.map(lambda x, y: (normalization_layer(x), y))
test_dataset = test_dataset.map(lambda x, y: (normalization_layer(x), y))

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 10 epochs is plenty for a dataset this small - it'll converge almost
# immediately since it's effectively memorizing, not generalizing.
history = model.fit(train_dataset, epochs=10, validation_data=test_dataset)

test_loss, test_acc = model.evaluate(test_dataset, verbose=2)
print(f"Test accuracy: {test_acc:.2f}")

model.save("models/gender_model.h5")
print("Saved to models/gender_model.h5")
