import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import time
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.utils import load_img, img_to_array

print("TensorFlow version:", tf.__version__)

# Note: the first run downloads ~14 MB of pretrained weights.
# On shared classroom Wi-Fi with many students downloading at once,
# this can take a moment — that's expected, not an error.
image_model = MobileNetV2(weights="imagenet")
print("Pretrained MobileNetV2 loaded successfully.")

import os
import urllib.request

FALLBACK_IMAGE_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/baboon.jpg"
FALLBACK_IMAGE_PATH = "sample_image.jpg"
image_path = None

# Option A: upload your own image (works in Google Colab)
try:
    from google.colab import files
    print("📤 Upload an image (jpg/png). Cancel/skip this dialog to use a sample image instead.")
    uploaded = files.upload()
    if uploaded:
        image_path = list(uploaded.keys())[0]
except ImportError:
    pass  # not running in Colab — fall through to the sample image

# Option B: guaranteed fallback so the demo always works
if not image_path:
    if not os.path.exists(FALLBACK_IMAGE_PATH):
        urllib.request.urlretrieve(FALLBACK_IMAGE_URL, FALLBACK_IMAGE_PATH)
    image_path = FALLBACK_IMAGE_PATH
    print(f"ℹ️ Using sample image: {image_path} (re-run this cell to upload your own)")

image = load_img(image_path, target_size=(224, 224))

plt.figure(figsize=(6, 6))
plt.imshow(image)
plt.axis("off")
plt.title(f"Input Image ({image_path})")
plt.show()

image_array = img_to_array(image)
image_batch = np.expand_dims(image_array, axis=0)
processed_image = preprocess_input(image_batch)

print("Original shape:", image_array.shape)
print("Batch shape:", image_batch.shape)

import time

start_time = time.time()
predictions = image_model.predict(processed_image, verbose=0)
elapsed_ms = (time.time() - start_time) * 1000

decoded_predictions = decode_predictions(
    predictions, top=5
)[0]

print(f"Prediction took {elapsed_ms:.1f} ms")
print("\nTop Predictions:")
for _, label, probability in decoded_predictions:
    print(f"{label}: {probability * 100:.2f}%")



