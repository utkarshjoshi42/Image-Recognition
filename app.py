import os
import urllib.request
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.utils import load_img, img_to_array

FALLBACK_IMAGE_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/baboon.jpg"
FALLBACK_IMAGE_PATH = "sample_image.jpg"


@st.cache_resource
def load_model():
    return MobileNetV2(weights="imagenet")


@st.cache_data
def ensure_sample_image() -> str:
    if not os.path.exists(FALLBACK_IMAGE_PATH):
        urllib.request.urlretrieve(FALLBACK_IMAGE_URL, FALLBACK_IMAGE_PATH)
    return FALLBACK_IMAGE_PATH


def preprocess_pil_image(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    image = image.convert("RGB").resize((224, 224))
    image_array = img_to_array(image)
    batch = np.expand_dims(image_array, axis=0)
    return preprocess_input(batch), image_array


def preprocess_image_path(path: str) -> tuple[np.ndarray, np.ndarray]:
    image = load_img(path, target_size=(224, 224))
    image_array = img_to_array(image)
    batch = np.expand_dims(image_array, axis=0)
    return preprocess_input(batch), image_array


def predict_image(image_batch: np.ndarray) -> list[tuple[str, float]]:
    model = load_model()
    predictions = model.predict(image_batch, verbose=0)
    decoded = decode_predictions(predictions, top=5)[0]
    return [(label, float(score)) for (_, label, score) in decoded]


def main() -> None:
    st.set_page_config(page_title="Image Recognition", page_icon="🖼️")
    st.title("Image Recognition Demo")
    st.write(
        "Upload an image or use the fallback sample to see top MobileNetV2 predictions "
        "from the ImageNet model."
    )

    uploaded_file = st.file_uploader("Choose an image file", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_batch, image_array = preprocess_pil_image(image)
        source_label = "Uploaded image"
    else:
        fallback_path = ensure_sample_image()
        image_batch, image_array = preprocess_image_path(fallback_path)
        image = Image.open(fallback_path)
        source_label = f"Sample image ({fallback_path})"

    st.image(image, caption=source_label, use_column_width=True)
    st.write("**Image shape:**", image_array.shape)

    with st.spinner("Predicting... 🧠"):
        top_predictions = predict_image(image_batch)

    st.subheader("Top predictions")
    for label, score in top_predictions:
        st.write(f"- **{label}**: {score * 100:.2f}%")

    st.markdown("---")
    st.write(
        "This demo uses Keras MobileNetV2 with ImageNet weights. "
        "It preprocesses each image to 224×224 pixels and shows the top 5 predicted labels."
    )


if __name__ == "__main__":
    main()
