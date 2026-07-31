# 🖼️ MobileNetV2 Image Classifier

A simple and interactive **Image Classification Web Application** built using **TensorFlow**, **Keras**, and **Streamlit**. This application uses the pretrained **MobileNetV2** deep learning model to classify uploaded images into one of the 1000 ImageNet categories and displays the **Top 5 predictions** with confidence scores.

---

## 🚀 Features

- 📤 Upload images in JPG, JPEG, or PNG format.
- 🤖 Uses the pretrained MobileNetV2 model.
- 📊 Displays the Top 5 predicted classes with confidence scores.
- 🖼️ Shows the uploaded image before prediction.
- 🔄 Automatically loads a sample image if no image is uploaded.
- ⚡ Fast and lightweight image classification.

---

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- Streamlit
- NumPy
- Pillow (PIL)

---

## 📂 Project Structure

```
MobileNetV2-Image-Classifier/
│
├── app.py
├── prediction.py
├── requirements.txt
├── sample_image.jpg
├── README.md
└── .gitignore
```

---

## 📥 Installation

### Clone the Repository

```bash
git clone https://github.com/your-username/MobileNetV2-Image-Classifier.git
cd MobileNetV2-Image-Classifier
```

### Create a Virtual Environment (Optional)

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

The application will open at:

```
http://localhost:8501
```

---

## 📸 How It Works

1. Launch the application.
2. Upload an image.
3. The image is resized to **224 × 224** pixels.
4. MobileNetV2 processes the image.
5. The application displays the **Top 5 predicted labels** with confidence percentages.

---

## 🧠 Model Details

| Feature | Description |
|---------|-------------|
| Model | MobileNetV2 |
| Framework | TensorFlow / Keras |
| Dataset | ImageNet |
| Classes | 1000 |
| Input Size | 224 × 224 RGB Images |

---

## 📦 Requirements

```
streamlit
tensorflow-cpu
numpy
Pillow
```

Install them using:

```bash
pip install -r requirements.txt
```

---

## 📈 Sample Output

```
Top Predictions

1. Labrador Retriever — 96.82%
2. Golden Retriever — 2.15%
3. Flat-coated Retriever — 0.58%
4. Chesapeake Bay Retriever — 0.21%
5. Saluki — 0.08%
```

---

## 🌍 Deployment

This project can be deployed on:

- Streamlit Community Cloud
- Render
- Railway
- Hugging Face Spaces

---

## 🔮 Future Enhancements

- Webcam image capture
- Drag-and-drop image upload
- Batch image prediction
- Confidence bar charts
- Support for custom-trained models
- Grad-CAM visualization for explainable AI

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository.
2. Create a new branch.
3. Commit your changes.
4. Push to your branch.
5. Open a Pull Request.

---

## 📄 License

This project is licensed under the **MIT License**.

---

## 👨‍💻 Author

**Utkarsh Joshi**

B.Tech Computer Science & Engineering  
I.T.S Engineering College, Greater Noida

---

⭐ If you found this project useful, don't forget to **Star** the repository!
