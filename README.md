# 🚗 AI Driver Drowsiness Detection System

> A real-time AI-powered Driver Drowsiness Detection System built using Deep Learning, Computer Vision, TensorFlow, OpenCV, Dlib, CNN, LSTM, and Streamlit.

---

## 📌 Overview

Driver fatigue is one of the leading causes of road accidents worldwide. This project provides a real-time intelligent driver monitoring system capable of detecting drowsiness and yawning using computer vision and deep learning techniques.

The system combines facial landmark analysis with a trained Convolutional Neural Network (CNN) and Long Short-Term Memory (LSTM) model to accurately determine the driver's alertness level.

---

## ✨ Features

- 🚗 Real-time webcam monitoring
- 👁 Eye State Detection (Open / Closed)
- 🥱 Yawn Detection
- 🧠 Custom CNN Eye Classification Model
- 🔥 LSTM Temporal Sequence Learning
- 📊 Live Analytics Dashboard
- 📈 EAR (Eye Aspect Ratio) Calculation
- 👄 MAR (Mouth Aspect Ratio) Calculation
- 📉 Real-Time Charts using Plotly
- 📋 Session Analytics
- 📁 Export Results (CSV / JSON)
- 🎯 Adjustable Detection Thresholds
- 🌐 Beautiful Streamlit Interface

---

# 🛠 Tech Stack

### Programming Language

- Python

### Deep Learning

- TensorFlow / Keras
- CNN
- LSTM

### Computer Vision

- OpenCV
- Dlib
- Imutils

### Visualization

- Plotly
- Pandas
- NumPy

### Frontend

- Streamlit

---

# 🧠 AI Pipeline

```
Webcam
      │
      ▼
Face Detection (Dlib)
      │
      ▼
Facial Landmark Detection
      │
      ▼
Eye & Mouth Extraction
      │
      ▼
CNN Eye Classification
      │
      ▼
EAR + MAR Calculation
      │
      ▼
LSTM Temporal Analysis
      │
      ▼
Driver Alertness Decision
      │
      ▼
Real-Time Dashboard
```

---

# 📂 Project Structure

```
AI-Driver-Drowsiness-Detection-System/
│
├── app.py
├── train_cnn.py
├── train_lstm.py
├── dataset.py
├── data_preparation.py
├── requirements.txt
├── models/
│   ├── eye_cnn_best.h5
│   └── eye_cnn_final.h5
├── datasets/
├── preprocessed_data/
└── README.md
```

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/YourUsername/AI-Driver-Drowsiness-Detection-System.git
```

Move into the project

```bash
cd AI-Driver-Drowsiness-Detection-System
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

# 📊 Detection Methods

### Eye Aspect Ratio (EAR)

Calculates eye openness using facial landmarks.

### Mouth Aspect Ratio (MAR)

Detects yawning by analyzing mouth landmarks.

### CNN Model

A custom-trained CNN classifies eye images into:

- Open Eyes
- Closed Eyes

### LSTM Model

Processes temporal eye-state sequences for improved drowsiness detection.

---

# 📷 Dashboard

The application provides:

- Live Camera Feed
- Driver Status
- Drowsiness Alerts
- Yawn Detection
- Session Analytics
- Interactive Graphs
- CSV & JSON Export

---

# 📦 Dependencies

- TensorFlow
- OpenCV
- Dlib
- Streamlit
- NumPy
- Pandas
- Plotly
- Scikit-Learn
- Imutils

---

# 👨‍💻 Author

## Muhammad Hassan Tariq

AI / Machine Learning Engineer

This project was completely designed and developed by **Muhammad Hassan Tariq** as part of his Artificial Intelligence and Computer Vision portfolio.

---

# 🌐 Connect With Me

### LinkedIn

https://www.linkedin.com/in/hassan-tariq-21844b401/

---

# ⭐ If you like this project

Give this repository a ⭐ on GitHub.

It helps support my work and motivates me to build more AI and Machine Learning projects.

---

## 📜 License

This project is released under the MIT License.

Feel free to use it for learning, research, and educational purposes.
