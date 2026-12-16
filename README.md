# Program 3: Image Classification using CNN

A complete Python-based Machine Learning project implementing **multi-class image classification** (`cats`, `dogs`, `flowers`) with a **Convolutional Neural Network (CNN)** using TensorFlow / Keras, Scikit-Learn, Matplotlib, and an interactive Flask web studio.

## Project Objectives
1. **Load an image dataset** directly from `dataset/cats_dogs_flowers.zip` (or any custom ZIP organized by class folders).
2. **Preprocess images** — RGB conversion, resizing to `128x128`, and pixel normalization (`[0, 1]`).
3. **Split data** into stratified training and testing sets.
4. **Build and train a CNN model** (`Conv2D`, `BatchNormalization`, `MaxPooling2D`, `Dropout`, `Dense`).
5. **Evaluate model performance** with test accuracy, loss, precision, recall, F1-score, and confusion matrix.
6. **Predict the category of new images** with per-class confidence probabilities.
7. **Visualize accuracy, loss, and confusion matrix** via both Matplotlib figures and an interactive web UI.

## Project Structure
```text
image-classification-cnn/
├── app.py                  # Flask web dashboard & REST API
├── train_cli.py            # End-to-end CLI script for ML practical execution
├── requirements.txt        # Python dependencies
├── dataset/
│   ├── cats_dogs_flowers.zip   # Generated dataset zip (cats, dogs, flowers)
│   └── extracted/              # Extracted class folders
├── src/
│   ├── __init__.py
│   ├── dataset_utils.py    # Zip extraction, loading, preprocessing, train/test split
│   └── cnn_model.py        # CNN architecture, training, evaluation, plotting, inference
├── models/                 # Saved Keras model & class label metadata
├── outputs/                # Generated accuracy/loss, confusion matrix & prediction plots
├── templates/
│   └── index.html          # Interactive web UI
└── static/
    ├── style.css           # Modern dark-glass UI styling
    └── app.js              # Interactive charts, live training, and prediction logic
```

## Quick Start

### 1. Run via Web UI (Recommended)
```bash
python app.py
```
Then open `http://127.0.0.1:5000` in your browser.

### 2. Run via CLI Script
```bash
python train_cli.py --epochs 20 --test-size 0.2
```
This executes all 7 pipeline steps in the terminal and saves plots to `outputs/` and the trained model to `models/`.
