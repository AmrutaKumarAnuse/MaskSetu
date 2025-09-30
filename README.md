# MaskSetu - Face Mask Detection

MaskSetu is a deep learning project that detects whether a person in an image is wearing a face mask or not using Convolutional Neural Networks (CNN).

## 🚀 Features
- Detects mask/no mask from images.
- Built using TensorFlow/Keras and OpenCV.
- Easy to train and test.

## 📂 Project Structure
```
MaskSetu/
│── data/                # placeholder for dataset
│── mask_detector.py     # CNN training script
│── predict.py           # Run model on test images
│── requirements.txt     # dependencies
│── README.md            # project overview + usage
```

## ⚙️ Installation
```bash
pip install -r requirements.txt
```

## ▶️ Usage
### Train the Model
```bash
python mask_detector.py
```

### Predict on New Image
```bash
python predict.py --image path/to/image.jpg
```

## 📌 Requirements
- Python 3.7+
- TensorFlow/Keras
- OpenCV
- NumPy
- Matplotlib

## ✨ Author
Developed by Amruta Anuse
