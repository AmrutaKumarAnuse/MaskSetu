import cv2
import tensorflow as tf
import argparse

# Load model
model = tf.keras.models.load_model('mask_detector_model.h5')

# Argument parser
parser = argparse.ArgumentParser()
parser.add_argument('--image', required=True, help='Path to input image')
args = parser.parse_args()

# Load image
img = cv2.imread(args.image)
img_resized = cv2.resize(img, (128,128))
img_norm = img_resized / 255.0
img_input = img_norm.reshape(1,128,128,3)

# Prediction
prediction = model.predict(img_input)[0][0]
label = "Mask" if prediction < 0.5 else "No Mask"

# Show result
cv2.putText(img, label, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
cv2.imshow("Prediction", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
