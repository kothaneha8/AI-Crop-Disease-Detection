import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os

# Load your trained model
model = load_model("mobilenetv2_crop_disease.h5")

# Define your class labels in the same order used during training
# Example: 'Citrus_Healthy', 'Tomato_Diseased', etc.
class_names = [
    'Citrus_Healthy', 'Citrus_Diseased', 'Citrus_Symptomized',
    'Potato_Healthy', 'Potato_Diseased', 'Potato_Symptomized',
    'Rice_Healthy', 'Rice_Diseased', 'Rice_Symptomized',
    'Tomato_Healthy', 'Tomato_Diseased', 'Tomato_Symptomized',
    'Wheat_Healthy', 'Wheat_Diseased', 'Wheat_Symptomized'
]

def predict_image(img):
    img = cv2.resize(img, (224, 224))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_array = np.expand_dims(img_rgb, axis=0)
    img_array = preprocess_input(img_array)

    predictions = model.predict(img_array, verbose=0)[0]
    max_index = np.argmax(predictions)
    confidence = predictions[max_index]

    if confidence > 0.6:
        predicted_label = class_names[max_index]
        crop, condition = predicted_label.split('_')
        if condition.lower() == "healthy":
            return f"✅ {crop} is Healthy"
        elif condition.lower() == "symptomized":
            return f"⚠️ {crop} shows Symptoms"
        else:
            return f"❌ {crop} is Diseased"
    else:
        return "🤔 Unable to confidently identify condition"

# -------- Image Prediction --------
image_path = input("Enter path to plant image (e.g., tomato_leaf.jpg): ").strip()

if not os.path.exists(image_path):
    print("❌ Image path does not exist.")
else:
    img = cv2.imread(image_path)
    result = predict_image(img)
    print(f"\n🧠 Prediction: {result}")

    # Show image with label
    cv2.putText(img, result, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
    cv2.imshow("Prediction", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
