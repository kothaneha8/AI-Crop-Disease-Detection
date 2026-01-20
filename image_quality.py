import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model('plant_health_model.h5')  # change to your model path

# Define class names based on your model's output
class_names = ['Healthy', 'Unhealthy']

# Preprocess frame for prediction
def preprocess_frame(frame):
    img = cv2.resize(frame, (224, 224))       # Resize to MobileNetV2 input size
    img = img / 255.0                         # Normalize to [0,1]
    img = np.expand_dims(img, axis=0)         # Add batch dimension
    return img

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not accessible.")
    exit()

print("Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Flip frame for natural interaction
    frame = cv2.flip(frame, 1)

    # Preprocess and predict
    processed = preprocess_frame(frame)
    prediction = model.predict(processed)
    class_index = np.argmax(prediction[0])
    label = class_names[class_index]

    # Display label on frame
    cv2.putText(frame, f"Status: {label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0) if label == 'Healthy' else (0, 0, 255), 2)
    cv2.imshow("Plant Health Detection", frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
