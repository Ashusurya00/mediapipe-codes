import cv2
import requests
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt

# Initialize MediaPipe Objectron
mp_objectron = mp.solutions.objectron
mp_drawing = mp.solutions.drawing_utils

# Function to download and convert image
def url_to_array(url):
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers)
    img_arr = np.asarray(bytearray(response.content), dtype=np.uint8)
    img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)

    if img is None:
        raise Exception("URL is not an image!")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize large image to help Objectron
    img = cv2.resize(img, (640, 640))

    return img

# Shoe image
url = "https://images.unsplash.com/photo-1542291026-7eec264c27ff?fm=jpg&q=60&w=3000"

img = url_to_array(url)

# Load Objectron SHOES model
objectron = mp_objectron.Objectron(
    static_image_mode=True,
    max_num_objects=5,
    min_detection_confidence=0.5,
    model_name='Shoe'    # IMPORTANT FIX
)

# Process image
results = objectron.process(img)

# Check detection
if not results.detected_objects:
    print("No object detected")
else:
    annotated = img.copy()
    
    for obj in results.detected_objects:
        mp_drawing.draw_landmarks(
            annotated, obj.landmarks_2d, mp_objectron.BOX_CONNECTIONS
        )
        mp_drawing.draw_axis(
            annotated, obj.rotation, obj.translation
        )

    plt.figure(figsize=(10, 10))
    plt.imshow(annotated)
    plt.axis('off')
    plt.show()
