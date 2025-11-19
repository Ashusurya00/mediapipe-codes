import cv2
import mediapipe as mp

mp_objectron = mp.solutions.objectron
mp_drawing = mp.solutions.drawing_utils

# Load your video
cap = cv2.VideoCapture(r"C:\Users\aashutosh\Downloads\853958-hd_1920_1080_30fps.mp4")

objectron = mp_objectron.Objectron(
    static_image_mode=False,
    max_num_objects=5,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.7,
    model_name='Shoe'   # IMPORTANT: Shoe model
)

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    image.flags.writeable = False
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = objectron.process(image_rgb)

    image.flags.writeable = True
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    if results.detected_objects:
        for obj in results.detected_objects:
            mp_drawing.draw_landmarks(
                image_bgr,
                obj.landmarks_2d,
                mp_objectron.BOX_CONNECTIONS
            )
            mp_drawing.draw_axis(
                image_bgr,
                obj.rotation,
                obj.translation
            )

    cv2.imshow('MediaPipe Objectron (Shoe Detection)', image_bgr)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
