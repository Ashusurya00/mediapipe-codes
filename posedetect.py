import cv2
from ultralytics import YOLO

# Load YOLOv8 Pose model
model = YOLO("yolov8n-pose.pt")   # Can use yolov8s-pose.pt, yolov8m-pose.pt etc.

def yolo_pose_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Could not open video!")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO pose inference
        results = model(frame, stream=True)

        # Loop through detections
        for r in results:
            # Draw detections on frame
            annotated_frame = r.plot()

            # Show annotated output
            cv2.imshow("YOLOv8 Pose Detection - Uploaded Video", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ------------ RUN --------------
yolo_pose_video(r"C:\Users\aashutosh\OneDrive\Attachments\Desktop\validation\yoga.mp4")
