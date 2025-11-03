from ultralytics import YOLO
import cv2

# Load the pre-trained YOLO model
model =YOLO('../Yolo-Weights/yolov8n.pt')

# Load and resize the image
image_path = "Images/1.png"
image = cv2.imread(image_path)
resized_image = cv2.resize(image, (1024, 700))  # Resize to 1024x1024 pixels

# Run the model on the resized image
results = model(resized_image, show=True)

# Wait for a key press to close the image window
cv2.waitKey(0)
