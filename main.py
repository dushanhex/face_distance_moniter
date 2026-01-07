import mediapipe as mp
import cv2
import math

# Initialize MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

# Distance calculation parameters
KNOWN_DISTANCE = 50.0  # cm - calibration distance
KNOWN_FACE_WIDTH = 14.0  # cm - average face width
FOCAL_LENGTH = None

TOO_CLOSE_THRESHOLD = 30  # cm

def calculate_focal_length(known_distance, known_width, pixel_width):
    return (pixel_width * known_distance) / known_width

def calculate_distance(focal_length, known_width, pixel_width):
    if pixel_width == 0:
        return 0
    return (known_width * focal_length) / pixel_width

# Open webcam
cap = cv2.VideoCapture(0)
calibrated = False

print("Position your face 50cm from camera and press 'c' to calibrate")
print("Press 'q' to quit")

with mp_face_detection.FaceDetection(min_detection_confidence=0.5) as face_detection:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb_frame)
        
        if results.detections:
            for detection in results.detections:
                # Get bounding box
                bboxC = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape
                
                x = int(bboxC.xmin * w)
                y = int(bboxC.ymin * h)
                width = int(bboxC.width * w)
                height = int(bboxC.height * h)
                
                # Draw rectangle
                cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
                
                if not calibrated:
                    cv2.putText(frame, "Press 'C' to calibrate at 50cm", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                else:
                    # Calculate distance
                    distance = calculate_distance(FOCAL_LENGTH, KNOWN_FACE_WIDTH, width)
                    
                    if distance < TOO_CLOSE_THRESHOLD:
                        warning = "BACK UP! Too Close!"
                        color = (0, 0, 255)  # Red
                        cv2.putText(frame, warning, (10, 70),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
                    else:
                        color = (0, 255, 0)  # Green
                    
                    cv2.putText(frame, f"Distance: {distance:.1f} cm", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        cv2.imshow('Face Distance Detection', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('c') and results.detections:
            detection = results.detections[0]
            bboxC = detection.location_data.relative_bounding_box
            width = int(bboxC.width * frame.shape[1])
            FOCAL_LENGTH = calculate_focal_length(KNOWN_DISTANCE, KNOWN_FACE_WIDTH, width)
            calibrated = True
            print(f"Calibrated! Focal Length: {FOCAL_LENGTH:.2f}")
        
        if key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()