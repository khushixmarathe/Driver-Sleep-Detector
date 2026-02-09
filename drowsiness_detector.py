import cv2
import mediapipe as mp
import numpy as np
import time
import winsound  # Add this line (no pip install needed!)
from collections import deque

class DrowsinessDetector:
    LEFT_EYE = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE = [362, 385, 387, 263, 373, 380]
    EAR_THRESHOLD = 0.25
    CONSECUTIVE_FRAMES = 3

    def __init__(self):
        print("Initializing system...")

        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Camera (Windows-safe)
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError("Camera not opening")

        self.ear_history = deque(maxlen=self.CONSECUTIVE_FRAMES)
        self.alert_active = False

        print("System ready!")

    def calculate_ear(self, eye):
        A = np.linalg.norm(eye[1] - eye[5])
        B = np.linalg.norm(eye[2] - eye[4])
        C = np.linalg.norm(eye[0] - eye[3])
        return (A + B) / (2.0 * C)

    def get_eye_landmarks(self, face_landmarks, shape):
        h, w = shape[:2]
        left = np.array([[face_landmarks.landmark[i].x * w,
                          face_landmarks.landmark[i].y * h] for i in self.LEFT_EYE])
        right = np.array([[face_landmarks.landmark[i].x * w,
                           face_landmarks.landmark[i].y * h] for i in self.RIGHT_EYE])
        return left, right

    def draw_alert(self, frame):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

        text = "SOGAYA!"
        font = cv2.FONT_HERSHEY_SIMPLEX 
        size = cv2.getTextSize(text, font, 3, 8)[0]
        x, y = (w - size[0]) // 2, (h + size[1]) // 2

        cv2.putText(frame, text, (x, y), font, 3, (255, 255, 255), 6)
        return frame

    def run(self):
        print("\nDROWSINESS DETECTION RUNNING — Press Q to quit\n")

        while True:
            start = time.perf_counter()
            ret, frame = self.cap.read()
            if not ret:
                print("Frame not received")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]
                left_eye, right_eye = self.get_eye_landmarks(landmarks, frame.shape)

                ear = (self.calculate_ear(left_eye) +
                       self.calculate_ear(right_eye)) / 2
                self.ear_history.append(ear)

                if len(self.ear_history) == self.CONSECUTIVE_FRAMES:
                    avg_ear = np.mean(self.ear_history)

                    if avg_ear < self.EAR_THRESHOLD:
                        frame = self.draw_alert(frame)
                        try:
                            winsound.Beep(880, 500)  # 880Hz beep for 500ms
                        except:
                            pass  # If beep fails, just continue
                        status = "ALERT"
                        color = (0, 0, 255)
                    else:
                        status = "MONITORING"
                        color = (0, 255, 0)

                    cv2.rectangle(frame, (10, 10), (320, 90), (0, 0, 0), -1)
                    cv2.putText(frame, f"EAR: {avg_ear:.3f}", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(frame, f"Status: {status}", (20, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                for p in left_eye:
                    cv2.circle(frame, tuple(p.astype(int)), 2, (0, 255, 0), -1)
                for p in right_eye:
                    cv2.circle(frame, tuple(p.astype(int)), 2, (0, 255, 0), -1)

            else:
                cv2.putText(frame, "NO FACE DETECTED", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            latency = (time.perf_counter() - start) * 1000
            cv2.putText(frame, f"{latency:.0f} ms",
                        (frame.shape[1] - 120, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.imshow("Drowsiness Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()
        print("System stopped")

if __name__ == "__main__":
    detector = DrowsinessDetector()
    detector.run()
