from ultralytics import YOLO
import cv2
from color_classifier import identify_team
import time

# YOLO26 (Ultralytics 8.4+) — latest detection line in this SDK; COCO class 0 = person.
# yolo26x.pt maximizes accuracy for crowded / small figures (heavier than n/s/m/l).
DEFAULT_MODEL = "yolo26x.pt"


class FootballCounter:
    def __init__(self, model_path: str = DEFAULT_MODEL):
        self.model = YOLO(model_path)

    def process_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Run YOLO (classes=0 is 'person' in COCO)
            results = self.model(frame, classes=[0], verbose=False)
            
            counts = {"white": 0, "red": 0, "yellow": 0, "background": 0}

            for result in results[0].boxes:
                # Get coordinates
                x1, y1, x2, y2 = map(int, result.xyxy[0])
                
                # Crop the player
                player_crop = frame[y1:y2, x1:x2]
                
                if player_crop.size == 0:
                    continue

                # Identify team
                team = identify_team(player_crop)
                counts[team] += 1

                # Visual Feedback
                color_map = {"white": (255,255,255), "red": (0,0,255), "yellow": (0,255,255), "background": (0,0,0)}
                cv2.rectangle(frame, (x1, y1), (x2, y2), color_map.get(team, (0,255,0)), 2)

            # Overlay counts
            cv2.putText(frame, f"White: {counts['white']} Red: {counts['red']} Ref: {counts['yellow']}", 
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('Football Analysis', frame)
            time.sleep(1)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()