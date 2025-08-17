import cv2
import csv
import datetime
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

line_x = 320
total_in = 0
total_out = 0
current_inside = 0

prev_positions = {}

csv_file = "people_counter_log.csv"
with open(csv_file, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Timestamp", "Direction", "Total IN", "Total OUT", "Currently Inside"])

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, tracker="bytetrack.yaml")

    if results[0].boxes.id is not None:
        ids = results[0].boxes.id.cpu().numpy()
        boxes = results[0].boxes.xyxy.cpu().numpy()
        clss = results[0].boxes.cls.cpu().numpy()

        for box, obj_id, cls in zip(boxes, ids, clss):
            x1, y1, x2, y2 = map(int, box)
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            label = model.names[int(cls)]

        
            color = (0, 255, 0) if label == "person" else (0, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} ID:{int(obj_id)}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

       
            if label == "person":
                if obj_id in prev_positions:
                    prev_x = prev_positions[obj_id]
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    if prev_x < line_x and cx >= line_x:
                        total_in += 1
                        current_inside += 1
                        with open(csv_file, mode="a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow([timestamp, "IN", total_in, total_out, current_inside])

                   
                    elif prev_x > line_x and cx <= line_x:
                        total_out += 1
                        if current_inside > 0:
                            current_inside -= 1
                        with open(csv_file, mode="a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow([timestamp, "OUT", total_in, total_out, current_inside])

                prev_positions[obj_id] = cx

   
    cv2.line(frame, (line_x, 0), (line_x, frame.shape[0]), (255, 0, 0), 2)

    # Show counts
    cv2.putText(frame, f"IN: {total_in}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"OUT: {total_out}", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, f"INSIDE: {current_inside}", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.imshow("People Counter & Occupancy", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
