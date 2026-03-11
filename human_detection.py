import cv2
from ultralytics import YOLO

model=YOLO("yolov8n.pt")  # yolov8n model called
vid=cv2.VideoCapture(r"C:\Users\Dave Roshan\OneDrive\Desktop\CV_plan\People Walking Free Stock Footage, Royalty-Free No Copyright Content [YzcawvDGe4Y].mp4")

while True:
    ret,frame=vid.read()
    if not ret:
        break
    results=model(frame) # results object where yolov8n detects humans per frame
    
    for result in results:  # for every humans detected
        boxes=result.boxes.xyxy  # bboc co-ord
        class_id=result.boxes.cls # 0=human etc
        confidences=result.boxes.conf # confidence that it is a human

        for i , cls in enumerate(class_id): # iterates through every human detected
            if int(cls)==0: # if human   [0=human,1=cycle,2=car...]
                x1,y1,x2,y2=boxes[i]
                conf=confidences[i]
                cv2.rectangle(frame,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),3)
                cv2.putText(frame, f"Person {conf:.2f}", (int(x1), int(y1)-5),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    cv2.imshow("Humans:",frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

vid.release()
cv2.destroyAllWindows()
