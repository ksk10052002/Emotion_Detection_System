import cv2
from fer import Video
from fer import FER

##-----Intialize emotion detector--##
detector = FER( mtcnn=True)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera not working")
        break
    frame = cv2.flip(frame, 1)
    ##-------Detect Emotions-----#
    results = detector.detect_emotions(frame)

    ##----------Process each detected Face----#
    for result in results:
        x,y,w,h= result['box']
        
        #--Emotions Dictinary
        emotions = result["emotions"]

        ## get highest confidence emotion 
        emotion_name = max(emotions,key=emotions.get)
        confidence = emotions[emotion_name]

        #--Drawing REctangle--##
        cv2.rectangle(
            frame,
            (x,y),
            (x+w, y+h),
            (0, 0, 255),
            2
        )

        # -- Text Display --
        text = f"{emotion_name}:{confidence:.2f}"
    
        cv2.putText(
            frame,
            text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()