import cv2 

#----Load HAAR-CASCADE----#
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to open camera")
        break

    ##---Converting to Grey Scale-----#
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    ##--Detect Faces----#
    faces = face_cascade.detectMultiScale(
        grey,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    ##---DRAW RECTANGLE___#

    for(x, y, w, h) in faces:
        cv2.rectangle(
            frame,
            (x,y),
            (x + w, y + h),
            (0,0,255),
            3
        )

        cv2.imshow("Face Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

