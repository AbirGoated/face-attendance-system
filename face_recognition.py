import numpy as np
import cv2 as cv
import os
from datetime import datetime

def mark_attendance(name):
    filename = 'attendance.csv'
    now = datetime.now()
    date = now.strftime('%Y-%m-%d')
    time = now.strftime('%H:%M:%S')

    with open(filename, 'r+') as f:
        records = f.readlines()
        names_today = []
        for line in records[1:]:
            data = line.strip().split(',')

            if len(data) >= 3:
                record_date = data[1]
                record_name = data[0]

                if record_date == date:
                    names_today.append(record_name)

        if name not in names_today:
            f.write(f'{name},{date},{time}\n')
            print(f"Attendance marked for {name}")

haar_cascade = cv.CascadeClassifier('haar_face.xml')

p = []
for i in os.listdir(r'C:\Users\abirs\Desktop\attendance\faces\train'):
    p.append(i)


features = np.load('features.npy', allow_pickle=True)
labels = np.load('labels.npy')

face_recognizer = cv.face.LBPHFaceRecognizer_create()
face_recognizer.read('face_trained.yml')

capture = cv.VideoCapture(0)
while True:
    isTrue, frame = capture.read()
    frame = cv.flip(frame, 1)
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    face_rect = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
    for (x, y, w, h) in face_rect:
        faces_roi = gray[y:y+h, x:x+w]
        label, confidence = face_recognizer.predict(faces_roi)
        name = str(p[label])

        print(f'Label = {label} with a confidence of {confidence}')
        cv.putText(frame, str(p[label]), (20, 20), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), thickness=2)
        cv.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), thickness=2)
    cv.imshow('Video', frame)
    if cv.waitKey(20) & 0xFF == ord('q'):
        print("Existing...")
        break

    mark_attendance(name)