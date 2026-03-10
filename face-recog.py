import cv2
face_casecade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')# created object 
#start webcam to show img in frame
webcam = cv2.VideoCapture(0) # 0 means first webcam
while True:
    _,img = webcam.read() # read the current frame img
    # we will check img that whether is there any face in frame or not through grayscale
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY) # convert the img to gray scale
    faces = face_casecade.detectMultiScale(gray,1.5,4) # detect the face in gray scale img
    for (x,y,w,h) in faces:
        cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),3) # draw rectangle around the face
    cv2.imshow('Face Detection',img) # show the current frame
    
    key = cv2.waitKey(10) # wait for 10ms
    if key == 27: # if the key is ESC
        break
webcam.release() # release the webcam
cv2.destroyAllWindows() # close all windows

