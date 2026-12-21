import cv2 as cv
import mediapipe as mp


image = cv.imread('person.jpg')
#detecting the face
faceDetection = mp.solutions.face_detection
H,W,_ = image.shape
with faceDetection.FaceDetection(min_detection_confidence=0.5,model_selection=0) as fd:
    imageInRGB = cv.cvtColor(image,cv.COLOR_BGR2RGB)
    output = fd.process(imageInRGB)
    if output.detections is not None:
        for detection in output.detections:
                location_data = detection.location_data
                boundaryBox = location_data.relative_bounding_box
                x1,y1,w,h = boundaryBox.xmin,boundaryBox.ymin,boundaryBox.width,boundaryBox.height
                x1 = int(x1*W)
                y1 = int(y1*H)
                x2 = int(x1+w*W)
                y2 = int(y1+h*H)
                #blur the face
                image[y1:y2,x1:x2,:] = cv.blur(image[y1:y2,x1:x2,:],(100,100))

cv.imshow("person",image)
cv.waitKey(0)


