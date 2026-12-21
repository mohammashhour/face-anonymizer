import cv2 as cv
import mediapipe as mp
import argparse

def process_image(img,fd):
    H,W,_ = img.shape
    imageInRGB = cv.cvtColor(img,cv.COLOR_BGR2RGB)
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
                img[y1:y2,x1:x2,:] = cv.blur(img[y1:y2,x1:x2,:],(100,100))
    return img

parser = argparse.ArgumentParser()

parser.add_argument("--mode", default="camera",
                    choices=["image", "camera"])
args = parser.parse_args()

#detecting the face
faceDetection = mp.solutions.face_detection

with faceDetection.FaceDetection(min_detection_confidence=0.5,model_selection=0) as fd:

    if args.mode == "image":
        image = cv.imread('person.jpg')
        img = process_image(image,fd)
        cv.imshow("Person",img)
        cv.waitKey(0)
    elif args.mode == "camera":
        cap= cv.VideoCapture(0)
        while True:
            _, frame = cap.read()
            if not _:
                break
            img = process_image(frame,fd)
            cv.imshow("Camera", img)

            if cv.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
    cv.destroyAllWindows()
