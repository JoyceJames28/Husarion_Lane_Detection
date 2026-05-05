import cv2

cap= cv2.VideoCapture('rosbot_track_test_video.mp4')
i=0

while(cap.isOpened()):
    i+=1
    ret, frame = cap.read()
    if ret == False:
        break
    cv2.imwrite('track_pics/clf_test_img'+str(i)+'.jpg',frame)
    #img_file=cv2.imread('track_pics/clf_test_img'+str(i)+'.jpg')