from __future__ import print_function
from __future__ import division
import sys
import traceback
import cv2
import numpy as np
import math
import logging
import socket
import threading
import time
import datetime
import lane_detection_test as ld



class lane_detection(object):
    def __init__(self):
            
      """ROS Subscriptions """
      # self.image_sub = rospy.Subscriber("/camera/rgb/image_raw",Image,self.cvt_image) #JOYCE COMMENTED
      
      """ Variables """
      # self.bridge = CvBridge() #JOYCE COMMENTED
      # self.latestImage = None #JOYCE COMMENTED
      self.outputImage = None 
      self.maskedImage = None
      self.binaryImage = None
      self.channelImage = None
      self.maskedRGBImage = None
      self.processedImage = None
      #self.imgRcvd = False #JOYCE COMMENTED
      self.global_fit = None
      
        # Gazebo Variables
      self.corners = np.float32([[44,560], [378,450],[902,450],[1215,560]]) #Gazebo Conde track
      self.boundaries = [([0, 0, 24], [255, 255, 255])] #Gazebo Conde track

      self.intersectionPoint = (0,  0)  
      self.speed = 0.15
      self.flag = 0
      self.avg = 0

    # def cvt_image(self,data):  # JOYCE COMMENTED
    #   try:
    #     self.latestImage = self.bridge.imgmsg_to_cv2(data, "bgr8")	
    #   except CvBridgeError as e:
    #     print(e)
    #   if self.imgRcvd != True:
    #       self.imgRcvd = True    
          
    # def publish(self, image,  bridge,  publisher): # JOYCE COMMENTED
    #     try:
    #         #Determine Encoding
    #         if np.size(image.shape) == 3: 
    #             imgmsg = bridge.cv2_to_imgmsg(image, "bgr8") 
    #         else:
    #             imgmsg = bridge.cv2_to_imgmsg(image, "mono8") 
    #         publisher.publish(imgmsg)  
    #     except CvBridgeError as e:
    #         print(e)

 
    def run(self,img_name):
     
     while True:
    
        # step 1: undistort image
        
        #Define region of interest for cropping
        height = img_name.shape[0]
        width = img_name.shape[1]
        
        # """ Gazebo Conde """ #JOYCE COMMENTED
        # self.vertices = np.array( [[
        #         [2.75*width/5, 3*height/5],
        #         [2.25*width/5, 3*height/5],
        #         [.5*width/5, height], 
        #         [4.5*width/5, height]
        #     ]], dtype=np.int32 )
        
        #JOYCE VERTICES FROM NAVI TRACK
        self.vertices = np.array( [[
                [0, height/2],
                [width, height/2], 
                [width, height],
                [0, height]
            ]], dtype=np.int32 )

        """
        
        # Raspicam 
        original
        self.vertices = np.array( [[
                [2.75*width/5, 3*height/5],
                [2.25*width/5, 3*height/5],
                [.5*width/5, height], 
                [4.5*width/5, height]
            ]], dtype=np.int32 )
        
        self.vertices = np.array( [[
                [3.75*width/5, 2*height/5],
                [1.25*width/5, 2*height/5],
                [.05*width/5, height], 
                [4.95*width/5, height]
            ]], dtype=np.int32 )
        """
    
        self.maskedImage = ld.region_of_interest(img_name, self.vertices)
        
        # step 2: perspective transform
        self.warpedImage,  _,  _ = ld.perspective_transform(self.maskedImage, self.corners)
        
        # step 3: detect binary lane markings
        #self.binaryImage,  self.channelImage = ld.HLS_sobel(self.warpedImage)
        self.binaryImage = ld.binary_thresh(self.warpedImage,  self.boundaries,  'HSV')     #RGB or HSV
        
        # step 4: fit polynomials
        if self.global_fit is not None:
            ploty, fitx, fit = ld.fast_fit_polynomials(self.binaryImage,  self.global_fit)
        else:
            ploty, fitx, fit = ld.fit_polynomials(self.warpedImage, self.binaryImage)
        
        self.global_fit = fit
        
        if self.binaryImage is not None:

            data = cv2.cvtColor(self.binaryImage, cv2.COLOR_GRAY2BGR)
            
            r1, g1, b1 = 255, 255, 255 # Original value
            r2, g2, b2 = 255, 0, 0 # Value that we want to replace it with

            red, green, blue = data[:,:,0], data[:,:,1], data[:,:,2]
            mask = (red == r1) & (green == g1) & (blue == b1)
            data[:,:,:3][mask] = [b2, g2, r2]
            
            output = cv2.bitwise_and(self.warpedImage, self.warpedImage,  mask = self.binaryImage)   #Returns an RGB image                 

            _,  src,  dst = ld.perspective_transform(img_name, self.corners)
            Minv = cv2.getPerspectiveTransform(dst, src)
            
            newwarp = cv2.warpPerspective(data, Minv, (img_name.shape[1], img_name.shape[0]))
            
            self.maskedRGBImage = cv2.addWeighted(newwarp, 1, img_name, 2.0, 0)                 
        
        if fitx.shape[0] >1:
            
            # step 5: draw lane             
            self.processedImage = ld.render_lane(self.maskedRGBImage, self.corners, ploty, fitx) 

            # step 6: print curvature
            #self.curv = get_curvature(ploty, fitx)     

            # step 6: Calculate Setpoint
            pts = np.vstack((fitx,ploty)).astype(np.float64).T
            #self.avg = ld.movingAverage(self.avg, pts[-1][0],  N=20) # Elegoo Kitchen
            self.avg = ld.movingAverage(self.avg, pts[-1][0],  N=1) # Gazebo
            self.intersectionPoint = np.array([self.avg])
            
            # Draw the Setpoint onto the warped blank image
            radius = 5
            self.circle_image = self.processedImage.astype(int)
            self.intersectionPoint = self.processedImage.astype(int)
            cv2.circle(self.circle_image,(self.intersectionPoint, (self.circle_image.shape[0]-radius)), radius, (255,255,0), -1)
            self.processedImage = self.circle_image.astype(np.float64)
            
            # step 6: Adjust Motors JOYCE COMMENTED
            # self.flag = control.adjustMotorSpeed(img_name,  self.intersectionPoint,  self.speed,  self.cmdVelocityPub, self.cmdVelocityStampedPub, self.flag)
        else:
            self.processedImage = img_name
            
        # Publish Processed Image
        self.outputImage = self.processedImage
        return self.outputImage




# main code starts

# Opens the Video file
cap= cv2.VideoCapture('rosbot_track_test_video.mp4')
i=0

img_array = []

cld = lane_detection()
while(cap.isOpened()):
    i+=1
    ret, frame = cap.read()
    if ret == False:
        break
    elif i%10==0:
        continue
    cv2.imwrite('track_pics/clf_test_img'+str(i)+'.jpg',frame)
    img_file=cv2.imread('track_pics/clf_test_img'+str(i)+'.jpg')
    img_array.append(cld.run(img_file))



h = img_array.shape[0]
w = img_array.shape[1]
size=(w,h)

out = cv2.VideoWriter('clf_test_output.avi',cv2.VideoWriter_fourcc(*'DIVX'), 5, size)
 
for i in range(len(img_array)):
    out.write(img_array[i])
out.release()



cap.release()
cv2.destroyAllWindows()