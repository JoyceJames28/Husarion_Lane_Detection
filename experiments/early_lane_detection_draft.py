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

img = cv2.imread('track_pics/clf_test_img451.jpg')
cv2.imshow("Original Image", img)
cv2.waitKey(0)

# Convert the image to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imshow("Grayscale", gray)
cv2.waitKey(0)

# Define the kernel size and standard deviation for the Gaussian Blur
kernel_size = (5, 5) #or(7, 7) might also be good
sigma = 1.0 #0 does nothing, and 1 is in general good but we can adjust this with trial and error

# Apply the Gaussian Blur
blurred = cv2.GaussianBlur(gray, kernel_size, sigma)
cv2.imshow("Blurred", blurred)
cv2.waitKey(0)

# apply thresholding to convert grayscale to binary image
ret,thresh = cv2.threshold(blurred,180,255,0)

# Display the Binary Image
cv2.imshow("Binary Image", thresh)
cv2.waitKey(0)

h,w=img.shape[:2]

vertices = np.array([[
    # [0,h],
    # [w,h],
    # [w, 3*h/5],
    # [w/2, 3*h/5]
    [w/4, 3*h/5],
    [0,h],
    [w,h],
    [3*w/4, 3*h/5]    

]], dtype=np.int32)

masked_img = ld.region_of_interest(thresh, vertices)
cv2.imshow("Masked Image", masked_img)
cv2.waitKey(0)



#warpping image perspective

# All points are in format [cols, rows]
pt_A = [w/6, 9*h/16]
pt_B = [0, h]
pt_C = [w, h]
pt_D = [5*w/6, 9*h/16]

# Here, I have used L2 norm. You can use L1 also.
width_AD = np.sqrt(((pt_A[0] - pt_D[0]) ** 2) + ((pt_A[1] - pt_D[1]) ** 2))
width_BC = np.sqrt(((pt_B[0] - pt_C[0]) ** 2) + ((pt_B[1] - pt_C[1]) ** 2))
maxWidth = max(int(width_AD), int(width_BC))


height_AB = np.sqrt(((pt_A[0] - pt_B[0]) ** 2) + ((pt_A[1] - pt_B[1]) ** 2))
height_CD = np.sqrt(((pt_C[0] - pt_D[0]) ** 2) + ((pt_C[1] - pt_D[1]) ** 2))
maxHeight = max(int(height_AB), int(height_CD))

# input_pts = np.float32([pt_A, pt_B, pt_C, pt_D])
input_pts = np.float32(vertices[0])

# output_pts = np.float32([[0, 0],
#                         [0, maxHeight - 1],
#                         [maxWidth - 1, maxHeight - 1],
#                         [maxWidth - 1, 0]])

output_pts = np.float32([[0, 0],
                        [0, 2*h],
                        [w, 2*h],
                        [w, 0]])
print(input_pts)
# Compute the perspective transform M
M = cv2.getPerspectiveTransform(input_pts,output_pts)          
masked_warped_img = cv2.warpPerspective(masked_img,M,(w, 2*h),flags=cv2.INTER_LINEAR)
warped_img = cv2.warpPerspective(img,M,(w, 2*h),flags=cv2.INTER_LINEAR)

cv2.imshow("Warped", masked_warped_img)
cv2.waitKey(0)



# Apply Canny Edge Detector to the blurred image
edges = cv2.Canny(masked_warped_img, 50, 150)

# Show the binary edge map
cv2.imshow("Edges", edges)
cv2.waitKey(0)

minLineLength = 3 #trial & error values
maxLineGap = 4 #trial & error values
lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength, maxLineGap) # change these parameters JOYCE COME BACK HERE

# Draw the lines on a copy of the image
img_lines = warped_img.copy()
for line in lines:
    x1, y1, x2, y2 = line[0]
    cv2.line(img_lines, (x1, y1), (x2, y2), (0, 0, 255), 2)

cv2.imshow("Probabilistic Hough Line Transform", img_lines)
cv2.waitKey(0)

lane_img, intersectionPoint, lSlope = ld.draw_lane_lines(warped_img, lines)

cv2.imshow("Lanes drawn on image", lane_img)
cv2.waitKey(0)

print("Slope of the line: ", lSlope)

cv2.destroyAllWindows()