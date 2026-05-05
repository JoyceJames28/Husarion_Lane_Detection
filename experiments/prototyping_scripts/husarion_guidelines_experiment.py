#this code will be used to test if getperspectivetransform can accurately extract distances from an image of marked distances


import cv2
import numpy as np


def birds_eye_view(img, pt1, pt2, pt3, pt4):


    h,w=img.shape[:2]
    # print(h,w)


    input_pts = np.float32([[pt1[0],pt1[1]],
                            [pt2[0],pt2[1]],
                            [pt3[0],pt3[1]],
                            [pt4[0],pt4[1]]])


    output_pts = np.float32([[0, h],
                            [0, 0],
                            [w, 0],
                            [w, h]])


    # Compute the perspective transform M
    M = cv2.getPerspectiveTransform(input_pts,output_pts)          
    birds_eye_img = cv2.warpPerspective(img,M,(w, h),flags=cv2.INTER_LINEAR)


    # cv2.imshow("Bird's eye view", birds_eye_img)
    # cv2.waitKey(0)


    return birds_eye_img


def point_generator(pt1, pt2, h_i,  h34, width): #bottom two points and the height at which the top points are to be calculated
    pt_i = (320 + (width//2), h_i) #intersection point


    slope1 = float((pt_i[1]-pt1[1]))/(pt_i[0]-pt1[0])
    w1 = int(pt_i[0] - ((pt_i[1]-h34)/slope1))


    slope2 = float((pt_i[1]-pt2[1]))/(pt_i[0]-pt2[0])
    w2 = int(pt_i[0] - ((pt_i[1]-h34)/slope2))


    # print((w1,h),(w2,h))


    return (w1,h34),(w2,h34)


def extend_image(image, width):
    # Calculate the amount of extension required on both sides
    extension = width // 2

    # Create a new array with the required shape and fill it with zeros
    extended_image = np.zeros((image.shape[0], image.shape[1] + width, image.shape[2]), dtype=image.dtype)

    # Copy the input image to the middle of the new array
    extended_image[:, extension:extension + image.shape[1],] = image

    return extended_image


def lane_warp(img):
    extending_width = 463 #MODIFY HERE
    extended_img = extend_image(img, extending_width)


    cv2.imshow("Resized image", extended_img)
    cv2.waitKey(0)


    red_color = (0, 0, 255) #red line
    thickness = 2 #2 pixels thickness


    pt1 = (0, 480) #bottom left
    pt2 = (640 + extending_width, 480) #bottom right


    h_i = 247 #MODIFY HERE
    pt_i = (320 + (extending_width//2), h_i) #intersection point


    cv2.line(extended_img, pt1, pt_i, red_color, thickness)
    cv2.line(extended_img, pt2, pt_i, red_color, thickness)


    h34 = 308 #MODIFY HERE
    pt3, pt4 = point_generator(pt1, pt2, h_i, h34, extending_width)


    green_color = (0, 255, 0) #green line


    cv2.line(extended_img, pt1, pt3, green_color, thickness)
    cv2.line(extended_img, pt2, pt4, green_color, thickness)


    cv2.imshow("Guidelines image", extended_img)
    cv2.waitKey(0)


    birds_eye_img = birds_eye_view(extended_img, pt1, pt3, pt4, pt2)


    resized_w = 343 #MODIFY HERE
    resized_h = 480 #MODIFY HERE
    dim = (resized_w, resized_h) # resizing to IRL aspect ratio
   
    resized_img = cv2.resize(birds_eye_img, dim, interpolation = cv2.INTER_AREA)


    blue_color = (255, 0, 0) #blue line


    cv2.line(resized_img, (0, resized_h//2), (resized_w, resized_h//2), blue_color, thickness) #draw a blue line halfway across the resized image for reference measurement purposes


    cv2.imshow("Lane warp image", resized_img)
    cv2.waitKey(0)


husarion_img = cv2.imread('husarion_guidelines_1.jpg')


cv2.imshow("Original image", husarion_img)
cv2.waitKey(0)


lane_warp(husarion_img)
