import cv2
import numpy as np
import math

def region_of_interest(img):
    """
    Applies an image mask.
    
    Only keeps the region of the image defined by the polygon
    formed from `vertices`. The rest of the image is set to black.
    """
    #defining a blank mask to start with
    mask = np.zeros_like(img)   
    
    #defining a 3 channel or 1 channel color to fill the mask with depending on the input image
    if len(img.shape) > 2:
        channel_count = img.shape[2]  # i.e. 3 or 4 depending on your image
        ignore_mask_color = (255,) * channel_count
    else:
        ignore_mask_color = 255
    
    h,w=img.shape[:2]

    vertices = np.array([[
        [w/4, 3*h/5],
        [0, h],
        [w, h],
        [3*w/4, 3*h/5]           
    ]], dtype=np.int32)

    #filling pixels inside the polygon defined by "vertices" with the fill color    
    cv2.fillPoly(mask, vertices, ignore_mask_color)
    
    #returning the image only where mask pixels are nonzero
    masked_image = cv2.bitwise_and(img, mask)
    return masked_image

def birds_eye_view(img, pt1, pt2, pt3, pt4):

    h,w=img.shape[:2]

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

def lane_warp(img):
    extending_width = 463 #MODIFY HERE
    
    extension = extending_width // 2 # Calculate the amount of extension required on both sides
    extended_img = np.zeros((img.shape[0], img.shape[1] + extending_width, img.shape[2]), dtype=img.dtype) # Create a new array with the required shape and fill it with zeros
    extended_img[:, extension:extension + img.shape[1],] = img # Copy the input image to the middle of the new array

    # cv2.imshow("Resized image", extended_img)
    # cv2.waitKey(0)

    # red_color = (0, 0, 255) #red line
    # thickness = 2 #2 pixels thickness
    # green_color = (0, 255, 0) #green line

    pt1 = (0, 480) #bottom left
    pt2 = (640 + extending_width, 480) #bottom right

    h_i = 247 #estimated from trial & error
    pt_i = (320 + (extending_width//2), h_i) #intersection point

    # cv2.line(extended_img, pt1, pt_i, red_color, thickness)
    # cv2.line(extended_img, pt2, pt_i, red_color, thickness)

    h34 = 308 #estimated from trial & error
    pt3, pt4 = point_generator(pt1, pt2, h_i, h34, extending_width)

    # cv2.line(extended_img, pt1, pt3, green_color, thickness)
    # cv2.line(extended_img, pt2, pt4, green_color, thickness)

    # cv2.imshow("Guidelines image", extended_img)
    # cv2.waitKey(0)

    birds_eye_img = birds_eye_view(extended_img, pt1, pt3, pt4, pt2)

    resized_h = 480 
    resized_w = round(480*100/140) #calculated using pixel to cm ratio, 140 cm = 480 pixels => 100 cm = ? pixels
    dim = (resized_w, resized_h) # resizing to IRL aspect ratio
   
    resized_img = cv2.resize(birds_eye_img, dim, interpolation = cv2.INTER_AREA)

    blue_color = (255, 0, 0) #blue line

    # cv2.line(resized_img, (0, resized_h//2), (resized_w, resized_h//2), blue_color, thickness) #draw a blue line halfway across the resized image for reference measurement purposes

    # cv2.imshow("Lane warp image", resized_img)
    # cv2.waitKey(0)
    return resized_img

def track_points_direction(img_file): #assuming img_file is the image array after reading

    cv2.imshow("Original Image", img_file)
    cv2.waitKey(0)

    warped_img = lane_warp(img_file)
    cv2.imshow("Lane warped Image", warped_img)
    cv2.waitKey(0)

    # Convert the image to grayscale
    gray = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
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
    # ret,thresh = cv2.threshold(blurred,210,255,0)
    # adaptive_threshold = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 81, -40) #for mean c adaptive thresholding
    adaptive_threshold = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 231, -60)
    
    # Display the Binary Image
    # cv2.imshow("Binary Image", thresh)
    # cv2.waitKey(0)    

    # Display the Binary Image after adaptive thresholding
    cv2.imshow("Adaptive Binary Image", adaptive_threshold)
    cv2.waitKey(0)   
    
    #circular structural dilation
    # Create a circular structuring element with a radius of 5 pixels
    # kernel_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # Perform dilation on the binary image
    # dilated_img = cv2.dilate(adaptive_threshold, kernel_d, iterations = 2)
    
    # Display the Dilated Image
    # cv2.imshow("Dilated Image", dilated_img)
    # cv2.waitKey(0)
    
    '''
    #uncomment this when we need to get rid of blobs

    #now we will get rid of everything that aren't lane lines
    # Find the contours of the white blobs
    contours, _ = cv2.findContours(dilated_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter the contours to keep only those that are large
    min_area = 6500 # Set a threshold on the minimum area of the blobs

    non_lane_contours = []

    for contour in contours:
        if cv2.contourArea(contour) < min_area: #when the contour might be the lane
            continue

        #when the contour is something bigger than a dashed lane line
        non_lane_contours.append(contour)

    # Get rid of big contours that aren't important
    cv2.drawContours(dilated_img, non_lane_contours, -1, (0, 0, 0), -1)

    # Show the result
    cv2.imshow("Filled Contours", dilated_img)
    cv2.waitKey(0)

    # Display the image with the region we care about
    masked_img = region_of_interest(dilated_img)
    cv2.imshow("Masked Image", masked_img)
    cv2.waitKey(0)
    '''

    # kernel_e = np.ones((5,5),np.uint8)
    # eroded_img = cv2.erode(dilated_img, kernel_e, iterations=2)

    # Display the Eroded Image
    # cv2.imshow("Eroded Image", eroded_img)
    # cv2.waitKey(0)

    #now we will find the centroids of the lane lines
    # Find the contours of the white blobs
    contours, _ = cv2.findContours(adaptive_threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # black_img = np.zeros_like(eroded_img)

    # approximate lane width, estimated
    min_width = 30 #MODIFY
    max_width = 90 #MODIFY
    
    # approximate lane height, estimated
    min_height = 80 #MODIFY
    max_height = 180 #MODIFY

    # approximate lane area
    min_area = round(min_width * min_height)
    max_area = round(max_width * max_height)

    centroids = []

    for contour in contours:

        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True) #get approx number of sides of the contour
        lane_area = cv2.contourArea(contour)

        x,y,w,h = cv2.boundingRect(contour)
        if w < min_width or w > max_width or h < min_height or h > max_height:
            continue  # ignore rectangles that aren't the expected size
        
        if (lane_area > min_area) and (lane_area < max_area) and (len(approx) == 4): #when the contour might be the lane

            # Compute the moments of the contour
            moments = cv2.moments(contour)
            
            # Compute the center pixel location of the lane
            if moments["m00"] != 0:
                x = int(moments["m10"] / moments["m00"])
                y = int(moments["m01"] / moments["m00"])
                center = (x, y)
                centroids.append(center)
                
                # Draw a circle at the center pixel location
                cv2.circle(warped_img, center, 5, (255, 0, 0), -1)

            continue

    # Display the circles that show the center of the lanes
    # cv2.imshow("Center Pixels", warped_img)
    # cv2.waitKey(0)

    # if len(centroids)==0:
    #     print("ERROR: no lane centroids detected")
    centroids_list = [list(p) for p in centroids]

    return warped_img, centroids_list #this will now contain the center points of the lanes

def filter_centroid_points(img, img_centroids, aspect_ratio_factor, motion_direction = -1, follow_radius = 5.4): # motion_direction = -1 (if right), 0 (if straight), or 1 (if left)
    # filter the center points to 1-3 points, not more than 3
    #initial_num_pts = len(img_centroids)
    print("the initial centroids detected are: ",img_centroids)

    #we will include the current position of the husarion as a point so that the circle will follow the path the husarion is on
    husarion_pos = [83, 568] # the bottom center of the resized warped image MODIFY LATER BASED ON ASPECT RATIO
    img_centroids.append(husarion_pos)
    pts_len = len(img_centroids)
    follow_points1=[] #there will always be at least 2 points, 1 point from husarion pos and at least one lane centroid has to be detected otherwise ? we dont know where to go

    avg_x = 0
    avg_y = 0
      
    #identify horizontal points and get rid of them
    horizontal_pts = [] #this list will contain pairs of points who are horizontal to each other

    if pts_len > 2:
        for c1_pt_i in range(0, pts_len-1): #from the beginning until the second last point
            ptA = img_centroids[c1_pt_i]
            avg_x += ptA[0]
            avg_y += ptA[1]

            if pts_len == 3: #what
                avg_x += img_centroids[c1_pt_i+1][0]
                avg_y += img_centroids[c1_pt_i+1][1]
            
            horizontal_pt_flag = 0

            for c2_pt_i in range(c1_pt_i+1, pts_len): #from the next point until the last point
                ptB = img_centroids[c2_pt_i]
                # print(ptB[0],ptB[1])

                if (ptA[0]-ptB[0] == 0):
                    ptA[0]+=1 #just to avoid zero division error, hopefully 1 pixel will not make a difference in the radius calculation
            
                slopeAB = abs(float((ptA[1] - ptB[1]))/(ptA[0] - ptB[0]))
                if slopeAB < 0.7: #the points are somewhat horizontal to each other
                    horizontal_pts.append([ptA,ptB])
                    horizontal_pt_flag = 1

            if horizontal_pt_flag == 0: #no points are horizontal to the current point
                print("no points are horizontal to the current point")
                follow_points1.append(ptA)
                if (c1_pt_i==(len(img_centroids)-1)): #if the code has reached the second last point and no horizontal points have been detected, then the last point isn't horizontal either
                    follow_points1.append(img_centroids[-1])
            print(follow_points1)             
            print(horizontal_pts)
            print()

        avg_x = avg_x / pts_len
        avg_y = avg_y / pts_len

    else: #if initial_num_pts = 1
        #set average coordinate to the only centroid that has been detected
        avg_x = img_centroids[0][0]
        avg_y = img_centroids[0][1]
        follow_points1.append([avg_x,avg_y])

    print ("The average coordinate is: ",avg_x, avg_y)
                 
    for pt in horizontal_pts: #if horizontal_pts = [], the code will not go inside the for loop
        width1 = pt[0][0]
        width2 = pt[1][0]
        dist1 = abs(width1 - avg_x)
        dist2 = abs(width2 - avg_x)
        if dist1<dist2: #the first point is closer to the average width
            follow_points1.append(pt[0])
        else:
            follow_points1.append(pt[1])

    print("after getting rid of horizontal points: ",follow_points1)

    follow_points2 = []

    if len(follow_points1) > 3: #more than three

        #filter out points who aren't within the accepted width value, based on avg width
        for c_point in follow_points1:
            if (c_point[0] > (avg_x - 120) and c_point[0] < (avg_x + 120)): 
                follow_points2.append(c_point)

        print("points with accepted width values are: ", follow_points2)

        #print("get rid of the higher points") 
        #also sort the points and get rid of points who are too high.
        #if there are only 3 pts, don't remove anything
        sorted_pts = sorted(follow_points2, key=lambda x: x[1], reverse=True)
        print("sorted points: ",sorted_pts)
        follow_points2 = sorted_pts[0:3]
        print("after getting rid of higher pts: ",follow_points2)
              
    elif len(follow_points1) == 3: #if three points
        print("No further modification required")
        follow_points2 = follow_points1

    elif len(follow_points1) == 2: #if only 2 points then add a third point estimating a symmetrical curve to follow
        fp_x = follow_points1[0][0]
        fp_y = follow_points1[0][1]
        ic_x = img_centroids[0][0]
        ic_y = img_centroids[0][1]

        follow_points1.append((ic_x + 1, ic_y + 2* (ic_y - fp_y))) #we add 1 pixel to the x coordinate so that when the slope is calculated in the path_radius function, we won't get zero error                 

        # if the difference is positive = left, if negative = right     
        if ((fp_x - ic_x) > 0) and (motion_direction == -1): #point is on the left and the husarion was previously going right
            motion_direction = 1 #now its going left
            #same radius but now it changed direction, this will happen in the s-shaped track
            #follow_points1.append((ic_x + 1, ic_y +  2 * (ic_y - fp_y))) # add a third point which will be like a mirroring point to the point detected from the camera
        elif ((fp_x - ic_x) < 0) and (motion_direction == 1): #point is on the right and the husarion was previously going left
            motion_direction = -1 #now its going right
            #and again same radius as before 
        #if the point is on the left, and the husarion was previously going left, then continue on that path
        #if the point is on the right, and the husarion was previously going right, then continue on that path

        follow_points2 = follow_points1
    
    #else case would be if len(follow_points1) <= 1
    # but this will never happen since there will always be at least 2 points, 
    # 1 point from husarion pos and at least one lane centroid has to be detected otherwise ? we dont know where to go
 
    
    print("SUCCESS! after reducing pts to only 3: ",follow_points2)


    #calculate follow radius here MODIFY
    pt1, pt2, pt3 = follow_points2
    _ , follow_radius = path_radius(img, pt1, pt2, pt3) #????
    
    follow_radius = follow_radius * aspect_ratio_factor #radius in metres 

    print("radius: ", follow_radius)
    return follow_points2, follow_radius

def path_radius(img, pt1, pt2, pt3):

    #[(103, 659), (61, 491), (78, 167)] #from lane code testing
    # point1 = (103, 659)
    # point2 = (61, 491)
    # point3 = (78, 167)             

    # Calculate the center and radius of the circle that passes through the three points
    x1, y1 = pt1
    x2, y2 = pt2
    x3, y3 = pt3

    # Find midpoints of line segments
    midpoint12 = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    midpoint23 = ((x2 + x3) / 2.0, (y2 + y3) / 2.0)

    # Calculate slopes of line segments
    slope12 = float((y2 - y1)) / (x2 - x1)
    slope23 = float((y3 - y2)) / (x3 - x2)

    # Calculate perpendicular bisectors of line segments
    perp12 = -1 / slope12
    perp23 = -1 / slope23

    # Calculate intercepts of perpendicular bisectors
    intercept12 = midpoint12[1] - perp12 * midpoint12[0]
    intercept23 = midpoint23[1] - perp23 * midpoint23[0]

    # Calculate point of intersection of perpendicular bisectors
    xc = int((intercept23 - intercept12) / (perp12 - perp23))
    yc = int(perp12 * xc + intercept12)

    radius = int(math.sqrt((x1-xc)**2 + (y1-yc)**2))
    # print(radius)

    # Calculate the start and end angles of the arc
    # dx1 = x1 - xc
    # dy1 = y1 - yc
    # dx2 = x3 - xc
    # dy2 = y3 - yc

    # start_angle = math.atan2(dy1, dx1)
    # end_angle = math.atan2(dy2, dx2)

    # Convert angles from radians to degrees
    # start_angle = int(start_angle * 180 / math.pi)
    # end_angle = int(end_angle * 180 / math.pi)
    start_angle = 0
    end_angle = 360

    # Create a black image
    # img = np.zeros((700, 400, 3), np.uint8)

    cv2.circle(img, (x1, y1), 5, (255, 255, 0), -1) #draw yellow circles over the lane centers
    cv2.circle(img, (x2, y2), 5, (255, 255, 0), -1) #draw yellow circles over the lane centers
    cv2.circle(img, (x3, y3), 5, (255, 255, 0), -1) #draw yellow circles over the lane centers

    # Draw the circular arc
    cv2.ellipse(img, (xc, yc), (radius, radius), 0, start_angle, end_angle, (255, 0, 0), 2) # blue circle

    # Display the image
    cv2.imshow('path drawn on image', img)
    cv2.waitKey(0)
    
    return img, radius

def get_point_to_follow(img_centroids):
    num_detected_lanes = len(img_centroids)
    husarion_pos = (172, 597) # estimated position of husarion using aspect ratio

    if num_detected_lanes == 1: #go towards that point
        return img_centroids[0]

    elif num_detected_lanes > 1: #go towards the closest point
        min_h = img_centroids[0][1]
        pt_w = img_centroids[0][0]
        for pt in img_centroids:
            if min_h < pt[1]:
                min_h = pt[1]
                pt_w = pt[0]
        return (pt_w,min_h)
    
    #the else condition will never happen since img_centroids will always return at least 1 pt




#begin reading video

# # Opens the Video file
# cap= cv2.VideoCapture('rosbot_track_test_video.mp4')
i=1500 

img_array = []
                 
while(i<3130):
    i+=10
    # ret, frame = cap.read()
    # if ret == False:
    #     break
    #elif i%10!=0:
    #    continue
    # cv2.imwrite('track_pics/clf_test_img'+str(i)+'.jpg',frame)
    img_file=cv2.imread('track_pics/clf_test_img'+str(i)+'.jpg')
    point_img, img_centroids_list = track_points_direction(img_file)
    print("frame ",i)
    
    # if len(img_centroids_list) > 0:
    #     img_centroids_list, p_radius = filter_centroid_points(point_img, img_centroids_list, aspect_ratio_factor = 0.2917)
    # else:
    #     print("ERROR: no points detected!!! fix!")

    if len(img_centroids_list) == 0:
        print("ERROR: no points detected!!! fix!")
    else:
        # for lane_center in img_centroids_list:
        #     cv2.circle(point_img, lane_center, 5, (0, 0, 255), -1) #draw red circles over the lane centers
        follow_point = get_point_to_follow(img_centroids_list)

    cv2.imshow("Track lane points", point_img)
    cv2.waitKey(0)
        
    # track_point_resized = cv2.resize(point_img, (640, 480), interpolation = cv2.INTER_AREA)

    # cv2.imshow("Resized track lane points", track_point_resized)
    # cv2.waitKey(0)

    # cv2.imwrite('tracking_lane_points_output/lane_point_img'+str(i)+'.jpg',track_point_resized)
    # img_array.append(point_img)
    print("\nprocessing...")

print("done!")
# h = img_array[0].shape[0]
# w = img_array[0].shape[1]
# size=(w,h)

# out = cv2.VideoWriter('track_points_output.mp4',cv2.VideoWriter_fourcc(*'mp4v'), 5, size)
 
# for i in range(len(img_array)):
#     out.write(img_array[i])
# out.release()

cv2.destroyAllWindows()


# img = cv2.imread('track_pics/clf_test_img417.jpg')

# point_img,_ = track_points_direction(img)

# cv2.imshow("Track lane points", point_img)
# cv2.waitKey(0)

# # track_point_resized = cv2.resize(point_img, (640, 480), interpolation = cv2.INTER_AREA)

# # cv2.imshow("Resized track lane points", track_point_resized)
# # cv2.waitKey(0)

# cv2.destroyAllWindows()