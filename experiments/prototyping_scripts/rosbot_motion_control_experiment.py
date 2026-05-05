#!/usr/bin/env python

import rospy
from geometry_msgs.msg import Twist
import math

if __name__ == '__main__':
    rospy.init_node('turn_robot_node')
    cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)

    while not rospy.is_shutdown():
        # Get user input for the angle to turn in degrees
        theta_degrees = float(input("Enter angle to turn in degrees: "))
        dist_m = float(input("Enter distance to move in meters: "))

        if theta_degrees < 0: # Set the constant angular velocity in radians per second
            w = -0.5
        else:
            w = 0.5

        # Convert the angle to radians
        theta = math.radians(theta_degrees)

        v = 1.0 #max linear velocity

        # Calculate the time to turn for the given angle
        time_to_turn = round(theta / w)
        time_to_move_forward = (dist_m/v)*1000000000

        # Create a Twist message with only angular velocity
        twist_msg = Twist()
        twist_msg.linear.x = 0.0
        twist_msg.angular.z = w

        w_start_time = rospy.Time.now()

        while ((not rospy.is_shutdown()) and (((rospy.Time.now() - w_start_time).to_sec()) < time_to_turn)):
            # Publish Twist message to /cmd_vel topic
            cmd_vel_pub.publish(twist_msg)

        v_start_time = rospy.Time.now()
        twist_msg.linear.x = v
        twist_msg.angular.z = 0.0

        while ((not rospy.is_shutdown()) and (((rospy.Time.now() - v_start_time).to_nsec()) < time_to_move_forward)):
            # Publish Twist message to /cmd_vel topic
            cmd_vel_pub.publish(twist_msg)

        # Stop the robot by publishing a Twist message with zero velocities
        twist_msg.linear.x = 0.0
        twist_msg.angular.z = 0.0
        cmd_vel_pub.publish(twist_msg)

        opt = str(input("Would you like to continue? y/n: "))
        if opt == 'n':
            break

