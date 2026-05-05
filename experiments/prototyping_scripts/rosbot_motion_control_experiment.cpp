#include <ros/ros.h>
#include <geometry_msgs/Twist.h>
#include <cmath>

int main(int argc, char** argv) {
    ros::init(argc, argv, "turn_robot_node");
    ros::NodeHandle nh;

    ros::Publisher cmd_vel_pub = nh.advertise<geometry_msgs::Twist>("/cmd_vel", 10);

    // Set the constant angular velocity in radians per second
    double w = 0.5;

    // Get user input for the angle to turn in degrees
    double theta_degrees;
    std::cout << "Enter angle to turn in degrees: ";
    std::cin >> theta_degrees;

    // Convert the angle to radians
    double theta = theta_degrees * M_PI / 180.0;

    // Calculate the time to turn for the given angle
    double time_to_turn = theta / w;

    // Create a Twist message with only angular velocity
    geometry_msgs::Twist twist_msg;
    twist_msg.angular.z = w;

    ros::Time start_time = ros::Time::now();

    while (ros::ok() && (ros::Time::now() - start_time).toSec() < time_to_turn) {
        // Publish Twist message to /cmd_vel topic
        cmd_vel_pub.publish(twist_msg);

        ros::spinOnce();
    }

    // Stop the robot by publishing a Twist message with zero velocities
    twist_msg.linear.x = 0.0;
    twist_msg.angular.z = 0.0;
    cmd_vel_pub.publish(twist_msg);

    return 0;
}
