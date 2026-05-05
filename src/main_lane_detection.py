"""Husarion ROSbot lane detection (OpenCV + ROS).

This script was selected as the "final" competition version based on file
modification time (most recently updated around March 2023) and then refactored
for clarity and portfolio readability.
"""

from __future__ import annotations

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image

# ---- ROS topics (adjust if your robot uses different names) ----
DEFAULT_IMAGE_TOPIC = "/camera/rgb/image_raw"
DEFAULT_CMD_VEL_TOPIC = "/cmd_vel"


class LaneDetector:
    """ROS node that detects lane markers and commands robot motion.

    High-level flow:
    - ROS `Image` callback converts the frame to OpenCV format
    - OpenCV pipeline warps the lane view and finds lane-marker centroids
    - A simple controller chooses a follow point and publishes `/cmd_vel`
    """

    def __init__(
        self,
        image_topic: str = DEFAULT_IMAGE_TOPIC,
        cmd_vel_topic: str = DEFAULT_CMD_VEL_TOPIC,
    ) -> None:
        self.bridge = CvBridge()
        self.cmd_pub = rospy.Publisher(cmd_vel_topic, Twist, queue_size=1)
        self.last_error_x: float = 0.0

        self.image_sub = rospy.Subscriber(image_topic, Image, self.camera_callback)

    # -----------------------
    # ROS callback + control
    # -----------------------
    def camera_callback(self, msg: Image) -> None:
        """Handle an incoming camera frame, then publish a motion command."""
        try:
            frame_bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            rospy.logwarn(f"cv_bridge conversion failed: {e}")
            return

        debug_img, centroids = self.detect_lane_centroids(frame_bgr)
        cmd = self.compute_twist_from_centroids(centroids, image_width=debug_img.shape[1])
        self.cmd_pub.publish(cmd)

    def compute_twist_from_centroids(self, centroids: list[tuple[int, int]], image_width: int) -> Twist:
        """Convert detected lane centroids into a `/cmd_vel` Twist.

        Uses a simple PD controller on the horizontal pixel error between the chosen
        follow point and the image center.
        """
        cmd = Twist()

        if not centroids:
            # Recovery behavior: rotate slowly in the direction of the last known error.
            cmd.linear.x = 0.0
            if self.last_error_x > 0:
                cmd.angular.z = -0.3
            elif self.last_error_x < 0:
                cmd.angular.z = 0.3
            else:
                cmd.angular.z = 0.0
            return cmd

        follow_pt = self.choose_follow_point(centroids)
        error_x = float(follow_pt[0] - (image_width / 2.0))

        kp = 0.003
        kd = 0.007
        angular_z = kp * error_x + kd * (error_x - self.last_error_x)
        self.last_error_x = error_x

        # Speed reduces as error grows (more turning -> slower forward motion).
        max_speed = 0.5
        cmd.linear.x = min(((1 - abs(error_x) / (image_width / 2.0)) ** 2.2), max_speed)

        # Clamp angular and match original sign convention.
        angular_limit = 7.0
        angular_z = max(min(angular_z, angular_limit), -angular_limit)
        cmd.angular.z = -angular_z

        return cmd

    def choose_follow_point(self, centroids: list[tuple[int, int]]) -> tuple[int, int]:
        """Select the point the robot should steer toward.

        Strategy: pick the centroid with the largest y (closest to the robot in the warped view).
        """
        return max(centroids, key=lambda p: p[1])

    # -----------------------
    # OpenCV processing
    # -----------------------
    def detect_lane_centroids(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Run the image-processing pipeline and return (debug_image, centroids)."""
        warped = self.warp_lane_view(frame_bgr)
        binary = self.threshold_lane_markers(warped)
        centroids = self.extract_marker_centroids(binary, debug_image=warped)
        return warped, centroids

    def threshold_lane_markers(self, warped_bgr: np.ndarray) -> np.ndarray:
        """Create a binary image where lane markers appear as white blobs."""
        gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        return cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            231,
            -60,
        )

    def extract_marker_centroids(self, binary: np.ndarray, debug_image: np.ndarray | None = None) -> list[tuple[int, int]]:
        """Extract lane-marker centroids from a binary mask via contour filtering."""
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Filter rectangles based on expected marker dimensions in pixels (tuned empirically).
        min_width, max_width = 30, 90
        min_height, max_height = 80, 180
        min_area = min_width * min_height
        max_area = max_width * max_height

        centroids: list[tuple[int, int]] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < min_width or w > max_width or h < min_height or h > max_height:
                continue

            approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
            area = cv2.contourArea(contour)
            if not (min_area < area < max_area) or len(approx) != 4:
                continue

            m = cv2.moments(contour)
            if m["m00"] == 0:
                continue

            cx = int(m["m10"] / m["m00"])
            cy = int(m["m01"] / m["m00"])
            centroids.append((cx, cy))

            if debug_image is not None:
                cv2.circle(debug_image, (cx, cy), 5, (255, 0, 0), -1)

        return centroids

    # -----------------------
    # Perspective warp helpers
    # -----------------------
    def warp_lane_view(self, img_bgr: np.ndarray) -> np.ndarray:
        """Warp the camera image into a bird's-eye view of the lane area."""
        extending_width = 463  # tuned by trial-and-error in the original project

        extension = extending_width // 2
        extended = np.zeros(
            (img_bgr.shape[0], img_bgr.shape[1] + extending_width, img_bgr.shape[2]),
            dtype=img_bgr.dtype,
        )
        extended[:, extension : extension + img_bgr.shape[1]] = img_bgr

        pt1 = (0, 480)  # bottom-left
        pt2 = (640 + extending_width, 480)  # bottom-right
        h_i = 247
        h34 = 308
        pt3, pt4 = self._generate_top_points(pt1, pt2, h_i=h_i, h34=h34, width=extending_width)

        birds_eye = self._birds_eye_view(extended, pt1, pt3, pt4, pt2)

        # Resize to approximate real-world aspect ratio the original tuning assumed.
        resized_h = 480
        resized_w = int(round(480 * 100 / 140, 0))
        return cv2.resize(birds_eye, (resized_w, resized_h), interpolation=cv2.INTER_AREA)

    def _birds_eye_view(
        self,
        img_bgr: np.ndarray,
        pt1: tuple[int, int],
        pt2: tuple[int, int],
        pt3: tuple[int, int],
        pt4: tuple[int, int],
    ) -> np.ndarray:
        """Apply a perspective transform using four corner points."""
        h, w = img_bgr.shape[:2]

        input_pts = np.float32([[pt1[0], pt1[1]], [pt2[0], pt2[1]], [pt3[0], pt3[1]], [pt4[0], pt4[1]]])
        output_pts = np.float32([[0, h], [0, 0], [w, 0], [w, h]])

        m = cv2.getPerspectiveTransform(input_pts, output_pts)
        return cv2.warpPerspective(img_bgr, m, (w, h), flags=cv2.INTER_LINEAR)

    def _generate_top_points(
        self,
        pt1: tuple[int, int],
        pt2: tuple[int, int],
        h_i: int,
        h34: int,
        width: int,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Estimate the top two points of the trapezoid used for perspective warp."""
        pt_i = (320 + (width // 2), h_i)

        slope1 = float((pt_i[1] - pt1[1])) / (pt_i[0] - pt1[0])
        w1 = int(pt_i[0] - ((pt_i[1] - h34) / slope1))

        slope2 = float((pt_i[1] - pt2[1])) / (pt_i[0] - pt2[0])
        w2 = int(pt_i[0] - ((pt_i[1] - h34) / slope2))

        return (w1, h34), (w2, h34)


def main() -> None:
    rospy.init_node("lane_detection_node", anonymous=True)
    _detector = LaneDetector()
    try:
        rospy.spin()
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
