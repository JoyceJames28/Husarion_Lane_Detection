# Husarion ROSbot Autonomous Lane Detection

Autonomous lane detection and lane following for a Husarion ROSbot using a classical OpenCV pipeline and a simple PD steering controller.

## Project overview

This project subscribes to the robot’s RGB camera stream, detects lane markers in real time, and publishes velocity commands to keep the robot centered in the lane. The repository is organized for portfolio review: the final competition script is in `src/`, while older iterations and testing scripts live in `experiments/`.

## Tech stack

- **Robot**: Husarion ROSbot
- **Middleware**: ROS (topics: camera `Image` + `/cmd_vel` `Twist`)
- **Vision**: OpenCV
- **Language**: Python

## System architecture (camera → OpenCV → motor commands)

The main runtime loop lives in `src/main_lane_detection.py`:

1. **Camera input**: ROS subscriber receives `sensor_msgs/Image` frames.
2. **Frame conversion**: `cv_bridge` converts the ROS message to an OpenCV BGR image.
3. **Perspective warp**: the image is warped into a bird’s-eye lane view to make lane markers easier to detect.
4. **Preprocessing**:
   - grayscale conversion
   - Gaussian blur (noise reduction)
5. **Segmentation**: adaptive thresholding produces a binary mask highlighting bright lane-marker regions.
6. **Feature extraction**: contours are filtered by expected rectangle size/area; centroids of valid lane-marker blobs are computed.
7. **Follow-point selection**: the centroid closest to the robot (largest y in the warped image) is chosen as the follow point.
8. **Control**:
   - compute horizontal pixel error from image center
   - PD controller converts error → angular velocity
   - forward speed is reduced when turning sharply
9. **Command output**: publish `geometry_msgs/Twist` on `/cmd_vel`.

## Repository structure

```text
Husarion_Lane_Detection/
├─ src/
│  └─ main_lane_detection.py
├─ experiments/
│  ├─ prototyping_scripts/
│  │  ├─ extract_frames_from_video.py
│  │  ├─ husarion_guidelines_experiment.py
│  │  ├─ python_loop_scratchpad.py
│  │  ├─ rosbot_motion_control_experiment.py
│  │  ├─ rosbot_motion_control_experiment.cpp
│  │  └─ steering_angle_experiment.py
│  ├─ early_lane_detection_draft.py
│  ├─ early_center_line_following_experiment.py
│  ├─ lane_detection_2023_02_23.py
│  ├─ lane_detection_2023_02_25.py
│  ├─ lane_detection_sanity_check.py
│  ├─ lane_detection_modification_experiment.py
│  └─ lane_detection_debugging_notes.py
├─ launch/
│  ├─ rover_dbw.launch
│  ├─ rover_dbw_cam.launch
│  ├─ rover_teleop.launch
│  └─ webcam.launch
├─ config/
│  └─ rover_teleop.yaml
├─ docs/
│  └─ assets/
│     ├─ screen-capture.webm
│     ├─ track_regions.jpeg
│     ├─ track_setup_01.jpeg
│     ├─ track_setup_02.jpeg
│     ├─ (more track_setup_*.jpeg)
│     └─ lane_following_demo_08.mp4
├─ outputs/              # ignored (generated images/videos)
├─ code/                 # intentionally gitignored (external packages + raw videos)
└─ .gitignore
```

Note: the `code/` directory is intentionally ignored via `.gitignore` to avoid uploading uncredited external packages and any raw media files.

