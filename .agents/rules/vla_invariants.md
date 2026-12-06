# VLA Thesis Hard Constraints
1. LightNav-0 is the ONLY AI/VLM model. NEVER add YOLO, SAM, SAM2, Depth Anything, MiDaS, or any external AI detection/segmentation/tracking model.
2. NEVER modify Raspberry Pi scripts, ESP32-S3 firmware, encoder TPR, encoder signs, motor mapping, or PI gains.
3. NEVER hardcode object colors, classes, or specific furniture shapes (e.g., chair, blue water jug).
4. NEVER overwrite or fabricate values in robot_geometry.json or floor calibration files; if a hardware measurement or file is missing, stop and ask the user.
5. STOP Supervisor contract: an accepted fresh task-matched model STOP immediately commands ZERO velocity, clears active plan/goal, latches terminal state, and forbids any module from emitting non-zero velocity afterward.
6. Local obstacle avoidance must use classical geometry/computer vision only (camera calibration, homography/IPM, swept rectangular footprint, local trajectory rollout) and only activate when the native LightNav waypoint is unsafe.
7. Always present an Implementation Plan before editing multiple files, and never claim real-robot PASS from unit tests or synthetic replays.