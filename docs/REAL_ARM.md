# Bringing up the real SO-101

The harness is the same for sim and hardware: only the server's backend changes
(`server/robot.py`). Do these steps in order; nothing moves until step 4.

0. **Find the cameras.** `lerobot-find-cameras opencv` saves a picture from each
   index. On a MacBook the built-in camera is often index 0, which pushes the USB
   cameras to 1 and 2. Pass what you find as `--top-cam N --wrist-cam M`.

1. **Find the port and recalibrate.**
   `lerobot-find-port`, then
   `lerobot-calibrate --robot.type=so101_follower --robot.port=<port> --robot.id=my_follower`.
   Move every joint through its full range when asked. A calibration file where a
   joint's range is the full 0..4095 means that joint was not moved.

2. **Check the joint map, torque off.**
   `python scripts/real_check.py --render-zero` renders the model's zero pose to
   `renders/model_zero_pose.png` (upper arm vertical, forearm and gripper forward).
   Hold the arm in that pose and run
   `python scripts/real_check.py --serial-port <port> --set-zero` to save offsets.
   Then `mjpython scripts/real_check.py --serial-port <port> --viewer` and move each
   joint by hand: the sim twin must turn the same way. If one turns the opposite
   way, set its `sign` to -1 in `config/real_joint_map.json`. When all match, set
   `"verified": true`.

3. **Server, still read-only.**
   `python -m server.app --robot real --serial-port <port> --top-cam 1 --wrist-cam 2 --task "put the red cube in the box"`.
   `observe()` works; `move()` is refused with `motion_disabled`; `objects()`
   works once step 5 is done.

4. **First motion.** Add `--allow-motion`. The planner speed limit defaults to
   0.6 rad/s on hardware (`--max-joint-speed`), and every servo target is also
   capped at 3 deg per 20 ms tick next to the driver. Keep a hand on the power
   switch; Ctrl-C stops the server and disables torque.

5. **Perception (`objects()`).** The top camera must stay fixed relative to the robot.
   - `python scripts/calibrate_top_camera.py board`, print `renders/charuco_board.png`
     at 100 %, measure a square (`--square-mm` if not 30).
   - `python scripts/calibrate_top_camera.py intrinsics --cam <top>`: move the board around.
   - `python scripts/calibrate_top_camera.py extrinsics --cam <top> --origin X Y ...`:
     board flat, top edge along robot +x, 3-4 placements spread over the workspace
     (one central placement leaves the camera pose several cm off). Check
     `renders/top_camera_check.png`: the 5 cm grid must sit on the table.
   - `python scripts/tune_colors.py --cam <top>`, look at
     `renders/object_candidates.png`, then name the objects:
     `--object <n> "red cube" 0.03 0.03 --object <m> "blue box" 0.04 0.10`.
   Use saturated object colours that differ from the table. The arm's own pixels
   are masked out using the joint readings, so an object may share the arm's colour.
   Validated in sim with exact calibration: about 1.5 mm median centroid error.

Episodes on the real arm have no automatic success check: label them with
`POST /eval/end_episode {"success": true|false}`. They are recorded to
`datasets/so101_real_cube_in_box` in the same LeRobot format as the sim data.
