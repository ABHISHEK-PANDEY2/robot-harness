# Bringing up the real SO-101

The harness is the same for sim and hardware: only the server's backend changes
(`server/robot.py`). Do these steps in order; nothing moves until step 4.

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
   `python -m server.app --robot real --serial-port <port> --task "put the red cube in the box"`.
   `observe()` works (cameras: index 0 = wrist, 1 = top); `move()` is refused with
   `motion_disabled`; `objects()` is not available yet.

4. **First motion.** Add `--allow-motion`. The planner speed limit defaults to
   0.6 rad/s on hardware (`--max-joint-speed`), and every servo target is also
   capped at 3 deg per 20 ms tick next to the driver. Keep a hand on the power
   switch; Ctrl-C stops the server and disables torque.

5. **Perception.** `objects()` needs the top camera calibrated to the robot frame
   (not built yet). Until then the agent works from the camera images alone.

Episodes on the real arm have no automatic success check: label them with
`POST /eval/end_episode {"success": true|false}`. They are recorded to
`datasets/so101_real_cube_in_box` in the same LeRobot format as the sim data.
