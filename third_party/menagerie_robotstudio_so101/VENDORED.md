# Vendored: MuJoCo Menagerie `robotstudio_so101`

- Source: https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101
- Commit: 79a68d4 (2026-11-27)
- License: Apache-2.0 (see LICENSE in this folder)
- Files copied unmodified: so101.xml, assets/, LICENSE, README.md, CHANGELOG.md
  (scene.xml and scene_box.xml were not copied; server/scene.py builds its own scene).

Changes are applied at load time in server/scene.py (MjSpec), never to these files:
- the Menagerie `camera_mount` body (mount mesh, PCB, lens, camera) is removed;
- our wrist camera is attached to the `gripper` link at the same pose as on the
  TheRobotStudio camera mount we used before;
- timestep is set to 2 ms (Menagerie: 5 ms) for finer 30 Hz recording.
