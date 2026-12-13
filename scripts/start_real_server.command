#!/bin/zsh
# Start the robot server for the real SO-101 in its own Terminal window.
# Opened with `open -a Terminal scripts/start_real_server.command` so the cameras are
# accessed with Terminal's macOS camera permission. Ctrl-C in that window stops the
# server and turns the torque off (the arm then goes limp: support it if it is raised).
cd "$(dirname "$0")/.."
mkdir -p runs
/opt/miniconda3/envs/robot-harness/bin/python -W ignore -u -m server.app --robot real \
    --serial-port /dev/cu.usbmodem5B3D0426921 --top-cam 1 --wrist-cam 0 \
    --task "pick up the black block" --allow-motion 2>&1 | tee runs/real_server.log
