# Project Starscream

Simulated aerial drone. No hardware.

Long term: follow a path, track a moving object, and get through obstacles to a point B at high speed.

## Stack

Gazebo for the world, PX4 as the autopilot, ROS 2 for our code.

PX4 actually flies the drone. Our ROS 2 nodes just tell it what to do. We can swap those nodes later for something we trained.

## v0

Get a drone in the air: sensors, PX4, and a dummy policy on ROS 2.

After that we'll look at training, then path following, tracking, agile obstacle nav at high speeds, and whether we need Isaac Sim / Isaac Lab.

## Setup

Ubuntu 24.04. Follow the official PX4 pages in this order.

### 1. PX4 and Gazebo

https://docs.px4.io/main/en/dev_setup/dev_env_linux_ubuntu.html

```sh
cd
git clone https://github.com/PX4/PX4-Autopilot.git --recursive
bash ./PX4-Autopilot/Tools/setup/ubuntu.sh
```

Restart when it finishes. On WSL, from Windows: `wsl --shutdown`, then open Ubuntu again.

### 2. ROS 2 Jazzy and the PX4 bridge

https://docs.px4.io/main/en/ros2/user_guide.html

Do the Jazzy install from that page (Jazzy tab), then the DDS agent and the `ws_sensor_combined` workspace, exactly as written there.

Two things the page doesn't spell out:

- On zsh, source `setup.zsh` instead of `setup.bash` (and put that in `~/.zshrc`).
- If `pip install --user ...` errors with "externally-managed-environment", add `--break-system-packages`. Ubuntu 24.04 does that; PX4's own `ubuntu.sh` already uses the flag.

### 3. See a drone

```sh
# terminal 1
MicroXRCEAgent udp4 -p 8888

# terminal 2
cd ~/PX4-Autopilot
make px4_sitl gz_x500
```
