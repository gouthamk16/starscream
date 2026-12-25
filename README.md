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

First time on a new Ubuntu 24.04 box: [PX4 Ubuntu setup](https://docs.px4.io/main/en/dev_setup/dev_env_linux_ubuntu.html), then [PX4 ROS 2 user guide](https://docs.px4.io/main/en/ros2/user_guide.html) (Jazzy tab, DDS agent, `ws_sensor_combined`). On zsh source `setup.zsh`. If pip complains about an externally-managed environment, add `--break-system-packages`.

### Run the sim

Open two terminals.

**Terminal 1** — Gazebo and PX4. The x500 airframe wants a GCS before it will arm; we turn that off for sim.

```sh
cd ~/PX4-Autopilot
PX4_PARAM_NAV_DLL_ACT=0 PX4_PARAM_CBRK_SUPPLY_CHK=894281 make px4_sitl gz_x500
```

First launch can take a minute. You want:

- a Gazebo window with a grey ground plane and a quadrotor sitting on it
- the PX4 terminal ending at a `pxh>` prompt

**Terminal 2** — DDS agent + dummy policy. The launch sets `FASTDDS_BUILTIN_TRANSPORTS=UDPv4` so ROS 2 can see the agent on WSL (shared memory does not).

```sh
source /opt/ros/jazzy/setup.zsh
source ~/ws_sensor_combined/install/setup.zsh
cd starscream
colcon build --packages-select dummy_policy
source install/setup.zsh
ros2 launch dummy_policy hover.launch.py
```

You want `session established` from the agent, then `PX4 telemetry received`, then `armed in offboard, hovering`. The quad climbs to 2 m and holds.

Ctrl+C the launch, then in the PX4 terminal: `commander land`. Ctrl+C PX4 when you're done.

#### Fly the Starscream drone instead of the x500

Build PX4 once with `make px4_sitl` in `~/PX4-Autopilot`. Then, in terminal 1, run this in place of the `make` command. It leaves your PX4 checkout as it is. Terminal 2 stays the same.

```sh
src/starscream_description/scripts/fly.sh
```

`python3 src/starscream_description/scripts/flight_check.py --speed 28` flies it by itself and prints how it did. It needs `pymavlink`. The design is in [`docs/superpowers/specs/2026-12-25-starscream-drone-design.md`](docs/superpowers/specs/2026-12-25-starscream-drone-design.md).

Without the dummy node, you can still take off from `pxh>`:

```
param set NAV_DLL_ACT 0
param set CBRK_SUPPLY_CHK 894281
commander takeoff
```

## How the ROS 2 nodes work

The node is a clock. Every 0.1s it asks `HoverPolicy` "what now?", then publishes that to PX4. The policy itself does not fly anything, PX4 does. Imagine a drone sitting at (0, 0, 0) on a plane. You want it 2 m up. PX4 uses NED: z is down, so 2 m up is `z=-2`.

`Offboard mode` lets PX4 take setpoints from ROS 2 on `/fmu/in/trajectory_setpoint`. PX4 will only drive the motors if it is armed. Disarmed = motors must not spin. Takeoff is always: arm, then fly.

**PX4 offboard rules: You must be publishing `OffboardControlMode` + a setpoint before you ask for offboard. That stream has to keep coming at >=2 Hz. If it goes quiet, PX4 drops offboard.**

Until PX4 telemetry shows up, the node only streams the hover setpoint. It will not arm into a dead DDS link.

Once PX4 is heard — ticks 0–9 (~1 s)

The node publishes two topics every tick:

- `/fmu/in/offboard_control_mode` — send positions, not rates or motor RPM
- `/fmu/in/trajectory_setpoint` — go to (0, 0, -2), face north. Unused fields are NaN so PX4 only tracks position

PX4 ignores the position until it is in offboard. It still requires that stream first.

Tick 10 onward, until armed

Same setpoint, plus two VehicleCommands every tick until PX4 reports armed + offboard:

- `DO_SET_MODE` with 6 → offboard
- `ARM_DISARM` with force-arm 21196

You see `offboard mode + arm`, then `armed in offboard, hovering`. Motors spin, it climbs and holds.

After that

The node just keeps the heartbeat + hover setpoint going so PX4 stays in offboard.

`hover_policy.py` is the tiny brain (“wait for PX4, stream 10 times, retry arm until it sticks”). `hover_node.py` is the mouth (ROS publishers). Swap the policy later for “fly a square” or a trained net.


## VLA lab

[`lc-act`](https://github.com/gouthamk16/lc-act) is a separate research repo: an experimentation lab for small vision-language-action policies that may later replace `HoverPolicy`. Clone with submodules, then see `vla/README.md`.

```sh
git clone --recurse-submodules https://github.com/gouthamk16/starscream.git
cd starscream/vla
```

## Stuff I want to try out

1. Add a camera and a tiny imitation policy (“fly to the gate”) that publishes the same TrajectorySetpoint stream.
2. AeroVLA (ECCV 2026) LoRA-finetunes OpenVLA-7B on TravelUAV. Task is language-guided UAV nav (“fly to the described landmark”). Training code + dataset are public. Eval is AirSim, not gazebo :(
3. Cheapest way to learn a VLA loop: **LC-ACT**, a small custom policy on LIBERO (tabletop Franka, not the drone). Lab repo: [`gouthamk16/lc-act`](https://github.com/gouthamk16/lc-act), mounted here as the `vla/` submodule. Same policy slot as `HoverPolicy`, different body.