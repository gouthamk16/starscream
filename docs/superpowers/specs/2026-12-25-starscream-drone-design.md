# Starscream drone: airframe, vision and simulator models

Date: 2026-12-25
Status: proposed. Built and flown in simulation, awaiting review.

3D model: https://claude.ai/artifact/3WMEazGBRYD4PeBTtnbPKj (private to its owner)
Package: `src/starscream_description`

## Goal

A quadcopter that can fly fast and see where it is going, to replace the x500 in our simulator. It has to load in Gazebo with PX4, and in other physics engines.

Done means: PX4 flies it from our existing `HoverPolicy` node, it reaches racing speeds in Gazebo, its cameras publish images, and the URDF and MuJoCo files load.

## How the request was read

- "pc4" is PX4. PX4 flies whatever Gazebo simulates, so the main export is SDF. URDF is for PyBullet, Isaac Sim and RViz. MJCF is for MuJoCo.
- SRDF is not included. It describes arm planning groups for MoveIt and has nothing to say about a drone.
- "Vision enablements" means cameras plus the computer to run perception on board, sized for the README's goals: follow a path, track a moving object, get through obstacles at speed.
- No size, speed or budget was given. Assumed: 5 inch racing class, under 1 kg, at least 25 m/s, real parts that can be bought.

## Choices

| Part | Chosen | Alternatives and why not |
| --- | --- | --- |
| Class | 5.1 inch, 210 x 150 mm motor spacing, 909 g | A 7 inch frame flies longer but turns slower and needs wider gaps. A 3 inch frame cannot carry an Orin NX and stay quick. |
| Motors and propellers | 2207 1950KV on 6S, Gemfan 51433 | Bench data exists for this exact pair. 15.7 N each gives a thrust to weight ratio of 7. |
| Computer | Jetson Orin NX, about 120 g with a light carrier | What [MonoRace](https://arxiv.org/abs/2601.15222) and ["On Your Own"](https://arxiv.org/abs/2510.13644) fly. An Orin Nano has less compute than those pipelines use. |
| Obstacle sensing | Two global-shutter mono cameras, 80 mm apart, 1280 x 800, 80 degrees | Ready-made depth cameras (RealSense D435i, OAK-D) weigh more or have narrower baselines. Rolling shutter skews at racing turn rates. |
| Tracking | One colour camera, 1280 x 720, 90 degrees | Colour from a stereo pair costs resolution in both. |
| Camera tilt | 25 degrees up | Level cameras stare at the ground, because the drone leans forward at speed. |
| Autopilot | ARK FPV | Small, and [supported by PX4](https://docs.px4.io/main/en/flight_controller/ark_fpv.html). |
| Down-facing | Optical flow and range | Holds position when GPS drops out. |

## Numbers

| | Value | From |
| --- | --- | --- |
| Mass | 908.9 g | Sum of the parts' weights |
| Inertia about the balance point | 0.00312, 0.00406, 0.00624 kg m² | Part meshes scaled to their weights |
| Thrust | 1.5e-6 N/(rad/s)², 3191 rad/s at full throttle | [Bench test](https://www.firstquadcopter.com/reviews/skystars-koko-2207-1950kv-review/) of a Koko 2207 1950KV with 51433 propellers |
| Drag torque | 0.015 N m per N | Fitted to that bench test |
| Rotor and body drag | See `params.py` | MonoRace's fit of a 966 g racer with 5.1 inch propellers. The vertical figure is an estimate. |

Estimates, not measurements: hover time of about 6 minutes, stereo depth error of about 0.4 m at 10 m, camera module weights of 5 to 10 g.

## Package

```
design/drone.built.json.gz    geometry exported from the 3D model
starscream_description/       params.py holds every shared number, generate.py writes the models
models/starscream/            Gazebo model and meshes
urdf/  mjcf/                  URDF and MuJoCo models
px4/22001_gz_starscream       PX4 airframe
scripts/fly.sh                starts Gazebo and PX4 without changing the PX4 checkout
scripts/flight_check.py       flies hover, sprint and stop, and measures them
```

The model files are generated. Change `params.py` and run `python -m starscream_description.generate`. A test fails if they drift apart.

Camera topics in Gazebo: `/starscream/stereo_left`, `/starscream/stereo_right`, `/starscream/tracking` and `/starscream/depth`. The depth camera is Gazebo's own ideal depth at the left camera, for work that does not need to run stereo matching.

## Checked

| Check | Result |
| --- | --- |
| Hover at 10 m, Gazebo and PX4 | Drift under 0.1 m/s, height within 0.16 m |
| Sprint to 28 m/s | 95% of it in 4.6 s, height within 0.6 m, 68 degrees of tilt |
| Stop from 28 m/s | At rest within 8 s |
| `HoverPolicy` over ROS 2 | Arms, takes off and hovers |
| Cameras | All four publish, with nothing of the drone in view |
| MuJoCo 4.2 | Loads, and equal hover thrust holds its height to 7 mm over 1 s. With no controller it drifts and tilts, as a real one would |
| PyBullet 3.2.7 | URDF loads with the same mass and inertia |
| Arms at full thrust, 3D Builds estimate | Safety factor 4.4 |
| 10 g landing on one foot, 3D Builds estimate | Safety factor 1.6, after thickening the plate to 5.5 mm |

## Limits

- **Top speed in Gazebo is too generous.** It reached 45 m/s. Gazebo's motor model keeps full thrust however fast air flows into the propeller, and there is no battery sag. The airframe file caps speed at 30 m/s, close to the 28.2 m/s MonoRace reached with a similar drone.
- Rendering is the bottleneck. On an RTX 4060 laptop under WSL, all four cameras run at about 7 frames per real second, and colour plus depth at 29 and 14. Subscribe only to the ones in use.
- URDF carries no aerodynamics or motors. In PyBullet or Isaac Sim, apply the thrust from `params.py` at each rotor.
- PX4's gains are tuned for this simulation. The airframe file also turns off the battery check and the ground station failsafe, so it must not go on a real drone.
- The frame has not been built. It has no propeller guards, and the battery sits exposed on top under one strap.
