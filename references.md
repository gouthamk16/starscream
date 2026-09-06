# Starscream: Research References

> Simulated aerial drone. No hardware.
>
> **Long-term goal:** High-speed autonomous flight through obstacles, trajectory following, and moving-object tracking.

---

## 1. Field Overview

Start here to understand the overall autonomous-flight stack.

### [ ] Autonomous Flight

**Sarah Tang, Vijay Kumar, 2018**

A broad overview of autonomous quadrotor flight, covering perception, planning, trajectory generation, and control.

* [Paper (Annual Reviews)](https://www.annualreviews.org/content/journals/10.1146/annurev-control-060117-105149)
* **Why read:** Establishes the overall research landscape before diving into individual components.

### [ ] Survey of Guidance, Navigation, and Control Systems for Autonomous Multi-Rotor sUAS

A comprehensive survey of guidance, navigation, and control for autonomous multirotors.

* [Paper (ScienceDirect)](https://www.sciencedirect.com/science/article/pii/S1367578821000882)
* **Why read:** Understand how guidance, navigation, and control fit together.

---

# 2. Quadrotor Dynamics & Control

Understanding the vehicle itself is foundational. Starscream ultimately has to generate commands that a quadrotor can physically execute.

### [ ] Minimum Snap Trajectory Generation and Control for Quadrotors

**Daniel Mellinger, Vijay Kumar, ICRA 2011**

One of the foundational papers in aggressive quadrotor trajectory generation.

Introduces minimum-snap trajectory optimization while satisfying velocity, acceleration, and input constraints.

* [Paper / DOI](https://doi.org/10.1109/ICRA.2011.5980409)
* [Paper information (DBLP)](https://dblp.org/rec/conf/icra/MellingerK11)
* **Key concepts:** minimum snap, polynomial trajectories, trajectory constraints, nonlinear control, aggressive flight
* **Why read:** Extremely important for Starscream's eventual high-speed trajectory generation.

### [ ] Trajectory Generation and Control for Precise Aggressive Maneuvers with Quadrotors

**Daniel Mellinger, Nathan Michael, Vijay Kumar, IJRR 2012**

Extends the ideas around dynamically feasible trajectories and aggressive quadrotor maneuvers.

* [Paper (IJRR)](https://journals.sagepub.com/doi/10.1177/0278364911434236)
* **Key concepts:** dynamic feasibility, trajectory generation, aggressive maneuvers, model-based control
* **Why read:** Builds intuition for what physically executable aggressive flight looks like.

---

# 3. Motion Planning

This is one of the core areas for Starscream.

The problem changes from:

```text
Start → Goal
```

to:

```text
Start → Goal
      through obstacles
      while respecting dynamics
      while minimizing time
```

### [ ] Fast-Planner: Fast, Dynamic Trajectory Generation and Navigation for Quadrotors

**Fei Gao et al.**

A major reference for fast local trajectory generation and navigation for quadrotors.

* [Search / Paper](https://arxiv.org/search/?query=Fast-Planner%3A+Fast%2C+Dynamic+Trajectory+Generation+and+Navigation+for+Quadrotors&searchtype=all)
* **Key concepts:** trajectory optimization, local planning, collision avoidance, dynamic feasibility
* **Why read:** Very close to the eventual Starscream problem.

### [ ] EGO-Planner: An ESDF-Free Gradient-Based Local Planner for Quadrotors

**Xin Zhou, Zhepei Wang, Hongkai Ye, Chao Xu, Fei Gao, 2021**

Gradient-based local planner that avoids explicitly constructing an ESDF.

* [Paper (arXiv)](https://arxiv.org/abs/2008.08835)
* [PDF](https://zhepeiwang.github.io/pubs/ral_2021_egoplan.pdf)
* [Implementation (GitHub)](https://github.com/ZJU-FAST-Lab/ego-planner)
* **Key concepts:** local planning, gradient optimization, collision costs, ESDF, dynamic feasibility
* **Why read:** Excellent example of a modern real-time local planner.

---

# 4. Path Planning Algorithms

Before implementing sophisticated quadrotor planners, understand the general planning algorithms underneath them.

### [ ] A* Search

Classical graph-search algorithm.

* **Key concepts:** graph search, heuristics, cost functions
* **Starscream relevance:** Useful baseline for voxel/grid-based global planning.

### [ ] RRT: Rapidly-Exploring Random Trees

**Steven LaValle, 1998**

Foundational sampling-based motion-planning algorithm.

* [Paper](https://msl.cs.uiuc.edu/~lavalle/papers/Lav98c.pdf)
* **Key concepts:** configuration space, sampling-based planning, collision checking
* **Starscream relevance:** Important background for understanding modern kinodynamic planners.

### [ ] RRT*: Optimal Kinodynamic Motion Planning

The RRT family is particularly relevant when the vehicle's dynamics matter.

* **Key concepts:** asymptotic optimality, sampling-based planning, kinodynamic planning
* **Starscream relevance:** Provides an alternative to optimization-based trajectory planning.

---

# 5. Trajectory Optimization

This is where Starscream becomes more interesting than ordinary path planning.

A path is:

```text
p(t)
```

A trajectory additionally needs:

```text
position
velocity
acceleration
jerk
snap
time
```

and must respect the quadrotor's dynamics.

### [ ] Minimum-Snap Optimization

Covered by Mellinger & Kumar above.

Focus specifically on understanding:

* Polynomial trajectory representation
* Boundary conditions
* Segment times
* Continuity constraints
* Snap cost
* Velocity constraints
* Acceleration constraints
* Input constraints

---

### [ ] Gradient-Based Trajectory Optimization

Use EGO-Planner and Fast-Planner as concrete examples.

Understand how a trajectory can be represented as an optimization problem:

```text
minimize:

    smoothness cost
  + collision cost
  + time cost
  + dynamic constraint cost
  + goal cost
```

This formulation is likely to become central to Starscream.

---

# 6. Mapping & Environment Representation

The planner needs a representation of the environment.

Study:

### [ ] Occupancy Grids

Represent the world as:

```text
free
occupied
unknown
```

Useful for understanding the basic mapping → planning interface.

### [ ] Voxel Maps

3-D discretization of the environment.

Important for simulated LiDAR/depth-based environments.

### [ ] Signed Distance Fields / ESDF

Understand:

```text
distance to nearest obstacle
```

and its gradient:

```text
∇distance(x)
```

This becomes extremely useful for gradient-based trajectory optimization.

**EGO-Planner is a good practical introduction to why ESDFs matter.**

---

# 7. State Estimation

Starscream needs to know its state continuously.

At minimum:

```text
position
velocity
orientation
angular velocity
```

Study:

### [ ] Extended Kalman Filter (EKF)

Understand nonlinear state estimation.

### [ ] Visual-Inertial Odometry (VIO)

Understand how:

```text
camera + IMU
      ↓
state estimate
```

is produced.

### [ ] SLAM

Understand:

```text
sensor
  ↓
localization + mapping
  ↓
world model
```

You don't need to implement SLAM initially, but you should understand the interface between SLAM/VIO and the planner.

---

# 8. Perception

Eventually Starscream should not receive a perfect simulator world state.

Instead:

```text
camera / depth / LiDAR
          ↓
       perception
          ↓
      3-D obstacles
          ↓
        planner
```

Study:

### [ ] Depth-Based Obstacle Detection

Understand how depth images / point clouds become obstacle representations.

### [ ] 3-D Point Clouds

Understand:

* point-cloud representation
* voxelization
* filtering
* nearest-neighbor queries
* collision checking

---

# 9. Simulation

Because Starscream is simulation-first, simulator architecture is worth understanding.

### [ ] Flightmare: A Flexible Quadrotor Simulator

**Yunlong Song et al., CoRL 2020**

A research-oriented quadrotor simulator separating rendering and physics.

* [Paper (PMLR)](https://proceedings.mlr.press/v155/song21a.html)
* [PDF](https://proceedings.mlr.press/v155/song21a/song21a.pdf)
* [Implementation (GitHub)](https://github.com/uzh-rpg/flightmare)
* **Key concepts:** physics simulation, rendering, sensors, parallel simulation, quadrotor dynamics
* **Why read:** Useful reference for thinking about how Starscream's simulator should be structured.

---

# 10. ROS 2 / Autopilot / Simulation Architecture

Starscream can eventually have an architecture resembling:

```text
                 Starscream
                     |
          +----------+----------+
          |                     |
       Planner              Controller
          |                     |
          +----------+----------+
                     |
                   ROS 2
                     |
                   PX4
                     |
                   SITL
                     |
                  Simulator
```

### [ ] ROS 2

Learn:

* nodes
* topics
* services
* messages
* TF / coordinate frames
* QoS

### [ ] PX4

Understand:

* flight controller architecture
* attitude control
* position control
* offboard control
* SITL

### [ ] Gazebo / Simulation Environment

Understand:

* physics
* sensors
* worlds
* collision geometry
* simulated cameras
* simulated LiDAR/depth

---

# 11. Model Predictive Control

This becomes important once Starscream starts doing aggressive, dynamic flight.

### [ ] Model Predictive Control (MPC)

Understand the basic loop:

```text
current state
      ↓
predict future states
      ↓
optimize trajectory/control
      ↓
execute first control action
      ↓
observe new state
      ↓
repeat
```

MPC becomes especially interesting when the environment and target are changing.

---

# 12. Dynamic Obstacle Avoidance

Static obstacles:

```text
obstacle = fixed
```

Dynamic obstacles:

```text
obstacle = f(t)
```

Eventually Starscream should reason about:

```text
where will the obstacle be
when the drone gets there?
```

Study:

### [ ] Dynamic Obstacle Avoidance

Focus on:

* obstacle velocity estimation
* trajectory prediction
* time-to-collision
* spatiotemporal planning
* velocity obstacles
* model predictive avoidance

---

# 13. Moving Object Tracking

This is the second major Starscream capability.

Pipeline:

```text
camera
   ↓
object detection
   ↓
object tracking
   ↓
target state estimation
   ↓
trajectory prediction
   ↓
planner
```

Study:

### [ ] Multi-Object Tracking

Learn the fundamentals of tracking objects over time.

### [ ] Kalman Filtering for Object Tracking

Understand:

```text
position
velocity
acceleration
```

and how to estimate them from noisy observations.

### [ ] Target Motion Prediction

Eventually predict:

```text
target(t + Δt)
```

rather than simply chasing:

```text
target(t)
```

This is critical for high-speed pursuit.

---

# 14. Visual Servoing / Target Following

The drone shouldn't necessarily fly directly toward the target.

It may need to maintain:

```text
target visibility
+
desired relative position
+
collision safety
+
high speed
```

Study:

### [ ] Visual Servoing

Understand how image-space information can directly influence robot motion.

### [ ] Active Vision

Eventually consider the drone's camera viewpoint as part of the planning problem.

---

# 15. Aggressive Flight

This is where the long-term Starscream goal really starts to become distinctive.

### [ ] Aggressive Quadrotor Flight

Return to:

**Mellinger, Michael & Kumar**

and study the experiments carefully.

Focus on:

* high velocity
* high acceleration
* attitude changes
* narrow gaps
* trajectory tracking error
* actuator limits

The original minimum-snap work demonstrated fast motion on the order of **5 to 10 body lengths/second** through 3-D slalom courses.

---

# 16. The Final Starscream Problem

Once the individual components work, combine them.

The eventual optimization problem should look conceptually like:

```text
                    Starscream
                        |
                        ↓
              ┌──────────────────┐
              │ Target prediction│
              └────────┬─────────┘
                       ↓
              ┌──────────────────┐
              │ Motion planning  │
              └────────┬─────────┘
                       ↓
              ┌──────────────────┐
              │ Trajectory       │
              │ optimization     │
              └────────┬─────────┘
                       ↓
              ┌──────────────────┐
              │ MPC / Controller │
              └────────┬─────────┘
                       ↓
                    Drone
                       ↓
                    Sensors
                       ↓
                 State estimate
                       ↓
                    repeat
```

The eventual objective could be formulated as:

```text
minimize:

    time-to-target
  + trajectory smoothness
  + tracking error
  + control effort
  + collision risk

subject to:

    position constraints
    velocity constraints
    acceleration constraints
    jerk constraints
    thrust constraints
    obstacle constraints
    target visibility constraints
```

That is the direction in which I would take the project.

---

# Suggested Reading Order

Don't try to read everything at once.

### Stage 1: Foundations

* [ ] Autonomous Flight
* [ ] GNC Survey
* [ ] Quadrotor dynamics basics

### Stage 2: Trajectories

* [ ] Minimum Snap
* [ ] Aggressive Maneuvers
* [ ] Trajectory optimization

### Stage 3: Planning

* [ ] A*
* [ ] RRT / RRT*
* [ ] Kinodynamic planning
* [ ] Fast-Planner
* [ ] EGO-Planner

### Stage 4: Perception & Mapping

* [ ] Occupancy grids
* [ ] Voxel maps
* [ ] ESDF
* [ ] Point clouds
* [ ] VIO
* [ ] SLAM

### Stage 5: Control

* [ ] PID / geometric control
* [ ] Trajectory tracking
* [ ] MPC

### Stage 6: Simulation

* [ ] Flightmare
* [ ] ROS 2
* [ ] PX4
* [ ] Gazebo / SITL

### Stage 7: Advanced Starscream

* [ ] Dynamic obstacle avoidance
* [ ] Object detection
* [ ] Object tracking
* [ ] Target prediction
* [ ] Visual servoing
* [ ] Aggressive flight
* [ ] High-speed trajectory optimization

### Stage 8: Full System

* [ ] Static obstacle → goal
* [ ] High-speed static obstacle avoidance
* [ ] Moving target tracking
* [ ] Moving target + static obstacles
* [ ] Moving target + dynamic obstacles
* [ ] High-speed pursuit with collision constraints
* [ ] Benchmark Starscream against existing planners
