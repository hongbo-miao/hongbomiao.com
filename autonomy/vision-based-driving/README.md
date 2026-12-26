# Vision-Based Driving

## Core Idea

A car drives itself on a road it has never seen, using one camera. It shows the four parts that most self-driving cars and drones have:

```mermaid
flowchart LR
    A[Camera image] --> B[Perception<br>What is in the image?]
    B --> C[Tracking<br>Where is the lane and the car ahead?]
    C --> D[Planning<br>How fast should I go?]
    C --> E[Control<br>How do I steer?]
    D --> F[Simulator]
    E --> F
    F --> A
```

The loop runs 10 times per second of driving. The roads, the traffic and the physics come from [MetaDrive](https://github.com/metadriverse/metadrive), an open-source driving simulator. It runs on macOS (Apple silicon) and Linux, and a GPU is optional.

```sh
just install-dependencies
just dev
```

On Linux without a display, use `xvfb-run --auto-servernum just dev`.

`just dev` collects images, trains the perception network, drives 20 new roads and records a video. Results are saved in `output`:

- `drive.mp4`: what the car sees, believes and does
- `network.pt`: the trained network

`just drive` drives again with the saved network. `just drive --seed 3007` picks another road.

## Results

The network was trained on 40 roads. The table shows 20 other roads with traffic, about 600 m each. "Perfect" gets the exact lane and traffic from the simulator instead of the camera. "Blind" assumes a straight, empty road.

| Perception | Roads finished | Average distance | Average distance from the lane center |
| --- | --- | --- | --- |
| Camera | 20 of 20 | 595 m | 0.05 m |
| Perfect | 20 of 20 | 595 m | 0.04 m |
| Blind | 0 of 20 | 96 m | |

On average, the camera is wrong about the position in the lane by 0.06 m. On images from 5 other roads, the network's areas overlap with the correct areas (IoU) by 99% for road, 92% for vehicles and 86% for lane lines.

The whole run took 12 minutes on a MacBook Pro with an M5 Pro and 64 GB of memory, 8 of them for training. A Linux machine without a GPU works too, but needs much longer.

## How It Works

### 1. Perception: Pixels to Classes

A small U-Net (`SegmentationNetwork`) labels each pixel as road, lane line, vehicle or background. The simulator can draw the correct label of each pixel, so nobody has to label images by hand.

The training images are taken off-center and at an angle too. Images from perfect driving only would not teach the network what the road looks like when the car needs to correct itself.

### 2. Perception: Pixels to Meters

The camera is at height $h$ and the road is assumed to be flat. A pixel that is $v$ rows below the horizon and $u$ columns right of the center then shows a road point at

```math
\text{forward} = \frac{h f}{v}, \quad
\text{left} = -\frac{u \cdot \text{forward}}{f},
```

where $f$ is the focal length in pixels. This is why far distances are uncertain: at 30 m, one pixel is already about 2 m of road.

The lowest pixel of a vehicle is where its tires touch the road, so the same formula gives the distance to it.

### 3. Tracking: One Image Is Not Enough

Dashed lines have gaps and trucks hide lines. A Kalman filter keeps an estimate and repeats two steps:

- **Predict**: the car knows its speed and how fast it turns, so it knows how the lane should move
- **Update**: correct the prediction with the lines in the new image

`LaneTracker` follows the lane as an arc with an offset, a heading and a curvature. `LeadVehicleTracker` follows the gap to the car ahead. An image shows only distance, but the filter also learns the speed from how the gap changes.

### 4. Planning: How Fast

The Intelligent Driver Model ([IDM](https://arxiv.org/abs/cond-mat/0002177)) compares the speed $v$ with the target speed $v_0$, and the gap $s$ with the desired gap $s^*$:

```math
a = a_{\max} \left[1 - \left(\frac{v}{v_0}\right)^4 - \left(\frac{s^*}{s}\right)^2\right].
```

The target speed drops in curves, where the sideways acceleration $v^2 \kappa$ must stay comfortable.

### 5. Control: How to Steer

Pure pursuit picks a point on the lane ahead and steers along the circle that passes through it. For a point at distance $L$ that is $y$ to the left, and a wheelbase $w$, the steering angle is

```math
\delta = \arctan\left(\frac{2 w y}{L^2}\right).
```

### What It Leaves Out

- The network has only seen this simulator, so it would not work on real images
- The road must be flat, and all lanes must have the same known width
- The car stays in its lane. It doesn't overtake, turn at intersections or read traffic lights
- Speed and turn rate come from the simulator without noise

### Things to Try

- Set `LOOKAHEAD_TIME_S` in `calculate_steering_angle.py` to 2.0. The car looks too far ahead, cuts the curves and leaves its lane
- Skip `lane_tracker.predict` in `scene_tracker.py` to see what the car's own motion adds
- Drive with `CRUISE_SPEED_MPS` of 20 in `plan_acceleration.py`. With traffic ahead, the car doesn't arrive any earlier

### Where to Start Reading

1. `src/driving/utils/drive_road.py`: the whole loop
2. `src/perception/utils/project_pixels_to_road.py`
3. `src/tracking/lane_tracker.py`
4. `src/planning/utils/plan_acceleration.py`
5. `src/control/utils/calculate_steering_angle.py`
