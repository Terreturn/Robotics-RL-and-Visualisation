# Opening a cabinet door with reinforcement learning

In MetaWorld’s `door-open-v3` simulation, a Sawyer robot arm has 200 steps to open a hinged cabinet door. The policy controls the gripper’s movement in three dimensions and how tightly it closes. MetaWorld marks the task as successful when the handle comes within 8 cm of its target along the x-axis.

## Reference demonstration

![A Sawyer robot arm reaches for the cabinet handle and swings the door open.](RL%20for%20Robotics/door_open_reference.gif)

MetaWorld’s scripted controller opens the door in this example. The handle first reaches the success threshold at step 81.

## Trained policies on the same test start

Both replays show test seed 3000 for all 200 simulator steps. The continuous policy chooses a four-dimensional motor command at each step. The structured policy chooses a controller every eight steps.

| Continuous actions · mixed-data batch FQI | Structured actions · dense-reward FQI |
| :--- | :--- |
| ![The arm approaches the cabinet but leaves the door closed.](RL%20for%20Robotics/door_open_mixed_fqi_gamma1_seed3000.gif) | ![The arm pulls the door open and finishes with the door open.](RL%20for%20Robotics/door_open_structured_dense_seed3000.gif) |
| No opening by step 200. Dense return **218.50**. | First opened at step **109** and still open at step 200. Dense return **1232.02**. |
| Opened on **0 of 20** test starts. | Opened on **20 of 20** test starts. |

## Notebooks

Both notebooks run independently in the project folder.

- [Four-dimensional continuous actions](RL%20for%20Robotics/continuous_actions.ipynb) compares uniform random control, pooled batch FQI, and finite-horizon backward FQI. It includes validation curves for policy performance and Bellman residuals.
- [Structured actions](RL%20for%20Robotics/structured_actions.ipynb) compares random and learned selection of four controllers, then evaluates how the reward changes opening time and success.
