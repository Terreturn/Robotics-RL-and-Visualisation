# Opening a cabinet door with reinforcement learning

In MetaWorld’s `door-open-v3` simulation, a Sawyer robot arm has 200 steps to open a hinged cabinet door. The policy controls the gripper’s movement in three dimensions and how tightly it closes. MetaWorld marks the task as successful when the handle comes within 8 cm of its target along the x-axis.

## Reference demonstration

![A Sawyer robot arm reaches for the cabinet handle and swings the door open.](RL%20for%20Robotics/door_open_reference.gif)

MetaWorld’s scripted controller opens the door in this example. The handle first reaches the success threshold at step 81.

## Notebooks

Both notebooks run independently in the project folder.

- [Four-dimensional continuous actions](RL%20for%20Robotics/continuous_actions.ipynb) compares uniform random control, pooled batch FQI, and finite-horizon backward FQI. It includes validation curves for policy performance and Bellman residuals.
- [Structured actions](RL%20for%20Robotics/structured_actions.ipynb) compares random and learned selection of four controllers, then evaluates how the reward changes opening time and success.
