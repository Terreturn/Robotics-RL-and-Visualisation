# Opening a cabinet door with reinforcement learning

In MetaWorld’s `door-open-v3` simulation, a Sawyer robot arm has 200 steps to open a hinged cabinet door. The policy controls the gripper’s movement in three dimensions and how tightly it closes. MetaWorld marks the task as successful when the handle comes within 8 cm of its target along the x-axis.

## Reference demonstration

![A Sawyer robot arm reaches for the cabinet handle and swings the door open.](RL%20for%20Robotics/door_open_reference.gif)

MetaWorld’s scripted controller opens the door in this example. The handle first reaches the success threshold at step 81.

The [project notebook](RL%20for%20Robotics/RL%20for%20Robotics.ipynb) introduces the task and loads its Python packages.
