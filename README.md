# Opening a cabinet door with reinforcement learning

In MetaWorld’s `door-open-v3` simulation, a Sawyer robot arm has 200 steps to open a hinged cabinet door. The policy controls the gripper’s movement in three dimensions and how tightly it closes. MetaWorld marks the task as successful when the handle comes within 8 cm of its target along the x-axis.

## Watch the arm open the door

![Two Sawyer arms reach for the same cabinet handle. The learned policy on the left opens the door partway. The scripted reference on the right opens it past the success threshold.](RL%20for%20Robotics/door_open_comparison_seed2000.gif)

Both policies start with the same door position (seed 2000). On the **left**, a random forest trained with fitted Q-iteration chooses when to approach, align, grasp, or pull. It moves the door partway but falls short of the success threshold after 200 steps. On the **right**, MetaWorld’s scripted controller reaches the threshold at step 81.

The [project notebook](RL%20for%20Robotics/RL%20for%20Robotics.ipynb) introduces the task and loads its Python packages. To regenerate the animation with the saved policy, use the commands below from the repository root with Python 3.12 or 3.13.

```bash
python -m pip install "metaworld==3.1.1" "gymnasium==1.4.0" "mujoco==3.3.0" "scikit-learn==1.6.1" "pillow>=10.1" joblib
python "RL for Robotics/door_replay.py"
```
