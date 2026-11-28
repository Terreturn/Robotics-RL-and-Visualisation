"""Record comparable rollouts for the STAT 546 MetaWorld door-opening task."""

from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import joblib
import metaworld  # Registers Meta-World/MT1 with Gymnasium.
import numpy as np
from metaworld.policies.sawyer_door_open_v3_policy import SawyerDoorOpenV3Policy
from PIL import Image, ImageDraw, ImageFont


@dataclass
class DoorRollout:
    seed: int
    frames: list
    first_success: int | None
    total_reward: float
    steps: int


def record_door_rollout(policy, seed=2000):
    """Run a fixed policy for up to 200 steps. Pass a callable taking one observation."""
    frames = []
    first_success = None
    total_reward = 0.0
    with gym.make(
        "Meta-World/MT1", env_name="door-open-v3", seed=seed,
        render_mode="rgb_array", camera_name="corner4", width=480, height=360,
        max_episode_steps=200, terminate_on_success=False,
    ) as env:
        obs, _ = env.reset()

        def capture(step):
            # The corner4 camera is mounted upside down.
            image = Image.fromarray(env.render()).transpose(Image.Transpose.ROTATE_180)
            frames.append((step, image))

        capture(0)
        for step in range(1, 201):
            obs, reward, terminated, truncated, info = env.step(policy(obs.copy()))
            total_reward += float(reward)
            if first_success is None and info["success"]:
                first_success = step
            if step % 2 == 0 or terminated or truncated or step == 200:
                capture(step)
            if terminated or truncated:
                break

    return DoorRollout(seed, frames, first_success, total_reward, step)


def save_comparison(left, right, *, labels, path):
    """Write a synchronized GIF with cumulative episode success for each policy."""
    if left.seed != right.seed or [s for s, _ in left.frames] != [s for s, _ in right.frames]:
        raise ValueError("Use the same seed and recording steps for both rollouts.")

    width, height = left.frames[0][1].size
    title_font = ImageFont.load_default(size=24)
    status_font = ImageFont.load_default(size=18)
    gutter = 4
    slides = []
    for (step, left_image), (_, right_image) in zip(left.frames, right.frames):
        slide = Image.new("RGB", (2 * width + gutter, height + 84), "#172330")
        draw = ImageDraw.Draw(slide)
        for column, (image, rollout, label) in enumerate(zip(
            (left_image, right_image), (left, right), labels
        )):
            x = column * (width + gutter)
            draw.text((x + 12, 7), label, font=title_font, fill="white")
            slide.paste(image, (x, 42))
            if rollout.first_success is not None and step >= rollout.first_success:
                status, color = f"Opened at step {rollout.first_success}", "#8de8b3"
            elif step == rollout.steps:
                status, color = "Success threshold not reached", "#ffc28b"
            else:
                status, color = "In progress", "#d8e0ea"
            draw.text((x + 12, height + 52), f"Step {step:03d}   |   {status}",
                      font=status_font, fill=color)
        slides.append(slide)

    # A shared palette keeps the colors stable during playback.
    samples = Image.new("RGB", (slides[0].width, 3 * slides[0].height))
    for row, slide in enumerate((slides[0], slides[len(slides) // 2], slides[-1])):
        samples.paste(slide, (0, row * slide.height))
    palette = samples.quantize(colors=256)
    indexed = [slide.quantize(palette=palette, dither=Image.Dither.NONE) for slide in slides]
    durations = [60] * len(indexed)
    durations[0], durations[-1] = 420, 1400
    indexed[0].save(path, save_all=True, append_images=indexed[1:],
                    duration=durations, loop=0, optimize=False, disposal=1)


APPROACH_HEIGHT = 0.08  # meters above the handle
MOVEMENT_GAIN = 5.0
HIGH_LEVEL_ACTIONS = ("approach", "align", "grasp", "pull")


def door_state_features(obs):
    hand = obs[0:3]
    handle = obs[4:7]
    previous_handle = obs[22:25]  # previous 18-entry frame starts at index 18
    goal = obs[36:39]
    return np.concatenate((
        handle - hand,
        goal - handle,
        handle - previous_handle,
        obs[3:4],  # current gripper opening
    ))


def door_q_input(obs, high_level_action):
    """Build one state-action input for the random forest."""
    indicators = np.zeros(len(HIGH_LEVEL_ACTIONS))
    indicators[HIGH_LEVEL_ACTIONS.index(high_level_action)] = 1
    return np.concatenate((door_state_features(obs), indicators))


def high_level_action_to_command(obs, high_level_action):
    """Convert a high-level action into a one-step MetaWorld command."""
    hand = obs[0:3]
    handle = obs[4:7]
    goal = obs[36:39]

    if high_level_action == "approach":
        error = handle + np.array([0.0, 0.0, APPROACH_HEIGHT]) - hand
        grip = -1.0
    elif high_level_action == "align":
        error = handle - hand
        grip = -1.0
    elif high_level_action == "grasp":
        error = np.zeros(3)
        grip = 1.0
    elif high_level_action == "pull":
        error = np.array([goal[0] - handle[0], goal[1] - handle[1], 0.0])
        grip = 1.0
    else:
        raise ValueError(f"Unknown high-level action: {high_level_action!r}")

    movement = np.clip(MOVEMENT_GAIN * error, -1.0, 1.0)
    return np.array([*movement, grip], dtype=np.float32)


GRASP_REACH = 0.05  # hand-to-handle distance in meters


def available_door_actions(obs):
    distance = np.linalg.norm(obs[4:7] - obs[0:3])
    if distance > GRASP_REACH:
        return ("approach", "align")
    return HIGH_LEVEL_ACTIONS


def render_example():
    project = Path(__file__).resolve().parent
    model = joblib.load(project / "hw3_door_fqi.joblib")

    def learned_policy(obs):
        available = available_door_actions(obs)
        candidates = np.stack([door_q_input(obs, action) for action in available])
        action = available[np.argmax(model.predict(candidates))]
        return high_level_action_to_command(obs, action)

    seed = 2000
    learned = record_door_rollout(learned_policy, seed)
    reference = record_door_rollout(SawyerDoorOpenV3Policy().get_action, seed)
    labels = ("HW3 learned policy (FQI)", "MetaWorld scripted reference")
    save_comparison(learned, reference, labels=labels,
                    path=project / f"door_open_comparison_seed{seed}.gif")
    for label, run in zip(labels, (learned, reference)):
        print(f"{label}: return = {run.total_reward:.2f}, steps = {run.steps}, "
              f"first success = {run.first_success}")


if __name__ == "__main__":
    render_example()
