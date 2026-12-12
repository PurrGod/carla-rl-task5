#!/usr/bin/env python3
"""Task 5 - CARLA Gym (cruz-control/carla-gym-env) with tensorboard logging.

This is the repo's `run.py` with the bugs fixed so it actually TRAINS and
therefore actually writes a reward curve to TensorBoard.

Original run.py problems (see README):
  1. `'port': 2000` but the lab guide starts CARLA on 4000.
  2. It builds a fresh SAC model and then immediately does
     `model = SAC.load("SAC_dist")`, discarding the new model. Result: no
     `model.learn(...)` call at all -> TensorBoard stays empty.
  3. `tensorboard_log="./tensorboard_DQN/"` is a misleading name for SAC logs.

Fix: point at port 4000, keep the constructed model, and call `.learn(...)`.

Run inside the Nautilus desktop, with the CARLA server already listening:
    conda activate carla
    ./CarlaUE4.sh -carla-rpc-port=4000 -norelativemousemode -prefernvidia   # terminal A
    python3 run_carla_gym.py --steps 20000                                  # terminal B
    tensorboard --logdir ./tensorboard_carla/ --bind_all
"""
import argparse

import gymnasium as gym
import gym_carla  # noqa: F401  (registers the 'carla-v0' env)
from stable_baselines3 import SAC


def make_params(port: int) -> dict:
    return {
        "number_of_vehicles": 1,
        "number_of_walkers": 0,
        "display_size": 256,
        "max_past_step": 1,
        "dt": 0.1,
        "discrete": False,
        "discrete_acc": [-3.0, 0.0, 3.0],
        "discrete_steer": [-0.2, 0.0, 0.2],
        "continuous_accel_range": [-3.0, 3.0],
        "continuous_steer_range": [-0.3, 0.3],
        "ego_vehicle_filter": "vehicle.lincoln*",
        "port": port,               # <-- FIX 1: match CarlaUE4.sh -carla-rpc-port
        "town": "Town10HD",  # local fix: Town03 segfaults this CARLA build
        "max_time_episode": 1000,
        "max_waypt": 12,
        "obs_range": 32,
        "lidar_bin": 0.5,  # 32/0.5 => obs_size 64 (obs^2 drives buffer RAM; 128 swaps)
        "d_behind": 12,
        "out_lane_thres": 2.0,
        "desired_speed": 8,
        "max_ego_spawn_times": 200,
        "display_route": False,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=4000)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--logdir", default="./tensorboard_carla/")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-episodes", type=int, default=2,
                    help="bounded post-training evaluation (0 = skip)")
    args = ap.parse_args()

    env = gym.make("carla-v0", params=make_params(args.port))

    # FIX 2: keep THIS model and train it (no SAC.load that overwrites it).
    model = SAC(
        "MlpPolicy", env, device=args.device,
        buffer_size=3_000, learning_starts=1_000, batch_size=128,
        verbose=1, tensorboard_log=args.logdir,
    )
    model.learn(total_timesteps=args.steps)
    model.save("sac_carla")

    # Bounded evaluation (the original file looped forever here).
    for ep in range(args.eval_episodes):
        obs, info = env.reset()
        total, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            done = terminated or truncated
        print(f"eval episode {ep + 1} return: {total:.2f}", flush=True)

    env.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
