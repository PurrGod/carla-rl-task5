# Task 5: Benchmark RL Algorithms

**Cruz-ID:** `<your-cruz-id>` · **Repo:** https://github.com/PurrGod/carla-rl-task5

Two runs, two environments. Because this is a master's project, the CarRacing
algorithm is **implemented from scratch** (no RL library); CARLA Gym uses the
lab's environment.

| Run | Environment | Algorithm | Policy | Budget | Hardware |
|-----|-------------|-----------|--------|--------|----------|
| A | Gymnasium `CarRacing-v3` | REINFORCE + value baseline (**from scratch**) | CNN (PyTorch) | 400 episodes / 400k steps | local RTX 4080 |
| B | CARLA Gym `carla-v0` (CARLA 0.9.15, Town10HD) | SAC (SB3) | MLP | ~3k steps | local RTX 4080 |

## 1. Documentation

* **Gymnasium** standardises the environment contract: `reset() -> (obs, info)`
  and `step(a) -> (obs, reward, terminated, truncated, info)` (the v0.26
  5-tuple splits `done` into `terminated` vs `truncated`). Envs expose
  `action_space`/`observation_space`; wrappers (`TimeLimit`, `Monitor`) layer
  bookkeeping on top.
* **CarRacing-v3** is a pixel env: obs `96x96x3` uint8, action `Box(3)` =
  [steer, gas, brake] (continuous). Reward `-0.1`/frame plus `+1000/N` per new
  track tile; leaving the track costs `-100`; episodes truncate at 1000 steps.
* **Stable-Baselines3** provides one API over all algorithms
  (`model = SAC(policy, env, tensorboard_log=...)`, `model.learn(...)`,
  `model.predict(...)`). SB3 auto-wraps envs (`Monitor` gives `rollout/ep_rew_mean`).

## 2. The from-scratch algorithm (Run A)

**REINFORCE with a value baseline** — Monte-Carlo policy gradient. A CNN outputs
a policy `pi_theta(a|s)` (discrete actions) and a value `V_phi(s)`. Per episode:

* return `G_t = r_t + gamma*r_{t+1} + ...`
* advantage / baseline `A_t = G_t - V_phi(s_t)`
* loss `L = -E[log pi(a|s) * A_t] + c1*E[(V_phi(s)-G_t)^2] - c2*E[H(pi)]`

Subtracting a state-only baseline `V(s)` does not bias the gradient but lowers
its variance — that is why the value net exists. It is on-policy and
Monte-Carlo, so it is noisier than PPO (which adds clipping + GAE). Only
`gymnasium` (env API) and `torch` (a DL library) are used — no RL library.
Code: `reinforce_carracing.py`.

## 3. Results

### Run A — CarRacing-v3, from-scratch REINFORCE
![from-scratch reward](reinforce_logs/reinforce_reward.png)

Mean episode return stayed **~ -50** (first-20 avg -49.7 -> last-20 avg -54.3)
and **mean episode length = 1000** (always the time limit): the policy survived
but did not complete laps. This is expected for vanilla REINFORCE without
frame-stacking or millions of steps, and shows the high-variance limitation of
Monte-Carlo policy gradients.

### Run B — CARLA Gym `carla-v0`, SAC
![carla reward](carla_reward_over_time.png)

`rollout/ep_rew_mean` improved from **-5599 to -2831** over ~3k steps
(sparse reward while the agent learns to stay in lane).

## 4. What broke / fixes

* **box2d-py needs a working SWIG** to build; a broken user-level `swig`
  shim blocked `pip install gymnasium[box2d]`.
* **CARLA Gym `run.py` never trains** — it builds a SAC then overwrites it with
  `SAC.load("SAC_dist")`, so TensorBoard stays empty. `run_carla_gym.py` keeps
  the model and calls `model.learn(...)`, and points at RPC port 4000.
* **Town03 segfaults** on this build -> use `Town10HD`.
* **Unused 64-channel lidar** (Open3D point-cloud callback every tick, never
  read) dominated step cost: disabling it gave **~10x** FPS (2 -> ~19).
* **RAM/swap**: SAC's replay buffer at obs_size 128 x buffer 20k = ~16 GB ->
  thrashing. Reduced to obs_size 64, buffer 3000 (`carla_gym_env_local_fixes.patch`).

## 5. Repo contents

`reinforce_carracing.py` (from-scratch algorithm) · `run_carla_gym.py` (CARLA) ·
`carla_gym_env_local_fixes.patch` (CARLA env changes) · `requirements.txt` ·
result plots above.
