# Learned Target Reaching for a Simulated 2-DOF Finger (TACT v0)

TACT is a research project on reinforcement learning for tactile robotic manipulation. **v0** sets up the base layer: a torque-controlled, two-joint planar finger in MuJoCo that learns, with PPO, to move its fingertip to randomly sampled targets and hold it there.

---

## Demo

> 📹 **Demo video placeholder.** Planned recording: `finger/visualize.py` running the trained policy over consecutive episodes. The target turns green when the fingertip is within the 10 mm success radius and resets to yellow at each new episode.
>
> <img width="800" height="758" alt="simulationvideo-ezgif com-video-to-gif-converter" src="https://github.com/user-attachments/assets/843ce21c-5ab7-4fd2-84fc-27e7465c5f91" />

---

 The simulation's kinematics are checked against an analytic model. The learned policy is compared with a random baseline on two target distributions. A control oscillation in the policy is found by looking at joint-level signals and is then reduced at inference time without retraining.

> **Scope:** everything in this README is simulation only. Nothing has been deployed on hardware.

---

## Contents

1. [Demo](#demo)
2. [System architecture](#system-architecture)
3. [MuJoCo simulation and forward kinematics](#mujoco-simulation-and-forward-kinematics)
4. [Custom Gymnasium environment](#custom-gymnasium-environment)
5. [PPO training methodology](#ppo-training-methodology)
6. [Experimental results](#experimental-results)
7. [Control oscillation and action smoothing analysis](#control-oscillation-and-action-smoothing-analysis)
8. [Installation and reproduction](#installation-and-reproduction)
9. [Repository structure](#repository-structure)
10. [Limitations and future work](#limitations-and-future-work)

---

## System Architecture

```mermaid
flowchart TD
    A["PPO Actor-Critic Agent"]

    subgraph Policy["Neural Network"]
        B["Actor - Action Distribution"]
        C["Critic - Value Estimation"]
    end

    subgraph Control["Control Pipeline"]
        D["Normalized Action Vector - 2D"]
        E["Optional Exponential Action Smoothing"]
        F["Torque Scaling - ±0.05 Nm"]
    end

    subgraph Environment["Custom Gymnasium Environment"]
        G["MuJoCo Physics Simulation - 500 Hz"]
        H["Two-DOF Robotic Finger"]
        I["Joint Positions and Velocities"]
        J["Fingertip Cartesian Position"]
        K["Reward Calculation"]
        L["Observation Vector - 8D"]
        M["Random Reachable Target"]
        N["Forward Kinematics"]
    end

    A --> B
    A --> C
    B --> D
    D --> E --> F
    F --> G
    G --> H
    H --> I
    H --> J
    N --> M
    M --> K
    M --> L
    J --> K
    J --> L
    I --> L

    L --> B
    L --> C
    K -->|"Training feedback"| A
    C -->|"Advantage estimation"| A

    classDef agent fill:#2563eb,color:#fff,stroke:#2563eb
    classDef control fill:#d97706,color:#fff,stroke:#d97706
    classDef physics fill:#0d9488,color:#fff,stroke:#0d9488

    class A,B,C agent
    class D,E,F control
    class G,H,I,J,K,L,M,N physics
```

The system operates through a closed-loop feedback architecture. A PPO 
actor-critic agent receives an eight-dimensional observation and generates 
two normalized motor commands at 50 Hz. These commands are scaled to 
physical actuator torques and applied to a two-DOF robotic finger simulated 
in MuJoCo at 500 Hz.

The environment computes updated observations and rewards after every ten 
physics timesteps. During inference, an optional exponential action filter 
reduces abrupt torque changes without requiring policy retraining.

---

## MuJoCo simulation and forward kinematics

### Model (`finger/finger.xml`)

| Property | Value |
|---|---|
| Links | Proximal 50 mm (capsule r = 10 mm), distal 43 mm to fingertip site |
| Base height *H* | 200 mm above the ground plane |
| Joints | Two hinges about the world *y*-axis, range `[0, 1.57]` rad, limits enforced |
| Actuators | Direct torque motors, gear 1, `ctrlrange = ±0.05` N·m |
| Timestep | 2 ms (MuJoCo default integrator) |
| Gravity | Default, −9.81 m/s² along *z* (acts in the finger's plane of motion) |
| Joint damping | 0.002, set in `FingerEnv.__init__` (overrides the XML default of 0) |

The finger moves in the vertical *x–z* plane, so gravity loads both joints. The policy therefore has to learn a non-zero **holding torque** to stay on target, which shows up as the steady-state torque offsets in the analysis plots below.

### Forward kinematics

With link lengths *L₁* = 0.050 m and *L₂* = 0.043 m, and base height *H* = 0.200 m:

```
x = L₁·cos θ₁ + L₂·cos(θ₁ + θ₂)
z = H − (L₁·sin θ₁ + L₂·sin(θ₁ + θ₂))
```

The minus sign in *z* follows from MuJoCo's right-hand rotation about +*y*: a positive joint angle moves the link from +*x* toward −*z*.

The environment reads *L₁*, *L₂* and *H* from the compiled MuJoCo model rather than hard-coding them, so the analytic FK always matches the XML geometry.

**Validation.** `finger/check_tip.py` compares the analytic FK with MuJoCo's simulated tip position at five joint configurations, from (0°, 0°) to (60°, 75°). The largest discrepancy is about 3 × 10⁻¹⁷ m, which is floating-point round-off. This check matters because the target positions are generated through this FK function (see below). If it were wrong, the targets would be placed incorrectly without any visible error.

---

## Custom Gymnasium environment

`FingerEnv` (`finger/tact_env.py`) is a `gymnasium.Env` and passes Stable-Baselines3's `check_env` (`finger/check.py`).

### Spaces

| | Definition |
|---|---|
| **Action** | `Box([-1, 1]², float32)`. Clipped, then scaled by 0.05 to motor torque (N·m) |
| **Observation** | `Box(8, float32)`: `[q₁, q₂, q̇₁/10, q̇₂/10, Δx, Δz, tₓ, t_z]` |

* `Δ = (target − tip) / (L₁ + L₂)`: fingertip-to-target displacement, normalized by total reach.
* `t = (target − [0, H]) / (L₁ + L₂)`: target position relative to the base, normalized the same way.
* Joint velocities are divided by 10 so that every feature has roughly unit scale.

**Design decision: give the policy the displacement directly.** The relative vector Δ can be computed from the other inputs, but providing it explicitly removes the need for the network to learn forward kinematics internally. This shortens training. The trade-off is that the observation carries privileged, perfectly accurate state. A real robot would have to estimate it, which is not modelled in v0.

### Episode structure

* **Control rate:** each `step()` applies the torque for 10 physics substeps, giving 20 ms per action (50 Hz).
* **Horizon:** 100 steps (2 s simulated). Episodes are always **truncated**, never terminated on success, so the agent is rewarded for *holding* the target as well as reaching it.
* **Reset:** start joint angles are drawn from U(0.3, 1.2) rad. Target joint angles are drawn and mapped through FK to a Cartesian target:
  * **Easy:** θ ~ U(0.5, 1.0) rad (training distribution)
  * **Full range:** θ ~ U(0.1, 1.45) rad

  Sampling targets in joint space guarantees that every target can be reached. Sampling directly in Cartesian space would need a separate reachability check.

### Reward

```
r = −d / (L₁ + L₂)  −  0.01 · ‖a‖²  +  1[d ≤ 0.01 m]
```

| Term | Purpose | Trade-off |
|---|---|---|
| Normalized distance | Dense shaping toward the target | No velocity term. The agent is not penalized for oscillating while near the target |
| Action L2 penalty | Discourages large torques | Penalizes *magnitude* only, not *rate of change*. This turned out to matter (see the oscillation analysis) |
| +1 bonus inside 10 mm | Rewards reaching *and staying* in the success region | Inside the radius the reward hardly depends on precision, which encourages "good enough" rather than exact positioning |

`info` reports `distance` (m) and `is_success` (`distance ≤ 0.01`).

---

## PPO training methodology

Training script: `finger/train.py`.

| Setting | Value |
|---|---|
| Algorithm | PPO (Stable-Baselines3 2.9.2), `MlpPolicy` |
| Network | Separate actor and critic MLPs, `pi: [64, 64]`, `vf: [64, 64]` (SB3 defaults) |
| Parallelism | 8 vectorized environments (`make_vec_env`, `DummyVecEnv`) |
| Target distribution | Easy (`easy=True`) |
| Rollout | `n_steps = 2048` per env → 16,384 transitions per update |
| Optimization | 10 epochs, minibatch 64, lr 3 × 10⁻⁴, γ = 0.99, GAE λ = 0.95, clip 0.2, entropy coef. 0 |
| Budget | `total_timesteps = 200_000`. SB3 completes whole rollouts, so the run actually took **13 iterations = 212,992 timesteps** |
| Seed / device | `seed=0`, CPU |
| Wall-clock | about 83 s (about 2,550 steps/s) |

**Why PPO with default hyperparameters:** in v0 the question was whether the environment, observation design and reward could be learned at all. Changing many algorithm settings at once would have mixed up environment problems with tuning problems. On-policy PPO is stable, works with continuous actions, and runs well on a CPU across vectorized environments.

**Why train on easy targets only:** a narrower target distribution gives the policy a denser learning signal early on. The full-range evaluation then tests how far the policy extends beyond the training distribution.

### Training progress

Logged to `runs/run1/progress.csv` (stochastic policy, rolling window over recent episodes):

| Timesteps | Rollout success rate | Mean episode reward | Policy std | Explained variance |
|---:|---:|---:|---:|---:|
| 16,384 | 0.07 | −40.5 | — | — |
| 49,152 | 0.21 | −14.5 | 0.96 | 0.27 |
| 98,304 | 0.34 | 19.3 | 0.83 | 0.17 |
| 147,456 | 0.58 | 45.0 | 0.71 | 0.64 |
| 196,608 | 0.67 | 51.4 | 0.63 | 0.90 |
| 212,992 | 0.64 | 57.1 | 0.61 | 0.94 |

Reward was still rising when training stopped, so the run had **not converged**. The success rates logged during training are lower than the evaluation results below because training samples stochastic actions, while evaluation uses `deterministic=True`.

---

## Experimental results

Evaluation script: `finger/evaluate.py`. Each condition runs **100 episodes** with environment seeds 1000–1099. Success means the fingertip **ends** the episode within **10 mm** of the target. The random baseline samples uniformly from the action space.

| Metric | Random (Easy) | PPO (Easy) | Random (Full Range) | PPO (Full Range) |
|---|---:|---:|---:|---:|
| Success rate | 10% | 87% | 8% | 85% |
| Mean final error (mm) | 38.22 | 6.71 | 44.68 | 6.36 |
| Mean episode reward | −37.52 | 80.89 | −47.12 | 74.92 |

These figures were reproduced from the saved checkpoint `runs/run1/model.zip` and match the run log.

**Interpretation**

* PPO reaches about 8–9× the random success rate and cuts mean final error by about 83–86%.
* Performance drops only slightly from easy to full-range targets (87% → 85%). The full-range distribution *contains* the easy range, though, so this is a partial generalization test, not a fully out-of-distribution one. A breakdown of results by target region has not been done.
* Mean final error (about 6–7 mm) is close to the 10 mm success threshold. The policy is reliable at this tolerance, but this result does not support claims of millimetre precision.

---

## Control oscillation and action smoothing analysis

### Identifying the oscillation

The aggregate metrics above looked healthy. `finger/analyze.py` records a single deterministic episode (`reset(seed=200)`, 100 steps) and plots fingertip error, joint velocities and actuator torques over time.

With the raw policy (α = 1.0), the fingertip enters the 10 mm band within 40 ms and stays there. The joint-level signals show a different picture:

![Raw policy, α = 1.0](finger/analyze_finger_1.png)

* Both motor torques switch between extremes **every control step** (a 2-step period, i.e. about 25 Hz at the 50 Hz control rate). Motor 1 repeatedly hits its −0.05 N·m limit.
* Joint 1's velocity swings by about ±5 rad/s for the whole episode, and the fingertip error ripples between about 4 and 5 mm.

The policy has settled into a **bang-bang limit cycle**. The success metric does not detect it: the oscillation stays entirely inside the 10 mm band, so occupancy is 99% and the episode counts as a success. On a physical actuator, this kind of chattering would mean wasted energy, heating, wear and excitation of unmodelled dynamics.

The likely cause is the reward design. The action penalty acts on torque magnitude, not on how quickly the torque changes. Nothing in the reward measures velocity or smoothness. Inside the success region, alternating between extreme torques costs almost nothing.

### Inference-time low-pass filter

Instead of changing the reward and retraining, a first-order exponential filter was placed between the policy and the environment:

```
a′ₜ = α · aₜ + (1 − α) · a′ₜ₋₁        (a′₋₁ = 0)
```

**Why fix this at inference time first:** the filter isolates the question "is the oscillation a property of the closed-loop dynamics that filtering can remove?" without changing the learned policy. It needs no retraining and is easy to undo. The trade-off is that the policy never saw filtered actions during training. Adding the filter introduces phase lag into a closed loop the policy was not trained for, so stability is not guaranteed.

### Results (single episode, seed 200)

| Metric | α = 1.0 (raw) | α = 0.5 | α = 0.2 |
|---|---:|---:|---:|
| First reach time (ms) | 40 | 60 | 80 |
| Final error (mm) | 5.12 | 4.59 | 3.64 |
| Target occupancy | 99% | 97% | 73% |
| Settling time (ms) | 40 | 100 | 1320 |

*Settling time is the time after which the error stays inside 10 mm for the rest of the episode. Occupancy is the fraction of steps inside 10 mm. All values have 20 ms resolution.*

<table>
<tr>
<th>α = 0.5: oscillation removed</th>
<th>α = 0.2: lag-induced oscillation</th>
</tr>
<tr>
<td><img src="finger/analyze_finger_0.5.png" alt="α = 0.5"></td>
<td><img src="finger/analyze_finger_0.2.png" alt="α = 0.2"></td>
</tr>
</table>

**Observations**

* **α = 0.5:** a short, damped transient in the first 0.5 s, after which joint velocities fall to zero and torques settle to constant gravity-holding values. The persistent limit cycle **is no longer present** in this episode. The cost is 20 ms of extra reach time and a 60 ms longer settling time.
* **α = 0.2:** heavy smoothing does not simply give a slower but cleaner response. The filter's phase lag causes a new, **lower-frequency oscillation** of about 6 Hz. It decays slowly and repeatedly carries the fingertip back outside the 10 mm band. Occupancy falls to 73% and settling takes 1.32 s. The lowest final error (3.64 mm) here is where the slow oscillation happened to be at the last step, not a sign of better control.
* The result follows the usual filtering trade-off. Too little filtering lets high-frequency chatter through. Too much adds enough lag to destabilize a loop that was tuned, through training, for an unfiltered actuator.

### Caveats

> ⚠️ **This is a single-seed, single-episode experiment.** It shows that moderate smoothing *can* remove the observed limit cycle. It does **not** show that α = 0.5 is optimal, or that it behaves the same way for other targets, start poses or policy seeds. A properly chosen smoothing coefficient needs a sweep over α across many episodes and several training seeds, reporting settling time, occupancy and a torque-smoothness measure, together with the aggregate success rate.

---

## Installation and reproduction

### Requirements

Tested with Python 3.13 on Windows 11 and the following package versions:

| Package | Version |
|---|---|
| mujoco | 4.2.0 |
| gymnasium | 1.4.0 |
| stable-baselines3 | 2.9.2 |
| torch | 2.16.0 |
| numpy | 2.5.5 |
| matplotlib | 3.11.2 |

```bash
git clone https://github.com/okekeonna/tact_rl.git
cd tact_rl
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install mujoco==4.2.0 gymnasium==1.4.0 stable-baselines3==2.9.2 torch==2.16.0 numpy==2.5.5 matplotlib==3.11.2
```

### Running

> **Working directory matters.** `FingerEnv` loads `finger/finger.xml` and the scripts load or save `runs/run1/...` using paths relative to the current directory. Run everything from the **repository root**, except `check_tip.py` (see below).

| Task | Command (from repo root) | Notes |
|---|---|---|
| Environment API check | `python finger/check.py` | SB3 `check_env` |
| FK validation | `cd finger && python check_tip.py` | Loads `finger.xml` relative to `finger/` |
| Evaluate saved policy | `python finger/evaluate.py` | Prints the four result blocks: Random/PPO × Easy/Full |
| Oscillation analysis | `python finger/analyze.py` | Set `alpha` at the top of the script. Saves `finger/analyze_finger_{alpha}.png` |
| Interactive viewer | `python finger/visualize.py` | MuJoCo passive viewer, runs until closed |
| Retrain | `python finger/train.py` | ⚠️ **Overwrites** `runs/run1/model.zip` and `progress.csv` |

To reproduce the smoothing table, run `analyze.py` with `alpha = 1`, `0.5` and `0.2`. Note that `alpha = 1` saves to `analyze_finger_1.png`, while `alpha = 1.0` would save to `analyze_finger_1.0.png`.

The evaluation and analysis numbers above were reproduced exactly from the committed checkpoint. Retraining with `seed=0` on CPU should give a similar policy, but bit-for-bit identical results across different library versions or hardware are not guaranteed.

---

## Repository structure

```
tact/
├── finger/                     # TACT v0
│   ├── finger.xml              # MuJoCo model: 2-link finger, motors, tip/target sites
│   ├── tact_env.py             # FingerEnv: Gymnasium environment, FK, reward
│   ├── train.py                # PPO training (8 envs, easy targets)
│   ├── evaluate.py             # 100-episode evaluation vs. random baseline
│   ├── analyze.py              # Single-episode time-series + action-smoothing metrics
│   ├── visualize.py            # Interactive MuJoCo viewer with trained policy
│   ├── check.py                # SB3 check_env
│   ├── check_tip.py            # Analytic FK vs. MuJoCo tip validation
│   ├── pendulum.py             # Gymnasium Pendulum-v1 sanity check (random actions)
│   ├── analyze_finger_1.png    # Analysis plot, α = 1.0
│   ├── analyze_finger_0.5.png  # Analysis plot, α = 0.5
│   ├── analyze_finger_0.2.png  # Analysis plot, α = 0.2
│   └── analyze_finger.png      # Earlier output of analyze.py (identical to α = 0.2)
├── runs/run1/
│   ├── model.zip               # Trained PPO checkpoint used for all reported results
│   └── progress.csv            # Training log
├── run/test/model.zip          # Earlier test checkpoint (not used by any script)
└── minirnns/                   # Separate neural-network learning exercises (not part of TACT v0)
```

---

## Limitations and future work

### Completed in v0

- [x] MuJoCo model of a 2-DOF torque-controlled finger under gravity
- [x] Analytic forward kinematics, validated against simulation
- [x] Custom Gymnasium environment passing `check_env`
- [x] PPO policy trained on easy targets (about 213k timesteps), evaluated on easy and full-range targets against a random baseline
- [x] Identification of a bang-bang control limit cycle hidden by the success metric
- [x] Inference-time action-smoothing experiment showing the trade-off between chatter and lag

### Current limitations

* **Single training seed** and a **single analysis episode**. No confidence intervals.
* **Loose tolerance:** 10 mm is about 11% of the 93 mm reach. Mean final error (about 6–7 mm) is near the threshold.
* **Unconverged training:** reward was still rising at 213k timesteps.
* **No classical baseline.** The comparison is only against random actions, which is a weak reference.
* **Privileged, noise-free observations.** No sensor noise, latency, actuator dynamics or domain randomization.
* **Reward does not penalize chatter.** Smoothness is only enforced afterwards by a filter the policy was not trained with.
* **Free-space motion only.** No contact, force or tactile sensing yet, which is the main subject of TACT.
* **Simulation only.** No physical deployment or sim-to-real evaluation.

### Future work (not yet started)

- [ ] **Classical controller comparison:** a Jacobian-transpose / operational-space PD controller with gravity compensation as a proper baseline
- [ ] **Multi-seed validation:** several training seeds and an α sweep over many episodes, with confidence intervals and torque-smoothness metrics
- [ ] **Smoothness in training:** action-rate penalties or training with the filter in the loop, compared against inference-only filtering
- [ ] **Tighter positioning tolerances:** progressively stricter success radii (e.g. 5 mm → 2 mm)
- [ ] **Contact-force control:** reaching and applying a target force against surfaces
- [ ] **Tactile sensing:** simulated touch sensors added to the fingertip and to the observation
- [ ] **Multi-finger manipulation:** extending from one finger to coordinated multi-finger tasks
