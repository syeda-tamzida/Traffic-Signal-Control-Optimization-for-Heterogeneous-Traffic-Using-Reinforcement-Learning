# Reinforcement-Learning Traffic Signal Control under Heterogeneous Traffic: Tigerpass, Chattogram

Can deep reinforcement learning control a real intersection where **rickshaws, CNG auto-rickshaws, human haulers, motorcycles, buses and cars** share the road? This repository applies two state-of-the-art RL signal controllers, **IDQN** and **MPLight**, to the Tigerpass intersection in Chattogram, Bangladesh, and compares them with the existing fixed-time plan in SUMO.

The experiments are built on the [RESCO benchmark](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/f0935e4cd5920aa6c7c996a5ee53a70f-Abstract-round1.html) (Ault & Sharon, NeurIPS 2021). This repository adds the Tigerpass scenario, its signal definition and the experiment configuration.

<p align="center"><img src="figures/tigerpass_fixed_vs_rl.gif" width="100%" alt="Side-by-side animation of the Tigerpass intersection under the fixed-time plan and a reinforcement-learning controller"></p>
<p align="center"><em>The same traffic under the fixed-time plan (left) and a reinforcement-learning controller (right), simulated minutes 5–17. Vehicles are drawn to scale and coloured by type; stop lines show the signal. <a href="figures/tigerpass_fixed_vs_rl.mp4">MP4</a> · <a href="#video-fixed-time-vs-reinforcement-learning">how it was made</a></em></p>

<p align="center"><img src="figures/sumo_plotting.png" width="65%" alt="Tigerpass network in SUMO (a) and turning-movement demand (b)"></p>

## Key results

After training (last ~10 of 150 episodes), compared with the fixed-time plan. Values are read from the learning curves below.

| Controller | Waiting time | Queue length | Delay (time loss) |
|---|---|---|---|
| Fixed time | ~168 s | ~193 | ~1,385 s |
| **MPLight** | ~82 s (**−51%**) | ~88 (**−54%**) | ~1,205 s (−13%) |
| **IDQN** | ~94 s (−44%) | ~129 (−33%) | ~840 s (**−39%**) |

- **Both RL controllers clearly beat the fixed-time plan** on every measure.
- **There is a trade-off between the two:** MPLight, which optimizes pressure, gives the shortest queues and waiting times, while IDQN, which optimizes waiting time per step, gives the largest reduction in total delay.
- **RL uses much shorter phases.** The fixed plan runs ~67 s phases, while the learned controllers settle on 10–25 s, adapting quickly to the mixed traffic.

<p align="center"><img src="figures/results_overview.png" width="95%" alt="Waiting time, phase length, queue length and delay over training episodes"></p>

## Scenario

| | |
|---|---|
| Location | Tigerpass intersection, Chattogram, Bangladesh |
| Layout | 4-leg signalized intersection, one signal (`t`), 4 phases |
| Demand | 10 turning movements, 226–585 veh/h each |
| Vehicle mix | car 26%, CNG 22%, motorcycle 16%, bus 11%, human hauler 7%, rickshaw 6%, truck 5%, tempo 4%, bicycle 3% |
| Fixed-time plan | green 33 s / 6 s per direction pair with 2 s transitions |

The scenario is also available as a standalone, pip-installable package for [sumo-rl](https://github.com/LucasAlegre/sumo-rl) users: **[mixed-traffic-sumo](https://github.com/syeda-tamzida/mixed-traffic-sumo)**.

## Controllers

| | State | Reward | Network |
|---|---|---|---|
| **Fixed time** | – | – | original signal plan |
| **IDQN** | DRQ lane features | negative waiting time | DQN, 3 layers × 64 units |
| **MPLight** | phase pressure | negative pressure | FRAP-based DQN |

Both learning agents use a learning rate of 1e-3, batch size 32, discount 0.99, a replay buffer of 20,000, target updates every 500 steps and ε decaying from 1.0 to 0 over 80% of training. Full settings are in [`src/config/agent.yaml`](src/config/agent.yaml).

## Video: fixed-time vs reinforcement learning

The trained RESCO models were not saved, so the controller in the video was re-trained for it with a small, self-contained script in [`video/`](video). It follows the IDQN setup in [`src/config/agent.yaml`](src/config/agent.yaml):
- the same decision step (5 s), 4 green phases and 3 s yellow on a switch;
- a lane state of stopped vehicles, approaching vehicles and accumulated waiting time, plus the current phase;
- a negative-waiting-time reward;
- the same network (3 × 64), learning rate, batch size, discount, buffer and target updates;
- 150 one-hour training episodes.

It is written in NumPy and runs SUMO through libsumo, so it needs no RESCO, PyTorch or GPU. Training took about 4 minutes on two CPU cores.

On 5 random seeds not used in training (one simulated hour each), the re-trained controller compares with the fixed-time plan as follows:

| | Fixed time | Re-trained DQN | Change |
|---|---|---|---|
| Waiting time per vehicle | 228 s | 166 s | −27% |
| Vehicles stopped (average) | 92 | 73 | −20% |
| Vehicles that finished their trip | 1,272 | 1,498 | +18% |

These gains are smaller than those of the RESCO IDQN in the results above (−44% waiting time). The re-trained controller is a simpler implementation, trained once, and the run uses SUMO 1.28 rather than 1.23. The paper's results come from RESCO; this controller exists only to illustrate them in the video.

```bash
pip install eclipse-sumo libsumo sumolib numpy pandas matplotlib
cd video
python train.py 150      # trains and saves idqn_tigerpass.npz (already included)
python evaluate.py       # fixed time vs DQN on seeds 1000-1004 -> eval.csv
python record.py         # records both runs on seed 1000
python render.py 300 1020 ../figures/tigerpass_fixed_vs_rl.mp4
```

## Repository structure

```
src/environments/tigerpass/   SUMO network, routes and configuration for Tigerpass
src/config/signal.yaml        Tigerpass signal phases, lane sets and fixed-time plan
src/config/agent.yaml         IDQN, MPLight and fixed-time settings
src/config/config.yaml        Experiment settings (episodes, step length, yellow time…)
src/agents, src/mdp_options   RESCO agents, states and rewards used in the experiments
figures/                      Network figure, learning curves and the comparison video
video/                        Self-contained DQN re-training, evaluation and video rendering
```

## Running the experiments

This code runs inside a RESCO installation; files such as `resco_benchmark/utils` come from RESCO itself.

1. Install [SUMO](https://sumo.dlr.de/docs/Installing/index.html) and set `SUMO_HOME`.
2. Install the RESCO benchmark and its requirements (PyTorch, PFRL, quik-config).
3. Copy `src/environments/tigerpass/` into RESCO's `environments/` folder, and merge the `tigerpass` entries from `src/config/signal.yaml` and `pretty_names.yaml` into RESCO's config files.
4. Run each controller from RESCO's `resco_benchmark` folder:

```bash
python main.py @tigerpass @FIXED
python main.py @tigerpass @IDQN
python main.py @tigerpass @MPLight
```

Add `libsumo:False` on systems where libsumo is unavailable, or `gui:True` to watch the simulation.

## Citation

```bibtex
@misc{akter2026tigerpassrl,
  title  = {Traffic Signal Control Optimization for Heterogeneous Traffic Using Reinforcement Learning},
  author = {Akter, Syeda Tamzida and others},
  year   = {2026},
  note   = {Under review}
}
```

Please also cite RESCO, on which these experiments are built:

```bibtex
@inproceedings{ault2021reinforcement,
  title     = {Reinforcement Learning Benchmarks for Traffic Signal Control},
  author    = {Ault, James and Sharon, Guni},
  booktitle = {Proceedings of the 35th Conference on Neural Information Processing Systems (NeurIPS 2021) Track on Datasets and Benchmarks},
  year      = {2021}
}
```

## License

The Tigerpass scenario, configuration and figures are released under the MIT License (see `LICENSE`). Files adapted from RESCO remain subject to RESCO's original license.
