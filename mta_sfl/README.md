# MTA-SFL Research Simulation

GPU-first PyTorch simulation for four-tier multi-tier adaptive split learning in UAV-IoT swarms.

## Features
- Four-tier split learning (IoT -> Primary UAV -> Relay UAV -> Cloud)
- DDQN routing with pseudo-count intrinsic exploration
- LinUCB split allocation across all valid `(p1,p2,p3)`
- Top-k sparsification for smashed data
- OFDMA association with capacity and SNR constraints
- Dynamic graph topology with clustering and hop features
- Bridge mode (`p2 == p3`) when relay energy is critical
- Latency, energy, regret, stability, throughput, compression metrics

## Run
```bash
python mta_sfl/main.py --dataset cifar10 --rounds 20
```
