from dataclasses import dataclass, asdict
from pathlib import Path
import argparse, json, random, yaml
import numpy as np
import torch

@dataclass
class Config:
    seed:int=42; rounds:int=20; batch_size:int=128; lr:float=1e-3
    dataset:str='cifar10'; data_dir:str='./data'; out_dir:str='./outputs'
    num_iot:int=50; num_primary:int=6; num_relay:int=6; kmax:int=20
    bandwidth:float=20e6; snr_min:float=2.0; gamma_threshold:float=2.0
    iot_cpu:float=0.8e9; puav_cpu:float=1.8e9; ruav_cpu:float=1.6e9; cloud_cpu:float=10e9
    kappa:float=1e-28; tx_power_iot:float=0.8; tx_power_uav:float=1.2
    e_init_iot:float=500.0; e_init_uav:float=2500.0; e_critical:float=150.0
    ddqn_gamma:float=0.99; ddqn_eps_start:float=1.0; ddqn_eps_end:float=0.05; ddqn_eps_decay:float=0.995
    ddqn_tau:float=0.01; ddqn_batch:int=128; ddqn_buffer:int=100000; ddqn_beta:float=0.25
    linucb_alpha:float=0.5; linucb_lambda:float=1.0; topk_ratio:float=0.1
    w1:float=1.0; w2:float=0.8; w3:float=0.7
    num_workers:int=4
    device:str='cuda' if torch.cuda.is_available() else 'cpu'

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

def load_config(path=None):
    cfg = Config()
    if path:
        p = Path(path)
        data = yaml.safe_load(p.read_text()) if p.suffix in {'.yml', '.yaml'} else json.loads(p.read_text())
        for k, v in data.items(): setattr(cfg, k, v)
    return cfg

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, default=None)
    ap.add_argument('--dataset', type=str, default=None)
    ap.add_argument('--rounds', type=int, default=None)
    ap.add_argument('--resume', type=str, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.dataset: cfg.dataset = args.dataset
    if args.rounds: cfg.rounds = args.rounds
    return cfg, args

def dump_config(cfg, out_path):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(yaml.safe_dump(asdict(cfg)))
