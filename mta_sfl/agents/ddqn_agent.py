import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from .replay_buffer import ReplayBuffer

class QNet(nn.Module):
    def __init__(self, s_dim, a_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(s_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, a_dim))
    def forward(self, x):
        return self.net(x)

class DDQNAgent:
    def __init__(self, state_dim, action_dim, cfg, device):
        self.device = device
        self.q = QNet(state_dim, action_dim).to(device)
        self.tq = QNet(state_dim, action_dim).to(device)
        self.tq.load_state_dict(self.q.state_dict())
        self.opt = optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.scaler = GradScaler(enabled=(device.type == "cuda"))
        self.rb = ReplayBuffer(cfg.ddqn_buffer, state_dim, device)
        self.gamma, self.eps, self.eps_end, self.eps_decay = cfg.ddqn_gamma, cfg.ddqn_eps_start, cfg.ddqn_eps_end, cfg.ddqn_eps_decay
        self.tau, self.batch_size, self.beta = cfg.ddqn_tau, cfg.ddqn_batch, cfg.ddqn_beta
        self.action_dim = action_dim
        self.visits = {}

    def intrinsic(self, s, a):
        key = (tuple((s * 20).round().int().tolist()), int(a))
        self.visits[key] = self.visits.get(key, 0) + 1
        return self.beta / (self.visits[key] ** 0.5)

    def act(self, s):
        if torch.rand(1, device=self.device).item() < self.eps:
            return int(torch.randint(0, self.action_dim, (1,), device=self.device).item())
        with torch.no_grad():
            return int(self.q(s.unsqueeze(0)).argmax(dim=1).item())

    def update(self):
        if self.rb.size < self.batch_size:
            return 0.0
        s, a, r, ns, d = self.rb.sample(self.batch_size)
        with autocast(enabled=(self.device.type == "cuda")):
            q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
            next_a = self.q(ns).argmax(dim=1)
            next_q = self.tq(ns).gather(1, next_a.unsqueeze(1)).squeeze(1)
            target = r + (1.0 - d) * self.gamma * next_q
            loss = nn.functional.mse_loss(q_sa, target.detach())
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt)
        self.scaler.update()
        with torch.no_grad():
            for p, tp in zip(self.q.parameters(), self.tq.parameters()):
                tp.mul_(1 - self.tau).add_(self.tau * p)
        self.eps = max(self.eps_end, self.eps * self.eps_decay)
        return float(loss.item())
