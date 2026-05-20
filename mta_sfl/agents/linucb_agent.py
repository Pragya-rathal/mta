import itertools
import torch

class LinUCB:
    def __init__(self, L, d_ctx, alpha, lamb, device):
        self.device = device
        self.alpha = alpha
        self.actions = [a for a in itertools.product(range(1, L + 1), repeat=3) if a[0] <= a[1] <= a[2]]
        self.A = [torch.eye(d_ctx, device=device) * lamb for _ in self.actions]
        self.b = [torch.zeros(d_ctx, device=device) for _ in self.actions]

    def select(self, contexts, feasible_mask):
        best_ucb, best_idx = -1e18, 0
        for i, x in enumerate(contexts):
            if not feasible_mask[i]:
                continue
            A_inv = torch.linalg.inv(self.A[i])
            theta = A_inv @ self.b[i]
            mu = x @ theta
            conf = self.alpha * torch.sqrt(torch.clamp(x @ (A_inv @ x), min=1e-12))
            ucb = float((mu + conf).item())
            if ucb > best_ucb:
                best_ucb, best_idx = ucb, i
        return best_idx, self.actions[best_idx], best_ucb

    def update(self, action_idx, x, reward):
        self.A[action_idx] += torch.outer(x, x)
        self.b[action_idx] += reward * x
