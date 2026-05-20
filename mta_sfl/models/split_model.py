import torch
from torch.utils.checkpoint import checkpoint

class MultiTierSplitModel:
    def __init__(self, model, device):
        self.model = model
        self.device = device

    def validate(self, p):
        p1, p2, p3 = p
        assert 1 <= p1 <= p2 <= p3 <= self.model.depth

    def run_segment(self, x, start, end, ckpt=True):
        for i in range(start, end):
            if ckpt and x.requires_grad:
                x = checkpoint(self.model.layers[i], x, use_reentrant=False)
            else:
                x = self.model.layers[i](x)
        return x

    def forward_split(self, x, p, bridge=False):
        self.validate(p)
        p1, p2, p3 = p
        s1 = self.run_segment(x, 0, p1, ckpt=True)
        s2 = self.run_segment(s1, p1, p2, ckpt=True) if p2 > p1 else s1
        s3 = s2 if bridge else (self.run_segment(s2, p2, p3, ckpt=True) if p3 > p2 else s2)
        out = self.run_segment(s3, p3, self.model.depth, ckpt=False)
        return out, {"iot_smash": s1, "puav_smash": s2, "ruav_smash": s3}
