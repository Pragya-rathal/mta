import torch
class UAV:
    def __init__(self,n,init_e,device):
        self.pos=torch.rand(n,2,device=device)*1000
        self.energy=torch.full((n,),init_e,device=device)
    def move(self): self.pos=torch.clamp(self.pos+torch.randn_like(self.pos)*8.0,0,1000)
