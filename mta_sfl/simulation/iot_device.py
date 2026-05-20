import torch
class IoTDevices:
    def __init__(self,n,init_e,device):
        self.pos=torch.rand(n,2,device=device)*1000
        self.energy=torch.full((n,),init_e,device=device)
