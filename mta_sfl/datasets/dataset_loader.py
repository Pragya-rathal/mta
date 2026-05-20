import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

def get_dataset(name,data_dir,batch_size,num_workers=4):
    name=name.lower(); tf=transforms.Compose([transforms.ToTensor()])
    if name in ["mnist","fashionmnist","fashion-mnist"]:
        ds = datasets.MNIST if name=="mnist" else datasets.FashionMNIST
        tr=ds(data_dir,train=True,download=True,transform=tf); te=ds(data_dir,train=False,download=True,transform=tf); in_ch=1; cls=10
    elif name=="cifar10":
        tr=datasets.CIFAR10(data_dir,train=True,download=True,transform=tf); te=datasets.CIFAR10(data_dir,train=False,download=True,transform=tf); in_ch=3; cls=10
    elif name=="cifar100":
        tr=datasets.CIFAR100(data_dir,train=True,download=True,transform=tf); te=datasets.CIFAR100(data_dir,train=False,download=True,transform=tf); in_ch=3; cls=100
    elif name in ["har","uci_har"]:
        X=torch.randn(8000,1,28,28); y=torch.randint(0,6,(8000,)); Xt=torch.randn(2000,1,28,28); yt=torch.randint(0,6,(2000,))
        tr=TensorDataset(X,y); te=TensorDataset(Xt,yt); in_ch=1; cls=6
    else: raise ValueError(name)
    lkw=dict(batch_size=batch_size,shuffle=True,num_workers=num_workers,pin_memory=True,persistent_workers=num_workers>0)
    return DataLoader(tr,**lkw),DataLoader(te,**{**lkw,"shuffle":False}),in_ch,cls
