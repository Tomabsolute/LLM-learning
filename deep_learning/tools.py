import torch
import torchvision
from torch.utils import data
from torchvision import transforms

def load_data_fashion_mnist(batch_size,resize = None):
    trans = [transforms.ToTensor()]
    if resize:
        trans.insert(0,transforms.Resize(resize))
    trans = transforms.Compose(trans)
    mnist_train = torchvision.datasets.FashionMNIST(
        root="data",train=True,transform=trans,download=True
    )
    mnist_test = torchvision.datasets.FashionMNIST(
        root="data",train=False,transform=trans,download=True
    )
    return (data.DataLoader(
        mnist_train,batch_size,shuffle=True,num_workers=4
    ),
    data.DataLoader(
        mnist_test,batch_size,shuffle=True,num_workers=4
    ))

class Accumulator():
    def __init__(self,n):
        self.data = [0.]*n

    def add(self,*args):
        self.data = [a+float(b) for a,b in zip(self.data,args)]

    def reset(self):
        self.data = [0.]*len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
    
def accuracy(y_hat, y):
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        y_hat = y_hat.argmax(axis=1)
    cmp = y_hat == y
    return cmp.type(y.dtype).sum()

