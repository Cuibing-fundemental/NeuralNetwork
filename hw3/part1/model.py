import torch
from torch import nn

class BasicBlock(nn.Module):
    def __init__(self,in_channels,out_channels,stride=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        
        self.conv1 = nn.Conv2d(in_channels,out_channels,kernel_size=3,stride=stride,padding=1,bias = False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels,out_channels,kernel_size=3,stride=1,padding=1,bias = False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels,out_channels,kernel_size=1,stride=stride,padding=0,bias = False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self,x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.stride != 1 or self.in_channels != self.out_channels:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out
    
class ResNet(nn.Module):
    def __init__(self,block,num_classes=10):
        super().__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3,64,kernel_size=3,stride=1,padding=1,bias = False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(block,128,stride=2) #32->16
        self.layer2 = self._make_layer(block,256,stride=2) #16->8

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(256,num_classes)

    def _make_layer(self,block,out_channels,stride):
        layer = block(self.in_channels,out_channels,stride)
        self.in_channels = out_channels
        
        return layer

    def forward(self,x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)

        x = self.avgpool(x)
        x = torch.flatten(x,1)
        x = self.fc(x)

        return x

class ResNetSmall(nn.Module):
    def __init__(self,block,num_classes=10):
        super().__init__()
        self.in_channels = 16

        self.conv1 = nn.Conv2d(3,16,kernel_size=3,stride=1,padding=1,bias = False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(block,32,stride=2) #32->16
        self.layer2 = self._make_layer(block,64,stride=2) #16->8

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(64,num_classes)

    def _make_layer(self,block,out_channels,stride):
        layer = block(self.in_channels,out_channels,stride)
        self.in_channels = out_channels
        
        return layer

    def forward(self,x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)

        x = self.avgpool(x)
        x = torch.flatten(x,1)
        x = self.fc(x)

        return x

class BasicBlockSigmoid(nn.Module):
    def __init__(self,in_channels,out_channels,stride=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        
        self.conv1 = nn.Conv2d(in_channels,out_channels,kernel_size=3,stride=stride,padding=1,bias = False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.sigmoid = nn.Sigmoid()
        self.conv2 = nn.Conv2d(out_channels,out_channels,kernel_size=3,stride=1,padding=1,bias = False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels,out_channels,kernel_size=1,stride=stride,padding=0,bias = False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self,x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.sigmoid(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.stride != 1 or self.in_channels != self.out_channels:
            identity = self.downsample(x)

        out += identity
        out = self.sigmoid(out)

        return out

