from VGG_Loss_Landscape import train

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
import os
import random
from tqdm import tqdm as tqdm
from IPython import display

from models.vgg import VGG_A
from models.vgg import VGG_A_BatchNorm # you need to implement this network
from data.loaders import get_cifar_loader


def main():
    lr_list = [1e-3, 2e-3, 1e-4, 5e-4]
    EPOCHES = 20
    train_loader = get_cifar_loader(train=True)
    val_loader = get_cifar_loader(train=False)


    if  not os.path.exists('log'):
        os.makedirs('log')

    for lr in lr_list:
        model = VGG_A_BatchNorm()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        loss, grads = train(model, optimizer, criterion, train_loader, val_loader, epochs_n=EPOCHES)
        np.savetxt(os.path.join('log', 'BN_{}.txt'.format(lr)), loss, fmt='%s', delimiter=' ')

    for lr in lr_list:
        model = VGG_A()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        loss, grads = train(model, optimizer, criterion, train_loader, val_loader, epochs_n=EPOCHES)
        np.savetxt(os.path.join('log', 'NoBN_{}.txt'.format(lr)), loss, fmt='%s', delimiter=' ')

if __name__ == '__main__':
    main()