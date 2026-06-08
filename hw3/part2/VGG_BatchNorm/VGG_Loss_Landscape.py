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

# ## Constants (parameters) initialization
device_id = [0,1,2,3]
num_workers = 4
batch_size = 128

# add our package dir to path 
module_path = os.path.dirname(os.getcwd())
home_path = module_path
figures_path = os.path.join(home_path, 'log', 'figures')
models_path = os.path.join(home_path, 'log', 'models')

# Make sure you are using the right device.
device_id = device_id
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
# print(torch.cuda.get_device_name(3))



# Initialize your data loader and
# make sure that dataloader works
# as expected by observing one
# sample from it.
train_loader = get_cifar_loader(train=True)
val_loader = get_cifar_loader(train=False)
# for X,y in train_loader:
#     ## --------------------
#     # Add code as needed
#     #
#     #
#     #
#     #
#     ## --------------------
#     break



# This function is used to calculate the accuracy of model classification
def get_accuracy(model, val_loader, device):
    with torch.no_grad():
        model.eval()
        correct = 0
        total = 0
        for data in val_loader:
            x, y = data
            x = x.to(device)
            y = y.to(device)
            prediction = model(x)
            _, predicted = torch.max(prediction.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
    return correct / total

# Set a random seed to ensure reproducible results
def set_random_seeds(seed_value=0, device='cpu'):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu': 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# We use this function to complete the entire
# training process. In order to plot the loss landscape,
# you need to record the loss value of each step.
# Of course, as before, you can test your model
# after drawing a training round and save the curve
# to observe the training
def train(model, optimizer, criterion, train_loader, val_loader, scheduler=None, epochs_n=100, best_model_path=None):
    model.to(device)
    learning_curve = [np.nan] * epochs_n
    train_accuracy_curve = [np.nan] * epochs_n
    val_accuracy_curve = [np.nan] * epochs_n
    max_val_accuracy = 0
    max_val_accuracy_epoch = 0

    batches_n = len(train_loader)
    losses_list = []
    grads = []
    for epoch in tqdm(range(epochs_n), unit='epoch'):
        if scheduler is not None:
            scheduler.step()
        model.train()

        loss_list = []  # use this to record the loss value of each step
        grad = []  # use this to record the loss gradient of each step
        learning_curve[epoch] = 0  # maintain this to plot the training curve

        for data in train_loader:
            x, y = data
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)
            # You may need to record some variable values here
            # if you want to get loss gradient, use
            # grad = model.classifier[4].weight.grad.clone()
            
            loss_list.append(loss.item())
            learning_curve[epoch] += loss.item()

            loss.backward()
            grad.append(model.classifier[4].weight.grad.clone().cpu().numpy())
            optimizer.step()

        val_acc = get_accuracy(model, val_loader, device)
        val_accuracy_curve[epoch] = val_acc
        if val_acc > max_val_accuracy:
            max_val_accuracy = val_acc
            max_val_accuracy_epoch = epoch
            if best_model_path is not None:
                torch.save(model.state_dict(), best_model_path)

        
        losses_list.extend(loss_list)
        grads.append(grad)
        display.clear_output(wait=True)
        f, axes = plt.subplots(1, 2, figsize=(15, 3))

        learning_curve[epoch] /= batches_n

        axes[0].plot(learning_curve, label='Training Loss')
        axes[0].set_title("Training Loss Curve")
        axes[0].legend()

        axes[1].plot(val_accuracy_curve, label='Validation Accuracy')
        axes[1].set_title("Validation Accuracy Curve")
        axes[1].legend()
        # plt.show()

    plt.savefig(os.path.join(figures_path, 'training_curve.png'), dpi=300, bbox_inches='tight')

    return losses_list, grads


# Train your model
# feel free to modify
epo = 20
loss_save_path = 'log'
grad_save_path = 'log'

set_random_seeds(seed_value=2020, device=device)
model = VGG_A()
# model = VGG_A_BatchNorm()
lr = 0.001
optimizer = torch.optim.Adam(model.parameters(), lr = lr)
criterion = nn.CrossEntropyLoss()
loss, grads = train(model, optimizer, criterion, train_loader, val_loader, epochs_n=epo, best_model_path=os.path.join(models_path, 'best_model.pth'))
if not os.path.exists(loss_save_path):
    os.makedirs(loss_save_path)
if not os.path.exists(grad_save_path):
    os.makedirs(grad_save_path)
np.savetxt(os.path.join(loss_save_path, 'loss.txt'), loss, fmt='%s', delimiter=' ')
# np.savetxt(os.path.join(grad_save_path, 'grads.txt'), grads, fmt='%s', delimiter=' ')

# Maintain two lists: max_curve and min_curve,
# select the maximum value of loss in all models
# on the same step, add it to max_curve, and
# the minimum value to min_curve
min_curve = []
max_curve = []
## --------------------
# Add your code
#
#
#
#
## --------------------

# Use this function to plot the final loss landscape,
# fill the area between the two curves can use plt.fill_between()
def plot_loss_landscape(all_losses, label="Model"):

    min_len = min(len(losses) for losses in all_losses)
    all_losses = [losses[:min_len] for losses in all_losses]

    loss_array = np.array(all_losses)  # shape: [num_lrs, num_steps]

    max_curve = loss_array.max(axis=0)
    min_curve = loss_array.min(axis=0)
    mean_curve = loss_array.mean(axis=0)

    steps = np.arange(min_len)

    plt.figure(figsize=(8, 5))
    plt.plot(steps, mean_curve, label=f"{label} mean loss")
    plt.fill_between(
        steps,
        min_curve,
        max_curve,
        alpha=0.3,
        label=f"{label} min-max range"
    )
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("Loss Landscape / Loss Variation")
    plt.legend()
    plt.grid(True)
    plt.show()