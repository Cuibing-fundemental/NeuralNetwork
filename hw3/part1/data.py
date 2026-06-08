from torchvision import datasets, transforms
from torch.utils.data import DataLoader,random_split
import torchvision.transforms as T

cifar10_trainval = datasets.CIFAR10(root="./data", train=True, download=True, transform=transforms.ToTensor())
cifar10_test = datasets.CIFAR10(root="./data", train=False, download=True, transform=transforms.ToTensor())

train_size = 45000
val_size = 5000

train_dataset, val_dataset = random_split(
    cifar10_trainval,
    [train_size, val_size]
)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
test_loader = DataLoader(cifar10_test, batch_size=128, shuffle=False)

transform_aug = T.Compose([
    T.RandomCrop(32, padding=4),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])
transform_aug_test = T.Compose([
    T.ToTensor(),
    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

train_dataset_aug = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_aug)
test_dataset_aug = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_aug_test)

train_size = 49000
val_size = 1000

train_dataset, val_dataset = random_split(
    train_dataset_aug,
    [train_size, val_size]
)

train_loader_aug = DataLoader(train_dataset_aug, batch_size=128, shuffle=True)
val_loader_aug = DataLoader(val_dataset, batch_size=128, shuffle=False)
test_loader_aug = DataLoader(test_dataset_aug, batch_size=128, shuffle=False)