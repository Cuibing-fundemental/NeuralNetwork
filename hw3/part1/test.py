import torch

from data import test_loader,test_loader_aug
from model import BasicBlock, BasicBlockSigmoid, ResNet, ResNetSmall

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ResNet(block=BasicBlockSigmoid).to(device)
file = "part1_sigmoid"
model.load_state_dict(torch.load(f"models/{file}.pth", map_location=device))


with torch.no_grad():
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for data, target in test_loader_aug:
        data, target = data.to(device), target.to(device)

        output = model(data)
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)

    accuracy = 100.0 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")