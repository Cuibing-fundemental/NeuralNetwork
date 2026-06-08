from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from data import test_loader_aug
from model import BasicBlock, ResNet


def normalize_kernel(kernel: torch.Tensor) -> torch.Tensor:
    """Normalize a single 3-channel kernel for visualization."""
    kernel = kernel.detach().cpu()
    kernel = kernel.permute(1, 2, 0)  # CHW -> HWC
    kernel = kernel - kernel.min()
    max_val = kernel.max()
    if max_val > 0:
        kernel = kernel / max_val
    return kernel


def denormalize_image(image: torch.Tensor) -> torch.Tensor:
    """Undo the CIFAR-10 normalization used in the augmented test set."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=image.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=image.device).view(3, 1, 1)
    image = image * std + mean
    return image.clamp(0.0, 1.0)


def normalize_feature_map(feature_map: torch.Tensor) -> torch.Tensor:
    """Normalize a single 2D feature map for visualization."""
    feature_map = feature_map.detach().cpu()
    feature_map = feature_map - feature_map.min()
    max_val = feature_map.max()
    if max_val > 0:
        feature_map = feature_map / max_val
    return feature_map


def main() -> None:
    root = Path(__file__).resolve().parent
    ckpt_path = root / "models" / "best_model.pth"
    kernel_output_path = root / "conv1_kernels.png"
    input_image_output_path = root / "first_test_image.png"
    feature_map_output_path = root / "first_test_image_feature_maps.png"
    feature_map_tensor_path = root / "first_test_image_feature_maps.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:",device)

    model = ResNet(block=BasicBlock).to(device)
    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    test_images, _ = next(iter(test_loader_aug))
    input_image = test_images[0].unsqueeze(0).to(device)
    raw_input_image = denormalize_image(input_image[0]).detach().cpu()

    with torch.no_grad():
        feature_maps = model.conv1(input_image)

    feature_maps = feature_maps[0].detach().cpu()
    torch.save(feature_maps, feature_map_tensor_path)

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(raw_input_image.permute(1, 2, 0))
    ax.set_title("First Test Image", fontsize=12)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(input_image_output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    rows, cols = 8, 8
    fig, axes = plt.subplots(rows, cols, figsize=(16, 16))
    fig.suptitle("Conv1 Feature Maps for the First Test Image", fontsize=16)

    for idx, ax in enumerate(axes.flat):
        if idx < feature_maps.shape[0]:
            fmap = normalize_feature_map(feature_maps[idx])
            ax.imshow(fmap, cmap="viridis")
            ax.set_title(f"{idx}", fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(feature_map_output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    kernels = model.conv1.weight.data  # [64, 3, 3, 3]
    num_kernels = kernels.shape[0]

    fig, axes = plt.subplots(rows, cols, figsize=(16, 16))
    fig.suptitle("First Layer Convolution Kernels (conv1)", fontsize=16)

    for idx, ax in enumerate(axes.flat):
        if idx < num_kernels:
            kernel_img = normalize_kernel(kernels[idx])
            ax.imshow(kernel_img)
            ax.set_title(f"{idx}", fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(kernel_output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved first test image to: {input_image_output_path}")
    print(f"Saved first-layer feature map visualization to: {feature_map_output_path}")
    print(f"Saved raw feature maps to: {feature_map_tensor_path}")
    print(f"Saved first-layer kernel visualization to: {kernel_output_path}")


if __name__ == "__main__":
    main()
