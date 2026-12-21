import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


def get_loaders(data_dir='./data_cifar10/', train_batch_size=128, eval_batch_size=500, num_workers=4):
    normalize = transforms.Normalize(MEAN, STD)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), normalize])

    train_set = CIFAR10(data_dir, train=True, transform=train_tf, download=True)
    test_set = CIFAR10(data_dir, train=False, transform=test_tf, download=True)

    train_loader = DataLoader(train_set, batch_size=train_batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=eval_batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model, loader):
    """Top-1 accuracy in percent over a whole loader."""
    device = next(model.parameters()).device
    model.eval()
    correct = 0
    for images, labels in loader:
        outputs = model(images.to(device))
        correct += outputs.argmax(dim=1).eq(labels.to(device)).sum().item()
    return 100.0 * correct / len(loader.dataset)


def load_checkpoint(model, path):
    model.load_state_dict(torch.load(path, map_location='cpu'))
    return model