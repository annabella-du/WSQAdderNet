import time
import math
import torch
from resnet20 import resnet20
from utils import evaluate


def train(model_type, epochs, train_loader, test_loader, save_path):
    model = resnet20(model_type=model_type).cuda()
    criterion = torch.nn.CrossEntropyLoss().cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)

    for epoch in range(epochs):
        lr = 0.05 * (1 + math.cos(epoch / epochs * math.pi))
        for group in optimizer.param_groups:
            group['lr'] = lr

        start = time.time()
        model.train()
        for images, labels in train_loader:
            images, labels = images.cuda(), labels.cuda()
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

        acc = evaluate(model, test_loader)
        print(f'[{model_type}] epoch {epoch + 1}/{epochs}  {time.time() - start:.1f}s  test acc {acc:.2f}%')

    torch.save(model.state_dict(), save_path)
    return save_path