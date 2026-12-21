import argparse
import csv
import os
import torch
from adder import adder2d
from plots import plot_accuracy, plot_distributions
from quantization import quantize_model, set_bits
from resnet20 import resnet20
from train_cifar10 import train
from utils import evaluate, get_loaders, load_checkpoint

MODEL_TYPES = ('cnn', 'addernet', 'wsq')
BITS = [3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 32]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--dir', default='runs/full')
    args = parser.parse_args()
    os.makedirs(args.dir, exist_ok=True)

    train_loader, test_loader = get_loaders()
    test_images = next(iter(test_loader))[0].cuda()
    models = {}

    with open(f'{args.dir}/sweep.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'bits', 'acc'])

        for model_type in MODEL_TYPES:
            path = f'{args.dir}/{model_type}.pth'
            if not os.path.exists(path):
                train(model_type, args.epochs, train_loader, test_loader, path)

            model = load_checkpoint(resnet20(model_type=model_type).cuda(), path).eval()
            models[model_type] = model

            adders = [m for m in model.modules() if isinstance(m, adder2d)]
            print(f'{model_type}: {len(adders)} adder layers, use_wsq = {sorted({m.use_wsq for m in adders})}')

            q_model = quantize_model(model, model_type, calib_loader=train_loader)
            set_bits(q_model, 32)
            with torch.no_grad():
                diff = (model(test_images) - q_model(test_images)).abs().max().item()
            print(f'{model_type}: max logit difference at 32 bits = {diff:.2e}')

            for bits in BITS:
                set_bits(q_model, bits)
                acc = evaluate(q_model, test_loader)
                print(f'{model_type}: {bits} bits -> {acc:.2f}%')
                writer.writerow([model_type, bits, acc])
                f.flush()

    plot_distributions({'addernet': models['addernet'], 'wsq': models['wsq']}, test_loader,
                       f'{args.dir}/weight_activation_distributions.png')
    plot_accuracy(f'{args.dir}/sweep.csv', f'{args.dir}/accuracy_vs_bitwidth.png')


if __name__ == '__main__':
    main()