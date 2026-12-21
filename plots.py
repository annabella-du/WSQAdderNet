import csv
import torch
import matplotlib
matplotlib.use('Agg')  # no display needed on the GPU machine
import matplotlib.pyplot as plt

NAMES = {'cnn': 'CNN', 'addernet': 'AdderNet', 'wsq': 'WSQ-AdderNet'}


def layer_stats(model, loader):
    """Weights and input activations of the first adder layer in the first two stages."""
    model.eval()
    layers = [model.layer1[0].conv1, model.layer2[0].conv1]
    acts = []
    hooks = [l.register_forward_pre_hook(lambda m, args: acts.append(args[0].detach().flatten().cpu()))
             for l in layers]
    images, _ = next(iter(loader))
    with torch.no_grad():
        model(images.cuda())
    for h in hooks:
        h.remove()
    weights = [l.standardized_weight().detach().flatten().cpu() for l in layers]
    return weights, acts


def plot_distributions(models, loader, path):
    """models: dict like {'addernet': model, 'wsq': model}. One row per model."""
    fig, axes = plt.subplots(len(models), 4, figsize=(16, 3.5 * len(models)))
    for row, (model_type, model) in zip(axes, models.items()):
        weights, acts = layer_stats(model, loader)
        for i, stage in enumerate(('first stage', 'second stage')):
            row[2 * i].hist(weights[i], bins=100)
            row[2 * i].set_title(f'{NAMES[model_type]}: {stage} weights')
            row[2 * i + 1].hist(acts[i], bins=100)
            row[2 * i + 1].set_title(f'{NAMES[model_type]}: {stage} input activations')
            row[2 * i + 1].set_xlabel(f'σw/σa = {weights[i].std() / acts[i].std():.2f}')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_accuracy(csv_path, path):
    """Reads rows of (model, bits, acc) and draws one line per model."""
    results = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            results.setdefault(row['model'], []).append((int(row['bits']), float(row['acc'])))
    plt.figure()
    for model_type, points in results.items():
        plt.plot(*zip(*sorted(points)), marker='o', label=NAMES[model_type])
    plt.xlabel('Weight bitwidth')
    plt.ylabel('Top-1 accuracy (%)')
    plt.title('Post-training quantization accuracy vs. weight bitwidth')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()