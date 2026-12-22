"""Run from the repository root. MNIST downloads to data/."""
from pathlib import Path
import csv
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
SEED = 42
DIGITS = torch.tensor([3, 5, 8])


def save(name, columns, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)


def lamps():
    x = torch.zeros(3, 1, 12, 12)
    x[0, 0, 3, 2:5] = 1
    x[1, 0, 8, 7:10] = 1
    x[2, 0, 7:10, 8] = 1
    k = torch.zeros(2, 1, 3, 3)
    k[0, 0, 1, :] = 1
    k[1, 0, :, 1] = 1
    maps = F.conv2d(x, k)
    local = F.max_pool2d(maps, 2, 2)
    peaks = maps.amax((2, 3)).int().tolist()
    assert maps.shape == (3, 2, 10, 10) and local.shape == (3, 2, 5, 5)
    assert maps[0, 0, 2, 2:4].tolist() == [3, 2]
    assert local[0, 0, :2, :2].tolist() == [[0, 0], [2, 3]]
    assert peaks == [[3, 1], [3, 1], [1, 3]]
    save("lamps.csv", "lamp horizontal vertical prediction", [
        [tag, h, v, "horizontal" if h > v else "vertical"]
        for tag, (h,v) in zip("ABC", peaks)])
    fig, axes = plt.subplots(3, 3, figsize=(8, 8.7))
    for i, row in enumerate(axes):
        row[0].imshow(x[i,0], cmap="inferno", interpolation="nearest")
        row[0].set_title("ABC"[i] + "   /   12 x 12")
        for j, title in enumerate(["Horizontal", "Vertical"]):
            im = row[j+1].imshow(maps[i,j], vmin=0, vmax=3, cmap="viridis")
            row[j+1].set_title(f"{title}   max {peaks[i][j]}")
        for ax in row:
            ax.set(xticks=[], yticks=[])
    fig.subplots_adjust(left=.02, right=.88, top=.94, bottom=.08, hspace=.25)
    fig.colorbar(im, cax=fig.add_axes([.91,.3,.02,.4]), ticks=range(4))
    fig.text(.04,.025,"Position: response map 10 x 10   /   local max 5 x 5   /   global max: one score per channel")
    fig.savefig(OUT/"lamps.png", dpi=150)
    plt.close(fig)


def subset(ds, idx):
    y = ds.targets[idx]
    labels = torch.searchsorted(DIGITS, y)
    assert torch.equal(DIGITS[labels], y)
    return TensorDataset(ds.data[idx, None].float()/255, labels)


def picture(name, images, titles):
    fig, axes = plt.subplots(1, len(titles), figsize=(2.4*len(titles), 2.7))
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT/name, dpi=150)
    plt.close(fig)


@torch.no_grad()
def predict(model, dataset):
    model.eval()
    return torch.cat([model(x).argmax(1) for x, _ in DataLoader(dataset, batch_size=64)])


def train():
    from torchvision.datasets import MNIST
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    ds = MNIST("data", train=True, download=True)
    parts = []
    for d in DIGITS:
        idx = torch.where(ds.targets == d)[0]
        parts.append(idx[torch.randperm(len(idx), generator=gen)[:1200]])
    ids = torch.stack(parts)
    assert ids.unique().numel() == 3600
    training = subset(ds, ids[:, :1000].flatten())
    val = subset(ds, ids[:, 1000:].flatten())
    loader = DataLoader(training, batch_size=64, shuffle=True, generator=gen)
    model = nn.Sequential(nn.Conv2d(1,8,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Flatten(), nn.Linear(1568,3))
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    x, y = next(iter(loader))
    picture("batch.png", x[:6], [f"Digit {d}  /  class {c}" for d,c in zip(DIGITS[y[:6]],y[:6])])
    with torch.no_grad():
        for layer, shape in zip(model, [(8,28,28),(8,28,28),(8,14,14),(1568,),(3,)]):
            x = layer(x)
            assert x.shape == (64, *shape)
    def accuracy():
        return (predict(model, val) == val.tensors[1]).sum().item()/len(val)
    history = [[0, None, accuracy()]]
    before = model[0].weight[0,0].detach().clone()
    for epoch in range(1,6):
        model.train()
        total = 0
        for step, (x,y) in enumerate(loader):
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item()*len(y)
            if epoch == 1 and step == 0:
                after = model[0].weight[0,0].detach().clone()
                assert not torch.equal(before, after)
                save("kernel.csv", "row col before after",
                     ([i,j,before[i,j].item(),after[i,j].item()] for i in range(3) for j in range(3)))
        history.append([epoch, total/len(training), accuracy()])
    print(history)
    save("history.csv", "epoch train_loss val_accuracy", history)
    test = MNIST("data", train=False, download=True)
    ids = torch.where(torch.isin(test.targets, DIGITS))[0]
    data = subset(test, ids)
    pred = predict(model, data)
    truth = data.tensors[1]
    correct = (pred == truth).sum().item()
    assert len(ids) == 2876
    cm = torch.bincount(3*truth+pred, minlength=9).reshape(3,3)
    save("confusion.csv", "true_digit pred3 pred5 pred8", [[d,*row] for d,row in zip(DIGITS.tolist(),cm.tolist())])
    save("test.csv", "correct total accuracy", [[correct,len(ids),correct/len(ids)]])
    bad = torch.where((truth == 1) & (pred == 0))[0][0]
    good = torch.where((truth == 1) & (pred == 1))[0][0]
    pair = [good.item(), bad.item()]
    picture("error.png", data.tensors[0][pair],
            [f"#{ids[i]}   true 5 / predicted {DIGITS[pred[i]]}" for i in pair])
    print(correct, len(ids), "error id", ids[bad].item())


if __name__ == "__main__":
    lamps()
    train()
