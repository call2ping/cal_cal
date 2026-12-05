"""Train a classifier head on the extracted backbone features, then export
backbone + head as one ONNX model for the browser, plus foods.json.

Usage: python train.py
"""
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper, TensorProto

from backbone import IMG_SIZE, MEAN, STD, load_backbone
from food_info import FOOD101, MERGE, THFOOD

HERE = Path(__file__).parent
WEB = HERE.parent / "model"
torch.manual_seed(0)

# ---------- unified label space ----------
names = json.load(open(HERE / "label_names.json"))
classes = list(THFOOD) + [k for k in FOOD101 if k not in MERGE]
idx = {c: i for i, c in enumerate(classes)}
remap = {
    "thfood": np.array([idx[n] for n in names["thfood"]]),
    "food101": np.array([idx[MERGE.get(n, n)] for n in names["food101"]]),
}


def load(ds, pattern):
    xs, ys = [], []
    for f in sorted((HERE / "features" / ds).glob(pattern)):
        d = np.load(f)
        xs.append(d["x"].astype(np.float32))
        ys.append(remap[ds][d["y"].astype(np.int64)])
    return xs, ys


def split():
    xs_tr, ys_tr = load("thfood", "train-*")
    a, b = load("food101", "train-*"); xs_tr += a; ys_tr += b
    xs_va, ys_va = load("thfood", "val-*")
    xs_te, ys_te = load("thfood", "test-*")
    # Food-101 validation shard: half for val, half for test
    a, b = load("food101", "validation-*")
    if a:
        x, y = np.concatenate(a), np.concatenate(b)
        perm = np.random.default_rng(0).permutation(len(y))
        h = len(y) // 2
        xs_va.append(x[perm[:h]]); ys_va.append(y[perm[:h]])
        xs_te.append(x[perm[h:]]); ys_te.append(y[perm[h:]])
    cat = lambda l: np.concatenate(l) if l else np.zeros((0,))
    return (cat(xs_tr), cat(ys_tr)), (cat(xs_va), cat(ys_va)), (cat(xs_te), cat(ys_te))


def accuracy(head, x, y, k=1):
    with torch.no_grad():
        top = head(torch.from_numpy(x)).topk(k, 1).indices.numpy()
    return float((top == y[:, None]).any(1).mean())


def main():
    (xtr, ytr), (xva, yva), (xte, yte) = split()
    print(f"classes={len(classes)} train={len(ytr)} val={len(yva)} test={len(yte)}")
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    norm = lambda x: ((x - mu) / sd).astype(np.float32)
    xtr, xva, xte = norm(xtr), norm(xva), norm(xte)

    head = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(xtr.shape[1], len(classes)))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.05)
    epochs, bs = 40, 256
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * (len(ytr) // bs + 1))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    X, Y = torch.from_numpy(xtr), torch.from_numpy(ytr)
    best, best_state = 0, None
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(Y))
        for i in range(0, len(Y), bs):
            b = perm[i:i + bs]
            # feature-space noise as light augmentation
            xb = X[b] + 0.1 * torch.randn_like(X[b])
            loss = loss_fn(head(xb), Y[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        head.eval()
        va = accuracy(head, xva, yva)
        if va > best:
            best, best_state = va, {k: v.clone() for k, v in head.state_dict().items()}
        if ep % 5 == 4 or ep == epochs - 1:
            print(f"epoch {ep + 1}: loss {loss.item():.3f} val top1 {va:.3f}")
    head.load_state_dict(best_state); head.eval()

    th_mask = yte < len(THFOOD)
    report = {
        "val_top1": best,
        "test_top1": accuracy(head, xte, yte),
        "test_top3": accuracy(head, xte, yte, 3),
        "test_top1_thai": accuracy(head, xte[th_mask], yte[th_mask]),
        "test_top1_food101": accuracy(head, xte[~th_mask], yte[~th_mask]) if (~th_mask).any() else None,
    }
    print(json.dumps(report, indent=1))
    export(head[1], mu, sd, report)


class Full(torch.nn.Module):
    """Input: 1x3xHxW RGB in [0,1]. Output: class probabilities."""

    def __init__(self, backbone, linear, mu, sd):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        # fold feature standardisation into the linear layer
        w = linear.weight.data / torch.from_numpy(sd)[None]
        b = linear.bias.data - (w * torch.from_numpy(mu)[None]).sum(1)
        self.fc = torch.nn.Linear(w.shape[1], w.shape[0])
        self.fc.weight.data, self.fc.bias.data = w, b

    def forward(self, x):
        x = (x - self.mean) / self.std
        return torch.softmax(self.fc(self.backbone(x)), 1)


def to_fp16_weights(path):
    """Store large float32 weights as float16 (+ Cast back to float32) to halve the file size."""
    m = onnx.load(path)
    g = m.graph
    new_inits, casts = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if init.data_type == TensorProto.FLOAT and arr.size >= 1024:
            name16 = init.name + "_fp16"
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name16))
            casts.append(helper.make_node("Cast", [name16], [init.name], to=TensorProto.FLOAT))
        else:
            new_inits.append(init)
    del g.initializer[:]
    g.initializer.extend(new_inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, path)


def export(linear, mu, sd, report):
    WEB.mkdir(exist_ok=True)
    full = Full(load_backbone(), linear, mu, sd).eval()
    x = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
    path = str(WEB / "food.onnx")
    torch.onnx.export(full, x, path, dynamo=False, opset_version=17, input_names=["image"], output_names=["probs"])
    to_fp16_weights(path)

    foods = []
    for c in classes:
        th, en, serving, g, kcal, p, carb, fat = THFOOD.get(c) or FOOD101[c]
        foods.append({"id": c, "th": th, "en": en, "serving": serving, "grams": g,
                      "kcal": kcal, "protein": p, "carbs": carb, "fat": fat})
    json.dump({"input_size": IMG_SIZE, "resize": 320, "classes": foods, "metrics": report},
              open(WEB / "foods.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("exported", path, round(Path(path).stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
