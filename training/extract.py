"""Run every image in the downloaded parquet shards through the frozen backbone
and save the 1536-d features + labels to features/<dataset>/<shard>.npz.

Usage: python extract.py data/thfood/<shard>.parquet ...
"""
import io
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torchvision import transforms as T

from backbone import IMG_SIZE, MEAN, STD, load_backbone

HERE = Path(__file__).parent
BATCH = 32

tf = T.Compose([
    T.Resize(320, interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop(IMG_SIZE),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])


def decode(cell):
    img = Image.open(io.BytesIO(cell["bytes"]))
    img.draft("RGB", (640, 640))  # fast JPEG downscale on decode
    return tf(img.convert("RGB"))


def main(shards):
    torch.set_num_threads(6)
    model = load_backbone()
    for shard in map(Path, shards):
            ds = shard.parent.name
            out_dir = HERE / "features" / ds
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / (shard.stem + ".npz")
            if out.exists():
                continue
            pf = pq.ParquetFile(shard)
            feats, labels, t0, n = [], [], time.time(), 0
            for rb in pf.iter_batches(batch_size=BATCH, columns=["image", "label"]):
                imgs, labs = [], []
                for cell, lab in zip(rb.column("image").to_pylist(), rb.column("label").to_pylist()):
                    try:
                        imgs.append(decode(cell))
                        labs.append(lab)
                    except Exception as e:  # skip unreadable images
                        print("skip:", e)
                if not imgs:
                    continue
                with torch.no_grad():
                    feats.append(model(torch.stack(imgs)).numpy().astype(np.float16))
                labels.extend(labs)
                n += len(imgs)
                if n % (BATCH * 20) == 0:
                    print(f"{ds}/{shard.stem}: {n}/{pf.metadata.num_rows} ({n / (time.time() - t0):.1f} img/s)", flush=True)
            np.savez(out, x=np.concatenate(feats), y=np.array(labels, dtype=np.int16))
            print(f"saved {out.name}: {n} images in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
