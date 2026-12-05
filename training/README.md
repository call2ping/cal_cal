# Training the food model

Runs on CPU (no GPU needed). Approach: frozen EfficientNet-B3 (ImageNet) features + a trained
linear classifier, exported as one ONNX file for the browser.

```bash
python -m venv --system-site-packages .venv      # needs torch, torchvision, pyarrow, onnx
curl -L -o models/efficientnet_b3.pth https://download.pytorch.org/models/efficientnet_b3_rwightman-b3899882.pth
./download.sh                                     # THFOOD-50 + 3/8 of Food-101 train + 1/3 of Food-101 val (~5 GB)
python pipeline.py                                # extract features per shard, then train.py
```

| file | what it does |
|---|---|
| `download.sh` | downloads the parquet shards from Hugging Face |
| `backbone.py` | EfficientNet-B3 without its ImageNet classifier (1536-d features) |
| `extract.py` | images → features (`features/<dataset>/<shard>.npz`) |
| `train.py` | trains the classifier, prints val/test accuracy, writes `../model/food.onnx` + `../model/foods.json` |
| `food_info.py` | Thai/English names and calories/macros per serving for each class |
| `label_names.json` | class names of the two datasets, in label order |
| `shard_sizes.json` | expected shard sizes, so `pipeline.py` knows when a download is complete |
