"""Wait for each downloaded shard to be complete, extract its features, then train + export."""
import json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).parent
sizes = json.load(open(HERE / "shard_sizes.json"))
wanted = sorted(str(p.relative_to(HERE / "data")).replace("\\", "/") for p in (HERE / "data").glob("*/*.parquet"))
py = sys.executable
pending = list(wanted)
while pending:
    for rel in list(pending):
        p = HERE / "data" / rel
        if p.stat().st_size == sizes[rel]:
            print("extract", rel, flush=True)
            subprocess.run([py, str(HERE / "extract.py"), str(p)], check=True)
            pending.remove(rel)
            break
    else:
        time.sleep(30)
print("all features ready; training", flush=True)
subprocess.run([py, str(HERE / "train.py")], check=True)
