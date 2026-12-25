"""Train the quick test's networks. Usage: 02_train_quicktest.py 0,1,2 threads [fixed|coin|shuffled]
See move_orders in pokerface/encode.py for what the last word means."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from pokerface.imitate import exact_loss, network_odds, train_copy
from pokerface.labels import answer_key
from pokerface.tree import leduc

ROOT = Path(__file__).resolve().parents[1]
seeds = [int(s) for s in sys.argv[1].split(",")]
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
g = leduc(3)
key = answer_key(g, np.load(ROOT / "data/leduc3_sigma.npy"))
t = time.time()
order = sys.argv[3] if len(sys.argv) > 3 else "fixed"
net = train_copy(g, key, seeds, order=order)
folder = ROOT / {"fixed": "runs/quicktest", "coin": "runs/pilot_mixed", "shuffled": "runs/pilot_shuffled"}[order]
net.save(folder)
loss = exact_loss(g, key, network_odds(g, key, net))
for s, l in zip(seeds, loss):
    (folder / f"seed{s}.json").write_text(json.dumps({"seed": s, "exact_loss": float(l)}))
print(f"seeds {seeds}: exact loss {loss.round(4)} in {time.time() - t:.0f}s")
