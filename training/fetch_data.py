"""Pre-fetch all DS1/DS2 MIT-BIH records into training/data_cache/ as npz."""
import json
import os

import numpy as np
import wfdb

DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
       213, 214, 219, 221, 222, 228, 231, 232, 233, 234]

CACHE = os.path.join(os.path.dirname(__file__), "data_cache")
os.makedirs(CACHE, exist_ok=True)

for rec in DS1 + DS2:
    out = os.path.join(CACHE, f"{rec}.npz")
    if os.path.exists(out):
        print(f"{rec}: cached")
        continue
    record = wfdb.rdrecord(str(rec), pn_dir="mitdb")
    ann = wfdb.rdann(str(rec), "atr", pn_dir="mitdb")
    sig_names = [s.upper() for s in record.sig_name]
    ch = sig_names.index("MLII") if "MLII" in sig_names else 0
    np.savez_compressed(
        out,
        signal=record.p_signal[:, ch].astype(np.float32),
        ann_sample=np.asarray(ann.sample, dtype=np.int64),
        ann_symbol=np.asarray(ann.symbol, dtype="U4"),
        fs=np.int64(record.fs),
        lead=np.str_(record.sig_name[ch]),
    )
    print(f"{rec}: fetched lead={record.sig_name[ch]} n={len(record.p_signal)}")

meta = {"ds1": DS1, "ds2": DS2, "cached": sorted(int(f.split(".")[0]) for f in os.listdir(CACHE) if f.endswith(".npz"))}
print(json.dumps({"done": True, "n_cached": len(meta["cached"])}))
