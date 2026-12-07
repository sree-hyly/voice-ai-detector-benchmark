"""Hard set 3: work out which recordings share a person. Writes data/clips_c/speakers.csv.

Callers: the dataset's published speaker_id. FLEURS readers: no IDs are published, so recordings are
grouped by voice similarity (microsoft/wavlm-base-plus-sv) at 0.85. That is an estimate, deliberately
coarse: it merges some different people, which is safer than splitting one person across folds.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoFeatureExtractor, WavLMForXVector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vad_bench.audio import load_audio  # noqa: E402
from vad_bench.speakers import group_voices  # noqa: E402

REPO, MODEL = "apptek-com/apptek_callcenter_dialogues", "microsoft/wavlm-base-plus-sv"


def published_ids(stems):
    out = {}
    for accent in sorted(p.name for p in (ROOT / "data/downloads/apptek/test").iterdir() if p.is_dir()):
        f = hf_hub_download(REPO, f"test/{accent}/metadata.jsonl", repo_type="dataset",
                            local_dir=ROOT / "data/downloads/apptek")
        for line in open(f):
            r = json.loads(line)
            out[Path(r["file_name"]).stem] = r["speaker_id"]
    return [out[s] for s in stems]


base = pd.read_csv(ROOT / "data/clips_c/base_manifest.csv")
callers = base[base.kind == "apptek"]
set2 = pd.read_csv(ROOT / "data/clips_b/manifest.csv")
set2 = set2[set2.group == "human_call"]
in_set2 = set(published_ids(set2.file.map(lambda f: Path(f).stem)))
a = pd.DataFrame({"voice_id": callers.voice_id.values,
                  "speaker": published_ids(callers.file.map(lambda f: Path(f).stem))})
a["also_in_set2"] = a.speaker.isin(in_set2)

orig = pd.read_csv(ROOT / "data/clips_c/manifest_orig.csv")
orig = orig[orig.channel == "as recorded"]
fe, net = AutoFeatureExtractor.from_pretrained(MODEL), WavLMForXVector.from_pretrained(MODEL).eval()
emb = []
for f in orig.file:
    with torch.no_grad():
        e = net(**fe(load_audio(ROOT / f, 16000), sampling_rate=16000, return_tensors="pt")).embeddings[0]
    emb.append(torch.nn.functional.normalize(e, dim=0).numpy())
g = group_voices(np.stack(emb), min_similarity=0.85)
r = pd.DataFrame({"voice_id": orig.voice_id.values, "speaker": [f"reader_group_{i}" for i in g], "also_in_set2": False})
out = pd.concat([a, r])
out.to_csv(ROOT / "data/clips_c/speakers.csv", index=False)
print(f"callers: {len(a)} recordings, {a.speaker.nunique()} people ({a[a.also_in_set2].speaker.nunique()} also in set 2)")
print(f"readers: {len(r)} recordings, {r.speaker.nunique()} voice groups")
