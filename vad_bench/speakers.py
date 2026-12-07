"""Who is speaking: so one person never sits on both the tuning and the grading side."""
from __future__ import annotations

import numpy as np
import pandas as pd


def group_voices(embeddings: np.ndarray, min_similarity: float) -> np.ndarray:
    """Group recordings whose voices sound alike. Lower min_similarity = coarser, safer groups."""
    from sklearn.cluster import AgglomerativeClustering

    dist = np.clip(1 - embeddings @ embeddings.T, 0, None)
    return AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                   distance_threshold=1 - min_similarity).fit_predict(dist)


def apply_speakers(d: pd.DataFrame, speakers: pd.DataFrame) -> pd.DataFrame:
    """Replace per-recording voice_id with the person (columns of `speakers`: voice_id, speaker)."""
    person = d.voice_id.map(speakers.drop_duplicates("voice_id").set_index("voice_id").speaker)
    if person.isna().any():
        raise ValueError(f"no speaker known for {sorted(set(d.voice_id[person.isna()]))[:3]}")
    return d.assign(voice_id=person)
