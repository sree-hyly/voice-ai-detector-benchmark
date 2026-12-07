import numpy as np
import pandas as pd
import pytest

from vad_bench.combo import cv_predictions
from vad_bench.speakers import apply_speakers, group_voices


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_near_identical_voices_are_grouped_and_distinct_ones_are_not():
    E = np.stack([unit([1, 0, 0]), unit([1, 0.05, 0]), unit([0, 1, 0]), unit([0, 1, 0.05])])
    g = group_voices(E, min_similarity=0.85)
    assert g[0] == g[1] and g[2] == g[3] and g[0] != g[2]


def test_lower_similarity_merges_more_which_is_the_safe_direction():
    E = np.stack([unit([1, 0]), unit([1, 0.8]), unit([0, 1])])
    assert len(set(group_voices(E, 0.6))) < len(set(group_voices(E, 0.99)))


def test_apply_speakers_replaces_recording_ids_with_people():
    d = pd.DataFrame({"voice_id": ["call1", "call2", "call3"], "x": [1, 2, 3]})
    m = pd.DataFrame({"voice_id": ["call1", "call2", "call3"], "speaker": ["ann", "ann", "bob"]})
    out = apply_speakers(d, m)
    assert list(out.voice_id) == ["ann", "ann", "bob"]
    assert list(d.voice_id) == ["call1", "call2", "call3"]  # input untouched


def test_apply_speakers_refuses_unknown_recordings():
    d = pd.DataFrame({"voice_id": ["call1", "mystery"]})
    with pytest.raises(ValueError, match="mystery"):
        apply_speakers(d, pd.DataFrame({"voice_id": ["call1"], "speaker": ["ann"]}))


def test_two_calls_by_one_person_stay_in_one_fold():
    n = 40
    d = pd.DataFrame({"voice_id": [f"call{i // 2}" for i in range(n)], "is_ai": [0, 1] * (n // 2),
                      "pella": np.tile([-5.0, 5.0], n // 2), "veri": np.tile([-4.0, 4.0], n // 2)})
    m = pd.DataFrame({"voice_id": [f"call{i}" for i in range(20)], "speaker": [f"p{i // 2}" for i in range(20)]})
    out = cv_predictions(apply_speakers(d, m), "average", k=5)
    assert out.voice_id.nunique() == 10
    assert (out.groupby("voice_id").fold.nunique() == 1).all()
