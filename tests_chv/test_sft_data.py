import json

import pandas as pd

from chv.scripts.build_sft_data import annotate, export
from chv.search_episode import Episode, Question, Turn


def _ep(i, reward):
    q = Question(f"nq-{i}", f"Who founded Acme Corp {i}?", {"target": [f"Jane Doe{i}"]}, "nq")
    return Episode(q=q, turns=[Turn("p", "<answer>x</answer>", "<answer>x</answer>", True)], done=True, reward=reward)


def test_annotate_filters_and_exports(tmp_path):
    eps = [_ep(i, float(i % 2)) for i in range(6)]
    replies = {0: '{"episode_skill": "Search the organisation, then its founder."}',
               1: '{"episode_skill": "The answer is Jane Doe1."}',  # copies the answer -> dropped
               2: "garbage",  # parse failure -> dropped
               3: '{"episode_skill": "Verify the founder in the retrieved text."}',
               4: '{"episode_skill": "Search the full name first."}',
               5: '{"episode_skill": "Answer only after checking dates."}'}

    def fake(prompt):
        i = int(prompt.split("Acme Corp ")[1].split("?")[0])
        return replies[i]

    stats = export(annotate(eps, fake, workers=2), tmp_path, val_ratio=0.25, seed=0)
    assert stats == {"episodes": 6, "kept": 4, "train": 3, "val": 1, "parse_fail": 1, "copied": 1, "success_rate": 0.5}
    tr = pd.read_parquet(tmp_path / "sft_episode_skill_train.parquet")
    assert set(tr.columns) >= {"prompt", "response"}
    assert all("episode_skill" in json.loads(r) for r in tr.response)
