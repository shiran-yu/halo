"""Tests for Glimmer-CI replay prompt extraction and pinned dataset revision."""

import json

from glimmer_ci import replay_prompts


def test_first_user_prompts_filters_and_stops_at_limit():
    consumed = []

    def row_stream():
        samples = [
            {"prompt_id": "p0", "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "  First turn.  "}]},
            {"prompt_id": "p1", "messages": [{"role": "user", "content": "   "}]},
            {"prompt_id": "p2", "messages": [{"role": "assistant", "content": "no user"}]},
            {"prompt_id": "p3", "messages": [{"role": "user", "content": "x" * 21}]},
            {"prompt_id": "p4", "messages": [{"role": "user", "content": "x" * 20}, {"role": "user", "content": "later"}]},
            {"prompt_id": "p5", "messages": [{"role": "user", "content": "Should not be reached"}]},
        ]
        for sample in samples:
            consumed.append(sample["prompt_id"])
            yield sample

    prompts = replay_prompts.first_user_prompts(row_stream(), limit=2, max_chars=20)
    assert prompts == [
        {"id": "ultrachat-p0", "prompt": "First turn."},
        {"id": "ultrachat-p4", "prompt": "x" * 20},
    ]
    assert consumed == ["p0", "p1", "p2", "p3", "p4"]


def test_main_passes_pinned_revision_by_default(tmp_path, monkeypatch, capsys):
    assert replay_prompts.REVISION == "8049631c405ae6576f93f445c6b8166f76f5505a"

    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return [
            {"prompt_id": "a1", "messages": [{"role": "user", "content": "Explain café au lait."}]},
            {"prompt_id": "a2", "messages": [{"role": "user", "content": "Summarize photosynthesis."}]},
            {"prompt_id": "a3", "messages": [{"role": "user", "content": "Extra row beyond limit."}]},
        ]

    monkeypatch.setattr(replay_prompts, "load_dataset", fake_load_dataset)

    out_path = tmp_path / "prompts.jsonl"
    replay_prompts.main(["--out", str(out_path), "--limit", "2", "--max-chars", "100"])
    stdout = capsys.readouterr().out

    assert calls == [
        (
            (replay_prompts.DATASET,),
            {"revision": replay_prompts.REVISION, "split": replay_prompts.SPLIT, "streaming": True},
        )
    ]
    raw_lines = out_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in raw_lines] == [
        {"id": "ultrachat-a1", "prompt": "Explain café au lait."},
        {"id": "ultrachat-a2", "prompt": "Summarize photosynthesis."},
    ]
    assert "café" in raw_lines[0]
    assert len(stdout.strip().splitlines()) == 1
    assert replay_prompts.REVISION in stdout
    assert str(out_path) in stdout


def test_main_revision_override_reaches_load_dataset_and_summary(tmp_path, monkeypatch, capsys):
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return [{"prompt_id": "b1", "messages": [{"role": "user", "content": "Hello."}]}]

    monkeypatch.setattr(replay_prompts, "load_dataset", fake_load_dataset)

    out_path = tmp_path / "prompts_override.jsonl"
    custom_rev = "11223344556677889900aabbccddeeff00112233"
    replay_prompts.main(["--out", str(out_path), "--revision", custom_rev])
    stdout = capsys.readouterr().out

    assert calls == [
        (
            (replay_prompts.DATASET,),
            {"revision": custom_rev, "split": replay_prompts.SPLIT, "streaming": True},
        )
    ]
    assert custom_rev in stdout
    assert replay_prompts.REVISION not in stdout
