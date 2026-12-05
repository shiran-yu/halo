from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

DRIVER = Path(__file__).resolve().parents[1] / "train_ministral3_8b.sh"

_TRAIN_STUB = textwrap.dedent(
    """\
    import argparse, json, os, pathlib, sys

    with open(os.environ["CALL_LOG"], "a", encoding="utf-8") as f:
        f.write(json.dumps(sys.argv) + "\\n")

    p = argparse.ArgumentParser()
    p.add_argument("recipe")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_name_or_path", default=None)
    p.add_argument("--resume_from_checkpoint", default=None)
    args = p.parse_args()

    out = pathlib.Path(args.output_dir)
    if args.resume_from_checkpoint != "true" and out.exists() and any(out.iterdir()):
        sys.exit("Halo refuses non-empty output_dir without resume_from_checkpoint")

    ck = out / "checkpoint-10"
    ck.mkdir(parents=True, exist_ok=True)
    (ck / "trainer_state.json").write_text(
        json.dumps({"global_step": 10, "max_steps": 10}), encoding="utf-8"
    )
    """
)

_MERGE_STUB = textwrap.dedent(
    """\
    import argparse, json, os, pathlib, sys

    with open(os.environ["CALL_LOG"], "a", encoding="utf-8") as f:
        f.write(json.dumps(sys.argv) + "\\n")

    p = argparse.ArgumentParser()
    p.add_argument("--adapter_dir", required=True)
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    adapter = pathlib.Path(args.adapter_dir)
    if not (adapter / "trainer_state.json").is_file():
        sys.exit(f"missing trainer_state.json in {adapter}")

    out = pathlib.Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(
        json.dumps({"merged_from": str(adapter)}), encoding="utf-8"
    )
    if os.environ.get("FAIL_AFTER_CONFIG") == "1":
        sys.exit("simulated crash during merge after writing config.json")
    """
)


def _sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


@dataclass
class DriverEnv:
    checkout: Path
    out_dir: Path
    bin_dir: Path
    sft_recipe: Path
    dpo_recipe: Path
    grpo_recipe: Path
    dpo2_recipe: Path
    grpo2_recipe: Path
    call_log: Path

    def run(
        self, stages: str | None = None, *, extra_env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        cmd = ["bash", str(DRIVER), str(self.out_dir)]
        if stages is not None:
            cmd.append(stages)
        env = {
            **os.environ,
            "PATH": f"{self.bin_dir}:{os.environ.get('PATH', '')}",
            "SFT_RECIPE": str(self.sft_recipe),
            "DPO_RECIPE": str(self.dpo_recipe),
            "GRPO_RECIPE": str(self.grpo_recipe),
            "DPO2_RECIPE": str(self.dpo2_recipe),
            "GRPO2_RECIPE": str(self.grpo2_recipe),
            "CALL_LOG": str(self.call_log),
            **(extra_env or {}),
        }
        return subprocess.run(
            cmd, cwd=self.checkout, env=env, text=True, capture_output=True
        )

    def calls(self) -> list[list[str]]:
        if not self.call_log.exists():
            return []
        return [
            json.loads(line)
            for line in self.call_log.read_text(encoding="utf-8").splitlines()
            if line
        ]

    def clear_calls(self) -> None:
        self.call_log.unlink(missing_ok=True)


@pytest.fixture
def driver_env(tmp_path: Path) -> DriverEnv:
    checkout = tmp_path / "checkout"
    for rel in (
        "scripts/training/sft.py",
        "scripts/training/preference/dpo.py",
        "scripts/training/grpo/offline.py",
    ):
        target = checkout / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_TRAIN_STUB, encoding="utf-8")

    merge_target = checkout / "scripts/after_training/merge_peft_adapters.py"
    merge_target.parent.mkdir(parents=True, exist_ok=True)
    merge_target.write_text(_MERGE_STUB, encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python").symlink_to(sys.executable)

    recipes = tmp_path / "recipes"
    recipes.mkdir()
    sft_recipe = recipes / "sft.yaml"
    dpo_recipe = recipes / "dpo.yaml"
    grpo_recipe = recipes / "grpo.yaml"
    dpo2_recipe = recipes / "dpo2.yaml"
    grpo2_recipe = recipes / "grpo2.yaml"
    sft_recipe.write_text("stage: sft\nmax_steps: 10\n", encoding="utf-8")
    dpo_recipe.write_text("stage: dpo\nmax_steps: 10\n", encoding="utf-8")
    grpo_recipe.write_text("stage: grpo\nmax_steps: 10\n", encoding="utf-8")
    dpo2_recipe.write_text("stage: dpo2\nmax_steps: 10\n", encoding="utf-8")
    grpo2_recipe.write_text("stage: grpo2\nmax_steps: 10\n", encoding="utf-8")

    return DriverEnv(
        checkout=checkout,
        out_dir=tmp_path / "out",
        bin_dir=bin_dir,
        sft_recipe=sft_recipe,
        dpo_recipe=dpo_recipe,
        grpo_recipe=grpo_recipe,
        dpo2_recipe=dpo2_recipe,
        grpo2_recipe=grpo2_recipe,
        call_log=tmp_path / "calls.jsonl",
    )


def test_fresh_sft_dpo_trains_both_and_rerun_skips_both(driver_env: DriverEnv) -> None:
    res = driver_env.run("sft,dpo")
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().splitlines()[-1] == f"final model: {driver_env.out_dir}/dpo-merged"
    assert driver_env.calls() == [
        [
            "scripts/training/sft.py",
            str(driver_env.sft_recipe),
            f"--output_dir={driver_env.out_dir}/sft",
        ],
        [
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            f"{driver_env.out_dir}/sft/checkpoint-10",
            "--output_dir",
            f"{driver_env.out_dir}/sft-merged.tmp",
        ],
        [
            "scripts/training/preference/dpo.py",
            str(driver_env.dpo_recipe),
            f"--output_dir={driver_env.out_dir}/dpo",
            f"--model_name_or_path={driver_env.out_dir}/sft-merged",
        ],
        [
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            f"{driver_env.out_dir}/dpo/checkpoint-10",
            "--output_dir",
            f"{driver_env.out_dir}/dpo-merged.tmp",
        ],
    ]
    assert (driver_env.out_dir / "sft-merged" / "config.json").is_file()
    assert (driver_env.out_dir / "dpo-merged" / "config.json").is_file()
    assert not (driver_env.out_dir / "sft-merged.tmp").exists()
    assert not (driver_env.out_dir / "dpo-merged.tmp").exists()
    assert (driver_env.out_dir / "sft.stamp").read_text(encoding="utf-8").strip() == (
        f"parent=base recipe={_sha16(driver_env.sft_recipe)}"
    )
    assert (driver_env.out_dir / "dpo.stamp").read_text(encoding="utf-8").strip() == (
        f"parent={driver_env.out_dir}/sft-merged recipe={_sha16(driver_env.dpo_recipe)}"
    )
    assert not list((driver_env.out_dir / "sft").glob("*.stamp"))
    assert not list((driver_env.out_dir / "dpo").glob("*.stamp"))

    driver_env.clear_calls()
    rerun = driver_env.run("sft,dpo")
    assert rerun.returncode == 0, rerun.stderr
    assert rerun.stdout.strip().splitlines()[-1] == f"final model: {driver_env.out_dir}/dpo-merged"
    assert driver_env.calls() == []


def test_sft_grpo_then_sft_dpo_grpo_exits_4(driver_env: DriverEnv) -> None:
    first = driver_env.run("sft,grpo")
    assert first.returncode == 0, first.stderr

    driver_env.clear_calls()
    second = driver_env.run("sft,dpo,grpo")
    assert second.returncode == 4
    assert "trained from a different parent or recipe; use a new out_dir (tag)" in second.stderr
    called_scripts = [argv[0] for argv in driver_env.calls()]
    assert "scripts/training/sft.py" not in called_scripts
    assert "scripts/training/preference/dpo.py" in called_scripts
    assert "scripts/training/grpo/offline.py" not in called_scripts


def test_changed_recipe_or_missing_stamp_exits_4(driver_env: DriverEnv) -> None:
    assert driver_env.run("sft,dpo").returncode == 0

    driver_env.dpo_recipe.write_text("stage: dpo\nmax_steps: 20\n", encoding="utf-8")
    driver_env.clear_calls()
    changed = driver_env.run("sft,dpo")
    assert changed.returncode == 4
    assert "trained from a different parent or recipe; use a new out_dir (tag)" in changed.stderr
    assert driver_env.calls() == []

    (driver_env.out_dir / "sft.stamp").unlink()
    missing = driver_env.run("sft")
    assert missing.returncode == 4
    assert "trained from a different parent or recipe; use a new out_dir (tag)" in missing.stderr
    assert driver_env.calls() == []


def test_checkpoint_with_matching_stamp_resumes(driver_env: DriverEnv) -> None:
    sft_ck = driver_env.out_dir / "sft" / "checkpoint-5"
    sft_ck.mkdir(parents=True)
    (sft_ck / "trainer_state.json").write_text(
        json.dumps({"global_step": 5, "max_steps": 10}), encoding="utf-8"
    )
    (driver_env.out_dir / "sft.stamp").write_text(
        f"parent=base recipe={_sha16(driver_env.sft_recipe)}\n", encoding="utf-8"
    )

    dpo_ck = driver_env.out_dir / "dpo" / "checkpoint-4"
    dpo_ck.mkdir(parents=True)
    (dpo_ck / "trainer_state.json").write_text(
        json.dumps({"global_step": 4, "max_steps": 10}), encoding="utf-8"
    )
    (driver_env.out_dir / "dpo.stamp").write_text(
        f"parent={driver_env.out_dir}/sft-merged recipe={_sha16(driver_env.dpo_recipe)}\n",
        encoding="utf-8",
    )

    res = driver_env.run("sft,dpo")
    assert res.returncode == 0, res.stderr
    assert driver_env.calls() == [
        [
            "scripts/training/sft.py",
            str(driver_env.sft_recipe),
            f"--output_dir={driver_env.out_dir}/sft",
            "--resume_from_checkpoint=true",
        ],
        [
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            f"{driver_env.out_dir}/sft/checkpoint-10",
            "--output_dir",
            f"{driver_env.out_dir}/sft-merged.tmp",
        ],
        [
            "scripts/training/preference/dpo.py",
            str(driver_env.dpo_recipe),
            f"--output_dir={driver_env.out_dir}/dpo",
            f"--model_name_or_path={driver_env.out_dir}/sft-merged",
            "--resume_from_checkpoint=true",
        ],
        [
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            f"{driver_env.out_dir}/dpo/checkpoint-10",
            "--output_dir",
            f"{driver_env.out_dir}/dpo-merged.tmp",
        ],
    ]
    assert (driver_env.out_dir / "sft-merged" / "config.json").is_file()
    assert (driver_env.out_dir / "dpo-merged" / "config.json").is_file()


def test_checkpoint_with_missing_or_mismatched_stamp_exits_4(driver_env: DriverEnv) -> None:
    sft_ck = driver_env.out_dir / "sft" / "checkpoint-5"
    sft_ck.mkdir(parents=True)
    (sft_ck / "trainer_state.json").write_text(
        json.dumps({"global_step": 5, "max_steps": 10}), encoding="utf-8"
    )

    missing = driver_env.run("sft")
    assert missing.returncode == 4
    assert "trained from a different parent or recipe; use a new out_dir (tag)" in missing.stderr
    assert driver_env.calls() == []

    (driver_env.out_dir / "sft.stamp").write_text(
        "parent=base recipe=0000000000000000\n", encoding="utf-8"
    )
    mismatch = driver_env.run("sft")
    assert mismatch.returncode == 4
    assert "trained from a different parent or recipe; use a new out_dir (tag)" in mismatch.stderr
    assert driver_env.calls() == []


def test_stale_merged_dir_lacking_config_still_lands(driver_env: DriverEnv) -> None:
    stale = driver_env.out_dir / "sft-merged"
    stale.mkdir(parents=True)
    (stale / "partial.safetensors").write_text("incomplete", encoding="utf-8")

    res = driver_env.run("sft")
    assert res.returncode == 0, res.stderr
    assert (driver_env.out_dir / "sft-merged" / "config.json").is_file()
    assert not (driver_env.out_dir / "sft-merged" / "partial.safetensors").exists()
    assert not (driver_env.out_dir / "sft-merged" / "sft-merged.tmp").exists()
    assert not (driver_env.out_dir / "sft-merged.tmp").exists()


def test_killed_merge_leaves_no_config_and_recovers_on_rerun(driver_env: DriverEnv) -> None:
    failed = driver_env.run("sft", extra_env={"FAIL_AFTER_CONFIG": "1"})
    assert failed.returncode != 0
    assert not (driver_env.out_dir / "sft-merged" / "config.json").exists()
    assert (driver_env.out_dir / "sft-merged.tmp" / "config.json").is_file()

    driver_env.clear_calls()
    recovered = driver_env.run("sft")
    assert recovered.returncode == 0, recovered.stderr
    assert driver_env.calls()[0][0] == "scripts/after_training/merge_peft_adapters.py"  # merged, not resumed (f8388b03)
    assert (driver_env.out_dir / "sft-merged" / "config.json").is_file()
    assert not (driver_env.out_dir / "sft-merged.tmp").exists()


def test_sft_dpo_dpo2_trains_on_dpo_merged_and_stamps_parent(driver_env: DriverEnv) -> None:
    res = driver_env.run("sft,dpo,dpo2")
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().splitlines()[-1] == f"final model: {driver_env.out_dir}/dpo2-merged"
    assert driver_env.calls()[-2:] == [
        [
            "scripts/training/preference/dpo.py",
            str(driver_env.dpo2_recipe),
            f"--output_dir={driver_env.out_dir}/dpo2",
            f"--model_name_or_path={driver_env.out_dir}/dpo-merged",
        ],
        [
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            f"{driver_env.out_dir}/dpo2/checkpoint-10",
            "--output_dir",
            f"{driver_env.out_dir}/dpo2-merged.tmp",
        ],
    ]
    assert (driver_env.out_dir / "dpo2-merged" / "config.json").is_file()
    assert not (driver_env.out_dir / "dpo2-merged.tmp").exists()
    assert (driver_env.out_dir / "dpo2.stamp").read_text(encoding="utf-8").strip() == (
        f"parent={driver_env.out_dir}/dpo-merged recipe={_sha16(driver_env.dpo2_recipe)}"
    )

    driver_env.clear_calls()
    rerun = driver_env.run("sft,dpo,dpo2")
    assert rerun.returncode == 0, rerun.stderr
    assert driver_env.calls() == []

    driver_env.dpo2_recipe.write_text("stage: dpo2\nmax_steps: 20\n", encoding="utf-8")
    changed = driver_env.run("sft,dpo,dpo2")
    assert changed.returncode == 4
    assert "trained from a different parent or recipe; use a new out_dir (tag)" in changed.stderr


def test_sft_dpo_then_grpo2_adds_stage_on_dpo_merged_and_defaults_recipes(
    driver_env: DriverEnv,
) -> None:
    assert driver_env.run("sft,dpo").returncode == 0
    driver_env.clear_calls()

    res = driver_env.run("sft,dpo,grpo2")
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().splitlines()[-1] == f"final model: {driver_env.out_dir}/grpo2-merged"
    assert driver_env.calls() == [
        [
            "scripts/training/grpo/offline.py",
            str(driver_env.grpo2_recipe),
            f"--output_dir={driver_env.out_dir}/grpo2",
            f"--model_name_or_path={driver_env.out_dir}/dpo-merged",
        ],
        [
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            f"{driver_env.out_dir}/grpo2/checkpoint-10",
            "--output_dir",
            f"{driver_env.out_dir}/grpo2-merged.tmp",
        ],
    ]
    assert (driver_env.out_dir / "grpo2-merged" / "config.json").is_file()
    assert (driver_env.out_dir / "grpo2.stamp").read_text(encoding="utf-8").strip() == (
        f"parent={driver_env.out_dir}/dpo-merged recipe={_sha16(driver_env.grpo2_recipe)}"
    )

    # Default DPO2_RECIPE resolves to the committed DPO recipe path under examples/, not DPO_RECIPE.
    default_dpo = (
        driver_env.checkout
        / "examples/preference/ministral3/ministral3-8b-glimmer-ci-dpo-lora.yaml"
    )
    default_dpo.parent.mkdir(parents=True, exist_ok=True)
    default_dpo.write_text("stage: committed-dpo\nmax_steps: 10\n", encoding="utf-8")
    driver_env.clear_calls()
    res_default = driver_env.run("sft,dpo,dpo2", extra_env={"DPO2_RECIPE": ""})
    assert res_default.returncode == 0, res_default.stderr
    assert driver_env.calls()[0] == [
        "scripts/training/preference/dpo.py",
        "examples/preference/ministral3/ministral3-8b-glimmer-ci-dpo-lora.yaml",
        f"--output_dir={driver_env.out_dir}/dpo2",
        f"--model_name_or_path={driver_env.out_dir}/dpo-merged",
    ]
    assert (driver_env.out_dir / "dpo2.stamp").read_text(encoding="utf-8").strip() == (
        f"parent={driver_env.out_dir}/dpo-merged recipe={_sha16(default_dpo)}"
    )


@pytest.mark.parametrize(
    "bad_stages",
    [
        "sft,dpo2",
        "sft,grpo2",
        "sft,grpo,dpo2",
        "sft,grpo,grpo2",
        "sft,dpo,grpo,dpo2",
        "sft,dpo,dpo2,grpo2",
        "dpo2",
        "grpo2",
        "dpo,dpo2",
    ],
)
def test_invalid_second_round_stage_lists_rejected(
    driver_env: DriverEnv,
    bad_stages: str,
) -> None:
    res = driver_env.run(bad_stages)
    assert res.returncode == 2
    assert driver_env.calls() == []
