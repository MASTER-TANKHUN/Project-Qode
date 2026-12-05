from __future__ import annotations

from pathlib import Path

from scripts.run_2arm_comparison import training_command


def test_c_qtok_command_uses_frozen_factory_and_is_no_kd(tmp_path: Path):
    """C-QTok trains without a teacher, and the command must show that.

    This test previously asserted ``--byte-kd-prefix-bytes 4``.  The user
    withdrew the teacher from this arm, the command builder dropped the flags,
    and the assertion was left behind asserting the opposite of the decision.
    Rewritten to guard the decision instead of contradicting it: any KD or
    teacher flag reappearing in the production command is now a test failure,
    which is the direction the protocol actually needs protecting in.
    """
    aux = tmp_path / "grounded"
    command = training_command(
        "C-QTok",
        tmp_path / "base",
        steps=2,
        micro_batch=1,
        run_root=tmp_path / "runs",
        c_aux_data=aux,
    )
    assert "--coqtok-v7" in command
    assert command[command.index("--aux-data") + 1] == str(aux)

    kd_flags = [arg for arg in command if "byte-kd" in arg or "teacher" in arg]
    assert kd_flags == [], f"C-QTok is a no-KD arm; found {kd_flags}"

    # Shape must come from model.coqtok_v7, never a duplicated flag bundle.
    for forbidden in ("--layers", "--d-model", "--mixer", "--mtp-depth"):
        assert forbidden not in command
    assert "--allow-provisional-v7-data" not in command


def test_provisional_data_requires_an_explicit_command_receipt(tmp_path: Path):
    command = training_command(
        "C-QTok",
        tmp_path / "base",
        steps=2,
        micro_batch=1,
        run_root=tmp_path / "runs",
        c_aux_data=tmp_path / "grounded",
        allow_provisional_v7_data=True,
    )
    assert command.count("--allow-provisional-v7-data") == 1


def test_lmod_command_remains_free_of_coqtok_data_and_kd(tmp_path: Path):
    command = training_command(
        "L-Mod",
        tmp_path / "lmod",
        steps=2,
        micro_batch=4,
        run_root=tmp_path / "runs",
    )
    assert "--coqtok-v7" not in command
    assert "--aux-data" not in command
    assert "--byte-kd-teacher" not in command
    assert "--allow-provisional-v7-data" not in command


def test_resume_existing_is_explicit_and_uses_latest(tmp_path: Path):
    command = training_command(
        "L-Mod",
        tmp_path / "lmod",
        steps=2,
        micro_batch=4,
        run_root=tmp_path / "runs",
        resume_existing=True,
    )
    assert command[-2:] == ["--resume", "latest"]
