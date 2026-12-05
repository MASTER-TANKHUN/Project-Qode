from __future__ import annotations

from pathlib import Path

from scripts.run_coqtok_v7_mutation_bulk import docker_job_command


def test_bulk_container_command_preserves_the_hard_sandbox(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    job = tmp_path / "job"
    repo.mkdir()
    job.mkdir()
    command = docker_job_command(
        image_id="sha256:" + "a" * 64,
        container_name="pqode-v7-bulk-abc",
        repository=repo,
        job_dir=job,
        cpus=1.0,
        memory_mb=1024,
        pids_limit=64,
    )
    pairs = list(zip(command, command[1:]))
    assert ("--network", "none") in pairs
    assert "--read-only" in command
    assert ("--cap-drop", "ALL") in pairs
    assert ("--security-opt", "no-new-privileges:true") in pairs
    assert ("--user", "65534:65534") in pairs
    assert ("--env", "OPENBLAS_NUM_THREADS=1") in pairs
    assert all("docker.sock" not in item for item in command)
    assert command[-1] == "/job/job.json"
