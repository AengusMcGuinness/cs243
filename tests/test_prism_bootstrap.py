"""Exercise host setup against the Docker CE layout shipped by the DLAMI."""

from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("installed,daemon_ok", [(True, True), (False, True), (True, False)])
def test_host_setup_preserves_docker_ce(tmp_path, installed, daemon_ok):
    script = (ROOT / "benchmarks/prism/bootstrap.sh").read_text()
    setup = script[script.index("apt-get update -q\n"):script.index("# Ubuntu 22.04's Redis")]
    # No real package manager, service manager, or NVIDIA configuration runs.
    # Model the observed DLAMI conflict, and a usable/missing Docker CLI.
    docker_function = """
docker() {
    printf 'docker %s\\n' "$*"
    if [[ "$1" == info && "$DAEMON_OK" == no ]]; then return 1; fi
}
"""
    shell = """
set -euo pipefail
apt-get() {
    printf 'apt-get %s\\n' "$*"
    for package in "$@"; do
        if [[ "$package" == docker.io || "$package" == containerd ]]; then
            printf 'containerd.io conflicts with containerd\\n' >&2
            return 100
        fi
    done
    if [[ " $* " == *' docker-ce '* ]]; then
        eval "$DOCKER_FUNCTION"
    fi
}
systemctl() { printf 'systemctl %s\\n' "$*"; }
nvidia-ctk() { printf 'nvidia-ctk %s\\n' "$*"; }
"""
    if installed:
        shell += docker_function
    completed = subprocess.run(
        ["/bin/bash", "-c", shell + setup], text=True, capture_output=True,
        env={"PATH": str(tmp_path), "DOCKER_FUNCTION": docker_function,
             "DAEMON_OK": "yes" if daemon_ok else "no"},
    )
    assert (completed.returncode == 0) == daemon_ok, completed.stderr
    assert "systemctl enable --now docker" in completed.stdout
    assert "nvidia-ctk runtime configure --runtime=docker" in completed.stdout
    assert "docker --version" in completed.stdout
    assert ("apt-get install -y -q docker-ce docker-ce-cli containerd.io" in completed.stdout) == (not installed)
