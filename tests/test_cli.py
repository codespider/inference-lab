import subprocess
import sys
from pathlib import Path


def test_installed_cli_starts() -> None:
    cli = Path(sys.executable).with_name("inference-lab")
    result = subprocess.run(
        [cli], capture_output=True, text=True, timeout=10, check=True
    )
    assert result.stdout.strip()
