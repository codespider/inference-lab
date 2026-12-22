"""Child entry point: watch the parent CLI, then run ``streamlit run``."""

import os
import signal
import sys
import threading

from inference_lab.chat_launcher import PARENT_PID_ENV, start_parent_watchdog


def _end_process() -> None:
    # Streamlit handles SIGTERM and exits cleanly; force-exit if it does not.
    threading.Timer(5.0, os._exit, args=(1,)).start()
    os.kill(os.getpid(), signal.SIGTERM)


def main(argv: list[str]) -> None:
    parent = os.environ.get(PARENT_PID_ENV)
    if parent:
        start_parent_watchdog(int(parent), _end_process)
    from streamlit.web import cli

    sys.argv = ["streamlit", "run", *argv]
    cli.main()


if __name__ == "__main__":
    main(sys.argv[1:])
