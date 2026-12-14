"""RVAU entry point.

    python main.py                  desktop app (starts the engine automatically)
    python main.py --engine-only    just the engine API (for scripting / debugging)
    python main.py --console ...    Phase 4 console harness (see rvau.engine.session)
"""

from __future__ import annotations

import sys


def main() -> int:
    args = sys.argv[1:]
    if args[:1] == ["--engine-only"]:
        from rvau.api.server import main as engine_main

        return engine_main(args[1:])
    if args[:1] == ["--console"]:
        from rvau.engine.session import main as console_main

        return console_main(args[1:])
    from rvau.ui.app import run

    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
