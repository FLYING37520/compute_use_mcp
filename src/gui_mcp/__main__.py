from __future__ import annotations

import logging
import multiprocessing
import sys

from .server import create_server


def main() -> None:
    multiprocessing.freeze_support()
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    create_server().run("stdio")


if __name__ == "__main__":
    main()

