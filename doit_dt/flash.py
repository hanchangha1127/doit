"""Isolated Flash CLI. Select the layout before the format constants are initialized."""

import sys


def main():
    import doit_dt

    if "doit_dt.format" in sys.modules:
        raise RuntimeError("Run Flash in a fresh interpreter using python -m doit_dt.flash")
    doit_dt._variant = "flash"
    from .__main__ import main as command

    command()


if __name__ == "__main__":
    main()
