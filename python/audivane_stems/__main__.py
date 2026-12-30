import argparse

from . import __version__, separate_file


def main():
    parser = argparse.ArgumentParser(
        prog="audivane-stems", description="Separate a 44.1 kHz stereo file into WAVs."
    )
    parser.add_argument(
        "--version", action="version", version="%(prog)s " + __version__
    )
    parser.add_argument("input", help="input audio file")
    parser.add_argument("--model", required=True, help="local model tier directory")
    parser.add_argument("--output", required=True, help="output directory")
    parser.add_argument(
        "--stems", type=int, choices=(4, 6), default=6, help="default: 6"
    )
    args = parser.parse_args()
    try:
        paths = separate_file(**vars(args))
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
