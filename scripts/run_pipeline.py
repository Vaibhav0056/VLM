"""Command-line wrapper for cloud instances; options match the pipeline CLI."""

import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/colab_t4.yaml")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--resume", default="latest")
    parser.add_argument("--skip", action="append", default=[])
    parser.add_argument("--export-dir")
    parser.add_argument("--archive", action="store_true")
    options = parser.parse_args()
    from vlm_v2.cli import main as run

    arguments = ["--config", options.config]
    for override in options.set:
        arguments.extend(["--set", override])
    arguments.extend(["pipeline", "--resume", options.resume])
    for step in options.skip:
        arguments.extend(["--skip", step])
    if options.export_dir:
        arguments.extend(["--export-dir", options.export_dir])
    if options.archive:
        arguments.append("--archive")
    run(arguments)


if __name__ == "__main__":
    main()
