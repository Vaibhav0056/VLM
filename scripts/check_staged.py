"""Reject newly staged large files and recognizable secret signatures."""

import re
import subprocess
import sys

MAX_BYTES = 50 * 1024 * 1024
SECRET = re.compile(
    rb"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----"
    rb"|\bhf_[A-Za-z0-9]{30,}\b"
    rb"|\bgh[pousr]_[A-Za-z0-9]{30,}\b"
    rb"|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
)


def git(*args):
    return subprocess.check_output(["git", *args])


def main():
    failed = []
    paths = git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").split(b"\0")
    for raw in filter(None, paths):
        path = raw.decode("utf-8")
        object_id = git("rev-parse", "--verify", f":{path}").decode().strip()
        size = int(git("cat-file", "-s", object_id))
        if size > MAX_BYTES:
            failed.append(f"{path} exceeds 50 MiB ({size:,} bytes)")
        elif SECRET.search(git("cat-file", "-p", object_id)):
            failed.append(f"{path} contains a recognizable secret signature")
    if failed:
        print("\n".join(failed), file=sys.stderr)
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
