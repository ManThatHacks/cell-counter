"""Command line: python -m ifseg analyze IMAGE | batch FOLDER [--settings s.yaml] [--out results]"""
import argparse

from .pipeline import analyze, analyze_batch
from .settings import Settings


def main() -> None:
    p = argparse.ArgumentParser(prog="ifseg")
    p.add_argument("command", choices=["analyze", "batch", "default-settings"])
    p.add_argument("path", nargs="?")
    p.add_argument("--settings")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    s = Settings.load(a.settings) if a.settings else Settings()
    if a.command == "default-settings":
        s.save(a.path or "settings.yaml")
        print(f"Wrote {a.path or 'settings.yaml'}")
    elif a.command == "analyze":
        print(analyze(a.path, s, a.out))
    else:
        print(analyze_batch(a.path, s, a.out))


if __name__ == "__main__":
    main()
