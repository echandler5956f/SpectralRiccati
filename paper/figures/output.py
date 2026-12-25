from pathlib import Path
import sys


def save(figure, name):
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "build"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.pdf"
    figure.savefig(path)
    print(path)
