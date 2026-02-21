import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.gradio_app import create_gradio_interface

interface = create_gradio_interface()


def main():
    interface.launch()


if __name__ == "__main__":
    main()
