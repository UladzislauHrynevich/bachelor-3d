"""SK: Pripojí backend na tomto počítači k workerovi v Colabe/Kaggli.

    python scripts/connect_gpu.py 'https://….trycloudflare.com#worker:…'

Odkaz vypíše notebook gpu/colab_worker.ipynb. Netreba cloudflared ani otvorené porty: počítač sa sám
pripojí cez HTTPS (443). Po výpadku siete sa spojenie obnoví samo. Ukončenie: Ctrl+C.

EN: Connects the backend on this computer to a worker in Colab/Kaggle.

The link is printed by the notebook gpu/colab_worker.ipynb. No cloudflared or open ports are needed: the computer
connects by itself over HTTPS (443). After a network outage the connection restores itself. Stop: Ctrl+C.
"""
import argparse
import subprocess
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu.tunnel import TunnelError, client_command  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("link", help="odkaz z notebooku, v apostrofoch")
    ap.add_argument("--port", type=int, default=8000, help="port backendu na tomto počítači")
    args = ap.parse_args()

    try:
        urlopen(f"http://127.0.0.1:{args.port}/openapi.json", timeout=10).close()
    except (URLError, OSError) as error:
        sys.exit(f"Backend na porte {args.port} neodpovedá ({error}). Najprv spusti: uvicorn backend.main:app")
    try:
        command, env = client_command(args.link, args.port)
    except (TunnelError, ValueError) as error:
        sys.exit(str(error))
    print("Pripájam sa. Riadok „Connected“ znamená, že worker vidí backend. Okno nechaj otvorené.", flush=True)
    try:
        sys.exit(subprocess.run(command, env=env).returncode)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
