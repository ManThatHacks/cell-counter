"""Start the app:  python -m ifseg.app [--data DIR | --workspace PATH --organoids PATH] [--port 8000] [--no-browser]

--data       one folder holding both tools' images and results (DIR/Cells, DIR/Organoids);
             the Windows download uses Documents/Cell Counter so updates keep your work
--workspace  folder for fluorescence cell counting (default: workspace)
--organoids  folder for organoid counting (default: <workspace>_organoids)
--port       first port to try; if it is busy the next free one is used. If the app is
             already running there, the browser is pointed at it instead of starting twice.
"""
import argparse
import json
import os
import socket
import threading
import urllib.request
import webbrowser


def _running_here(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=1.5) as r:
            return "tool" in json.loads(r.read())
    except Exception:  # noqa: BLE001
        return False


def _free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def main() -> None:
    p = argparse.ArgumentParser(prog="ifseg.app")
    p.add_argument("--data", default=None)
    p.add_argument("--workspace", default="workspace")
    p.add_argument("--organoids", default=None)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    if a.data:
        a.workspace = os.path.join(a.data, "Cells")
        a.organoids = os.path.join(a.data, "Organoids")
    os.environ["IFSEG_WORKSPACE"] = a.workspace
    os.environ["IFSEG_ORGANOIDS"] = a.organoids or a.workspace + "_organoids"

    port = a.port
    for port in range(a.port, a.port + 20):
        if _free(port):
            break
        if _running_here(port):
            url = f"http://127.0.0.1:{port}"
            print(f"Cell Counter is already running at {url}; opening it.")
            if not a.no_browser:
                webbrowser.open(url)
            return
    else:
        raise SystemExit(f"No free port between {a.port} and {a.port + 19}.")

    import uvicorn

    url = f"http://127.0.0.1:{port}"
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"Cell Counter running at {url}")
    print(f"  cells:     {os.path.abspath(os.environ['IFSEG_WORKSPACE'])}")
    print(f"  organoids: {os.path.abspath(os.environ['IFSEG_ORGANOIDS'])}")
    uvicorn.run("ifseg.app.server:app", host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
