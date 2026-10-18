"""Start the app:  python -m ifseg.app [--workspace PATH] [--port 8000] [--no-browser]"""
import argparse
import os
import threading
import webbrowser


def main() -> None:
    p = argparse.ArgumentParser(prog="ifseg.app")
    p.add_argument("--workspace", default="workspace")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    os.environ["IFSEG_WORKSPACE"] = a.workspace

    import uvicorn

    url = f"http://127.0.0.1:{a.port}"
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"ifseg running at {url}  (workspace: {os.path.abspath(a.workspace)})")
    uvicorn.run("ifseg.app.server:app", host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
