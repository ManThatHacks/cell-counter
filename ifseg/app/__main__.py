"""Start the app:  python -m ifseg.app [--workspace PATH] [--organoids PATH] [--port 8000] [--no-browser]

--workspace  folder for fluorescence cell counting (default: workspace)
--organoids  folder for organoid counting (default: <workspace>_organoids)
"""
import argparse
import os
import threading
import webbrowser


def main() -> None:
    p = argparse.ArgumentParser(prog="ifseg.app")
    p.add_argument("--workspace", default="workspace")
    p.add_argument("--organoids", default=None)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    os.environ["IFSEG_WORKSPACE"] = a.workspace
    os.environ["IFSEG_ORGANOIDS"] = a.organoids or a.workspace + "_organoids"

    import uvicorn

    url = f"http://127.0.0.1:{a.port}"
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"Cell Counter running at {url}")
    print(f"  cells:     {os.path.abspath(os.environ['IFSEG_WORKSPACE'])}")
    print(f"  organoids: {os.path.abspath(os.environ['IFSEG_ORGANOIDS'])}")
    uvicorn.run("ifseg.app.server:app", host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
