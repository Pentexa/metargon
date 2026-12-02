#!/usr/bin/env python3
"""METARGON — local launcher.

Usage:
    python lora.py                   # http://127.0.0.1:8765
    python lora.py --port 9000 --no-browser
"""
from __future__ import annotations

import argparse
import threading
import webbrowser
from pathlib import Path

from nest.generative_dialogue import open_profile_dialogue
from nest.local_brain_client import LocalBrainClient
from nest.resource_profile import find_local_checkpoint
from nest.server import make_server
from nest.storage import NestStorage


def main(argv=None):
    parser = argparse.ArgumentParser(description="METARGON")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--profile-home", type=Path,
                        help="use another directory for the local profile")
    parser.add_argument("--checkpoint", type=Path,
                        help="open these local weights with the selected profile's memory")
    parser.add_argument(
        "--scratch", action="store_true",
        help="compatibility flag; the launcher always uses a local METARGON checkpoint",
    )
    args = parser.parse_args(argv)

    checkpoint = args.checkpoint
    if checkpoint is not None and not checkpoint.is_file():
        parser.error(f"local brain checkpoint not found: {checkpoint}")
    if checkpoint is None and args.profile_home is not None:
        checkpoint = find_local_checkpoint(args.profile_home)
        if checkpoint is None:
            parser.error("--profile-home must contain a local checkpoint or be used with --checkpoint")
    storage = NestStorage(args.profile_home)
    client = (LocalBrainClient(checkpoint) if checkpoint is not None
              else LocalBrainClient.open_scratch_profile(storage.root))
    with open_profile_dialogue(storage.root) as dialogue:
        server, app = make_server(
            host=args.host,
            port=args.port,
            storage_root=storage.root,
            llm_client=client,
            dialogue=dialogue,
        )
        url = f"http://{args.host}:{server.server_port}"
        print(f"METARGON listening on {url}")
        print(f"  storage     : {app.storage.root}")
        print(f"  brain       : {client.model}")
        print(f"  checkpoint  : {client.checkpoint}")
        if dialogue:
            print(f"  dialogue    : {dialogue.model}")
        print("  Ctrl+C to stop.")
        if not args.no_browser:
            threading.Timer(0.6, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
