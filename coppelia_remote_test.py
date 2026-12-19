"""Run with a fresh, stopped CoppeliaSim 4.11 scene on localhost."""
import os
import sys
import time
from pathlib import Path

# Use the client shipped with this installation for synchronous stepping.
root = Path(os.environ.get("COPPELIASIM_ROOT", r"C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu"))
sys.path.insert(0, str(root / "programming/zmqRemoteApi/clients/python/src"))
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
