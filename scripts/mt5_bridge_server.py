"""
Runs INSIDE Wine, with the Windows Python that has MetaTrader5 installed (docs/MAC_SETUP.md):

    wine python scripts/mt5_bridge_server.py

Listens on 127.0.0.1 only: whoever connects can run any code in this Python, so never expose the port.
"""
import MetaTrader5  # noqa: F401  fail here, loudly, if this Python is not the one with MT5
from rpyc import SlaveService
from rpyc.utils.server import ThreadedServer

if __name__ == "__main__":
    print("MT5 bridge on 127.0.0.1:18812")
    ThreadedServer(SlaveService, hostname="127.0.0.1", port=18812,
                   protocol_config={"allow_all_attrs": True, "allow_pickle": True}).start()
