"""MetaTrader5 ships for Windows only. Off Windows, tests run against a stub so pure logic stays testable."""
import os
import sys
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import MetaTrader5  # noqa: F401
except ImportError:
    sys.modules["MetaTrader5"] = MagicMock(name="MetaTrader5")
