"""Test package for agent-retry-policy.

Ensures the ``src`` layout package is importable when running the tests
without installing the package, e.g.::

    python3 -m unittest discover -s tests
"""

import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
