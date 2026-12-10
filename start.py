import sys
from pathlib import Path

local_packages = Path(__file__).resolve().parent / ".deps"
if local_packages.is_dir():
    sys.path.insert(0, str(local_packages))

from nelloz.cli import main

raise SystemExit(main())
