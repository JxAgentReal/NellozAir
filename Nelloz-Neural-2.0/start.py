import sys
from pathlib import Path

local_packages = Path(__file__).resolve().parent / ".deps"
if local_packages.is_dir():
    sys.path.insert(0, str(local_packages))

if sys.argv[1:2] == ["studio"]:
    from nelloz.context.studio import main
    raise SystemExit(main(sys.argv[2:]))

from nelloz.cli import main

raise SystemExit(main())
