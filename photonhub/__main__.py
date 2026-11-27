"""``python -m photonhub``: the ``photonhub`` command.

``photonhub upgrade`` runs its solver step in a newly installed client as
``python -P -m photonhub upgrade --solver-only [--accept-terms]
[--accepted-terms-sha256 <digest>]``, so this entry point and those options
stay stable from 0.1.9 on.
"""
from ._cli import main

if __name__ == "__main__":  # pragma: no branch
    raise SystemExit(main())
