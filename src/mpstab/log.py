"""
The ``mpstab`` logger: short notices on what a computation returns.

It prints at ``INFO`` level to standard error, in qibo's style. To silence it::

    import logging

    logging.getLogger("mpstab").setLevel(logging.WARNING)
"""

import logging

log = logging.getLogger("mpstab")
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter(
            "[mpstab|%(levelname)s|%(asctime)s]: %(message)s", "%Y-%m-%d %H:%M:%S"
        )
    )
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
    log.propagate = False
