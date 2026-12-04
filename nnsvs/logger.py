import logging
import os
from os.path import dirname

format = "%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s"


def getLogger(
    verbose: int = 0,
    filename: str | None = None,
    name: str = "nnsvs",
    add_stream_handler: bool = False,
) -> logging.Logger:
    logger = logging.getLogger(name)
    if verbose >= 100:
        logger.setLevel(logging.DEBUG)
    elif verbose > 0:
        logger.setLevel(logging.INFO)
    else:
        logger.setLevel(logging.WARN)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter(format))
    if add_stream_handler:
        logger.addHandler(stream_handler)

    if filename is not None:
        os.makedirs(dirname(filename), exist_ok=True)
        file_handler = logging.FileHandler(filename=filename)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter(format))
        logger.addHandler(file_handler)

    return logger
