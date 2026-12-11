import numpy as np


def is_flat_embedding(x: object) -> bool:
    """
    Check if the embeddings represent a flat list of Python or NumPy integer/floating scalars
        rather than a list of list of float.
    Args:
        x (object): Value to check for a flat numeric embedding.
    Returns:
        bool: True if x is a flat list of real numeric scalars, False otherwise.
    """
    return isinstance(x, list) and all(
        isinstance(i, (int, float, np.integer, np.floating)) for i in x
    )
