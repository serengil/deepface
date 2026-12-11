# built-in dependencies
from typing import Any, List, TYPE_CHECKING, TypeVar, Union, cast, overload

# third-party dependencies
import numpy as np

# project dependencies
from deepface.config.minmax import get_minmax_values
from deepface.commons.embed_utils import is_flat_embedding

if TYPE_CHECKING:
    EmbeddingScalar = Union[float, np.floating[Any], np.integer[Any]]
else:
    # Older NumPy versions do not support scalar type subscription at runtime.
    EmbeddingScalar = Union[float, np.floating, np.integer]

_Scalar = TypeVar("_Scalar", bound=EmbeddingScalar)
_PythonEmbeddings = Union[List[float], List[List[float]]]
_NumericEmbeddings = Union[List[_Scalar], List[List[_Scalar]]]
_EmbeddingResult = Union[_PythonEmbeddings, List[EmbeddingScalar], List[List[EmbeddingScalar]]]


@overload
def normalize_embedding_minmax(
    model_name: str, embeddings: _PythonEmbeddings
) -> _PythonEmbeddings: ...


@overload
def normalize_embedding_minmax(
    model_name: str, embeddings: _NumericEmbeddings[_Scalar]
) -> _EmbeddingResult: ...


def normalize_embedding_minmax(model_name: str, embeddings: List[Any]) -> _EmbeddingResult:
    """
    Normalize embeddings using min-max normalization based on model-specific min-max values.
    Args:
        model_name (str): Name of the model to get min-max values for.
        embeddings (list): One embedding or a batch, containing Python or NumPy real scalars.
    Returns:
        list: Normalized embeddings, preserving the flat or batched layout.
    """
    dim_min, dim_max = get_minmax_values(model_name)

    if dim_max - dim_min == 0:
        return embeddings

    if is_flat_embedding(embeddings):
        embeddings = cast(List[float], embeddings)  # let type checker know

        # Clamp vals to [dim_min, dim_max] to ensure the norm-embedding stays in [0, 1]
        embeddings = [max(x, dim_min) for x in embeddings]  # lower-bound clamp
        embeddings = [min(x, dim_max) for x in embeddings]  # upper-bound clamp

        embeddings = [(x - dim_min) / (dim_max - dim_min) for x in embeddings]

    else:
        normalized_embeddings = []
        for emb in embeddings:
            emb = cast(List[float], emb)  # let type checker know

            # Clamp vals to [dim_min, dim_max] to ensure the norm-embedding stays in [0, 1]
            emb = [max(x, dim_min) for x in emb]  # lower-bound clamp
            emb = [min(x, dim_max) for x in emb]  # upper-bound clamp

            emb = [(min(max(x, dim_min), dim_max) - dim_min) / (dim_max - dim_min) for x in emb]
            normalized_embeddings.append(emb)
        embeddings = normalized_embeddings

    return embeddings


@overload
def normalize_embedding_l2(embeddings: _PythonEmbeddings) -> _PythonEmbeddings: ...


@overload
def normalize_embedding_l2(embeddings: _NumericEmbeddings[_Scalar]) -> _EmbeddingResult: ...


def normalize_embedding_l2(embeddings: List[Any]) -> _EmbeddingResult:
    """
    Normalize embeddings using L2 normalization.
    Args:
        embeddings (list): One embedding or a batch, containing Python or NumPy real scalars.
    Returns:
        list: L2-normalized embeddings, preserving the flat or batched layout.
    """
    if is_flat_embedding(embeddings):
        norm = float(np.linalg.norm(embeddings))
        if norm > 0:
            embeddings = cast(List[float], embeddings)  # let type checker know
            embeddings = (np.array(embeddings) / norm).tolist()
    else:
        normalized_embeddings = []
        for emb in embeddings:
            emb = cast(List[float], emb)  # let type checker know
            norm = float(np.linalg.norm(emb))
            if norm > 0:
                normalized_emb = (np.array(emb) / norm).tolist()
            else:
                normalized_emb = emb
            normalized_embeddings.append(normalized_emb)
        embeddings = normalized_embeddings

    return embeddings
