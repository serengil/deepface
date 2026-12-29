# built-in dependencies
import os
from typing import Any, Dict, IO, List, Tuple, Union, Optional, cast, TYPE_CHECKING
import uuid
import time
import math
import tempfile
from concurrent.futures import ThreadPoolExecutor

# 3rd party dependencies
import numpy as np
from numpy.typing import NDArray

# project dependencies
from deepface.modules.database.types import Database
from deepface.modules.database.inventory import database_inventory

from deepface.modules.representation import represent
from deepface.modules.demography import analyze
from deepface.commons import image_utils, package_utils
from deepface.modules.verification import (
    find_angular_distance,
    find_cosine_distance,
    find_euclidean_distance,
    find_distance,
    l2_normalize as find_l2_normalize,
    find_threshold,
    find_confidence,
)
from deepface.commons.logger import Logger

if TYPE_CHECKING:
    import pandas as pd


logger = Logger()

# facial attributes predicted and stored while registering to graph databases
FACIAL_ATTRIBUTES = ["age", "gender", "emotion", "race"]

# columns of a pandas search result, used when no match fills a row
SEARCH_RESULT_COLUMNS = [
    "id",
    "img_name",
    "model_name",
    "detector_backend",
    "aligned",
    "l2_normalized",
    "search_method",
    "target_x",
    "target_y",
    "target_w",
    "target_h",
    "threshold",
    "distance_metric",
    "distance",
    "confidence",
]

# links verified identities in the background, so that search does not wait for it.
# single worker serializes writes to avoid lock contention on the same relationships.
_LINK_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="deepface-link")


# pylint: disable=too-many-positional-arguments, no-else-return
def register(
    img: Union[str, NDArray[Any], IO[bytes], List[str], List[NDArray[Any]], List[IO[bytes]]],
    img_name: Optional[str] = None,
    model_name: str = "VGG-Face",
    detector_backend: str = "opencv",
    enforce_detection: bool = True,
    align: bool = True,
    l2_normalize: bool = False,
    expand_percentage: int = 0,
    normalization: str = "base",
    anti_spoofing: bool = False,
    database_type: str = "postgres",
    connection_details: Optional[Union[Dict[str, Any], str]] = None,
    connection: Any = None,
) -> Dict[str, Any]:
    """
    Register identities to database for face recognition
    Args:
        img (str or np.ndarray or IO[bytes] or list): The exact path to the image, a numpy array
            in BGR format, a file object that supports at least `.read` and is opened in binary
            mode, or a base64 encoded image. If a list is provided, each element should be a string
            or numpy array representing an image, and the function will process images in batch.
        img_name (optional str): image name to store in db, if not provided then we will try to
            extract it from given img.
        model_name (str): Model for face recognition. Options: VGG-Face, Facenet, Facenet512,
            OpenFace, DeepFace, DeepID, Dlib, ArcFace, SFace and GhostFaceNet (default is VGG-Face).
        detector_backend (string): face detector backend. Options: 'opencv', 'retinaface',
            'mtcnn', 'ssd', 'dlib', 'mediapipe', 'yolov8n', 'yolov8m', 'yolov8l', 'yolov11n',
            'yolov11s', 'yolov11m', 'yolov11l', 'yolov12n', 'yolov12s', 'yolov12m', 'yolov12l',
            'centerface', 'scrfd' or 'skip' (default is opencv).
        enforce_detection (boolean): If no face is detected in an image, raise an exception.
            Set to False to avoid the exception for low-resolution images (default is True).
        align (bool): Flag to enable face alignment (default is True).
        l2_normalize (bool): Flag to enable L2 normalization (unit vector normalization)
        expand_percentage (int): expand detected facial area with a percentage (default is 0).
        normalization (string): Normalize the input image before feeding it to the model.
            Options: base, raw, Facenet, Facenet2018, VGGFace, VGGFace2, ArcFace (default is base).
        anti_spoofing (boolean): Flag to enable anti spoofing (default is False).
        database_type (str): Type of database to register identities. Options: 'postgres', 'mongo',
            'weaviate', 'neo4j', 'pgvector', 'pinecone', 'milvus', 'qdrant', 'sqlite', 'oracle',
            'mssql', 'db2', 'redis', 'cassandra', 'mysql' (default is 'postgres').
        connection_details (dict or str): Connection details for the database.
        connection (Any): Existing database connection object. If provided, this connection
            will be used instead of creating a new one.

        Note:
            Instead of providing `connection` or `connection_details`, database connection
            information can be supplied via environment variables:
            - DEEPFACE_POSTGRES_URI
            - DEEPFACE_MONGO_URI
            - DEEPFACE_WEAVIATE_URI
            - DEEPFACE_NEO4J_URI
            - DEEPFACE_PINECONE_API_KEY
            - DEEPFACE_MILVUS_URI
            - DEEPFACE_QDRANT_URI
            - DEEPFACE_SQLITE_PATH
            - DEEPFACE_ORACLE_URI
            - DEEPFACE_MSSQL_URI
            - DEEPFACE_DB2_URI
            - DEEPFACE_REDIS_URI
            - DEEPFACE_CASSANDRA_URI
            - DEEPFACE_MYSQL_URI

        Note:
            For graph databases (neo4j), age, gender, emotion and race of each face are
            also predicted and stored as properties of the face.
    Returns:
        result (dict): A dictionary containing registration results with following keys.
            - inserted (int): Number of embeddings successfully registered to the database.
    """
    db_client = __connect_database(
        database_type=database_type,
        connection_details=connection_details,
        connection=connection,
    )

    try:
        return __register(
            db_client=db_client,
            img=img,
            img_name=img_name,
            model_name=model_name,
            detector_backend=detector_backend,
            enforce_detection=enforce_detection,
            align=align,
            l2_normalize=l2_normalize,
            expand_percentage=expand_percentage,
            normalization=normalization,
            anti_spoofing=anti_spoofing,
            database_type=database_type,
        )
    finally:
        # Caller-supplied connections remain owned by the caller.
        if connection is None:
            db_client.close()


def __register(
    db_client: Database,
    img: Union[str, NDArray[Any], IO[bytes], List[str], List[NDArray[Any]], List[IO[bytes]]],
    img_name: Optional[str],
    model_name: str,
    detector_backend: str,
    enforce_detection: bool,
    align: bool,
    l2_normalize: bool,
    expand_percentage: int,
    normalization: str,
    anti_spoofing: bool,
    database_type: str,
) -> Dict[str, Any]:
    """Register identities using a database client managed by the caller."""
    # graph databases store facial attributes as properties of face nodes
    attributes: List[str] = (
        FACIAL_ATTRIBUTES if database_inventory[database_type]["is_graph_db"] is True else []
    )

    sources = __split_images(img)

    # load images once, file objects may not be readable twice by recognition and analysis
    model_input: Any = img
    if attributes:
        sources_loaded = [image_utils.load_image(source)[0] for source in sources]
        model_input = sources_loaded if len(sources) > 1 else sources_loaded[0]

    results = __get_embeddings(
        img=model_input,
        model_name=model_name,
        detector_backend=detector_backend,
        enforce_detection=enforce_detection,
        align=align,
        anti_spoofing=anti_spoofing,
        expand_percentage=expand_percentage,
        normalization=normalization,
        l2_normalize=l2_normalize,
        return_face=True,
    )

    if attributes:
        __assign_attributes(
            results=results,
            images=sources_loaded,
            attributes=attributes,
            detector_backend=detector_backend,
            enforce_detection=enforce_detection,
            align=align,
            expand_percentage=expand_percentage,
            anti_spoofing=anti_spoofing,
        )

    # faces detected in the same image share the same identifier
    img_identifiers: Dict[int, str] = {}
    embedding_records: List[Dict[str, Any]] = []
    for result in results:
        img_index = result["img_index"]
        if img_index not in img_identifiers:
            source = sources[img_index]
            img_identifiers[img_index] = img_name or (
                source
                if isinstance(source, str) and source.lower().endswith((".jpg", ".jpeg", ".png"))
                else str(uuid.uuid4())
            )

        embedding_record = {
            "id": None,
            "img_name": img_identifiers[img_index],
            "img_index": img_index,
            "face": result["face"],
            "model_name": model_name,
            "detector_backend": detector_backend,
            "embedding": result["embedding"],
            "aligned": align,
            "l2_normalized": l2_normalize,
        }
        for attribute in FACIAL_ATTRIBUTES:
            if attribute in result:
                embedding_record[attribute] = result[attribute]
        embedding_records.append(embedding_record)

    inserted = db_client.insert_embeddings(embedding_records, batch_size=100)
    logger.debug(f"Successfully registered {inserted} embeddings to the database.")

    return {"inserted": inserted}


def search(
    img: Union[str, NDArray[Any], IO[bytes], List[str], List[NDArray[Any]], List[IO[bytes]]],
    model_name: str = "VGG-Face",
    detector_backend: str = "opencv",
    distance_metric: str = "cosine",
    enforce_detection: bool = True,
    align: bool = True,
    l2_normalize: bool = False,
    expand_percentage: int = 0,
    normalization: str = "base",
    anti_spoofing: bool = False,
    similarity_search: bool = False,
    k: Optional[int] = None,
    database_type: str = "postgres",
    connection_details: Optional[Union[Dict[str, Any], str]] = None,
    connection: Any = None,
    search_method: str = "exact",
    return_type: Optional[str] = None,
) -> Union[List["pd.DataFrame"], List[List[Dict[str, Any]]]]:
    """
    Search for identities in database for face recognition. This is a stateless facial
        recognition function. Use find function to do it in a stateful way.
    Args:
        img (str or np.ndarray or IO[bytes] or list): The exact path to the image, a numpy array
            in BGR format, a file object that supports at least `.read` and is opened in binary
            mode, or a base64 encoded image. If a list is provided, each element should be a string
            or numpy array representing an image, and the function will process images in batch.
        model_name (str): Model for face recognition. Options: VGG-Face, Facenet, Facenet512,
            OpenFace, DeepFace, DeepID, Dlib, ArcFace, SFace and GhostFaceNet (default is VGG-Face).
        detector_backend (string): face detector backend. Options: 'opencv', 'retinaface',
            'mtcnn', 'ssd', 'dlib', 'mediapipe', 'yolov8n', 'yolov8m', 'yolov8l', 'yolov11n',
            'yolov11s', 'yolov11m', 'yolov11l', 'yolov12n', 'yolov12s', 'yolov12m', 'yolov12l',
            'centerface', 'scrfd' or 'skip' (default is opencv).
        distance_metric (string): Metric for measuring similarity. Options: 'cosine',
            'euclidean', 'angular' (default is cosine).
        enforce_detection (boolean): If no face is detected in an image, raise an exception.
            Set to False to avoid the exception for low-resolution images (default is True).
        align (bool): Flag to enable face alignment (default is True).
        l2_normalize (bool): Flag to enable L2 normalization (unit vector normalization).
            Exact search uses the 'euclidean_l2' metric and threshold when this is True
            and distance_metric is 'euclidean'.
        expand_percentage (int): expand detected facial area with a percentage (default is 0).
        normalization (string): Normalize the input image before feeding it to the model.
            Options: base, raw, Facenet, Facenet2018, VGGFace, VGGFace2, ArcFace (default is base).
        anti_spoofing (boolean): Flag to enable anti spoofing (default is False).
        similarity_search (boolean): If False, performs identity verification and returns images of
            the same person. If True, performs similarity search and returns visually similar faces
            (e.g., celebrity or parental look-alikes). Default is False.
        k (int): Number of top similar faces to retrieve from the database for each detected face.
            If not specified, all faces within the threshold will be returned (default is None).
        search_method (str): Method to use for searching identities. Options: 'exact', 'ann'.
            To use ann search, you must run build_index function first to create the index.
        return_type (str): Type of the returned results. Options: 'pandas' returns a list of
            pandas dataframes, 'dict' returns a list of list of dicts. Default is 'pandas'
            if pandas is installed, otherwise 'dict'. Setting it to 'pandas' requires
            pandas to be installed.
        database_type (str): Type of database to search identities. Options: 'postgres', 'mongo',
            'weaviate', 'neo4j', 'pgvector', 'pinecone', 'milvus', 'qdrant', 'sqlite', 'oracle',
            'mssql', 'db2', 'redis', 'cassandra', 'mysql' (default is 'postgres').
        connection_details (dict or str): Connection details for the database.
        connection (Any): Existing database connection object. If provided, this connection
            will be used instead of creating a new one.

        Note:
            Instead of providing `connection` or `connection_details`, database connection
            information can be supplied via environment variables:
            - DEEPFACE_POSTGRES_URI
            - DEEPFACE_MONGO_URI
            - DEEPFACE_WEAVIATE_URI
            - DEEPFACE_NEO4J_URI
            - DEEPFACE_PINECONE_API_KEY
            - DEEPFACE_MILVUS_URI
            - DEEPFACE_QDRANT_URI
            - DEEPFACE_SQLITE_PATH
            - DEEPFACE_ORACLE_URI
            - DEEPFACE_MSSQL_URI
            - DEEPFACE_DB2_URI
            - DEEPFACE_REDIS_URI
            - DEEPFACE_CASSANDRA_URI
            - DEEPFACE_MYSQL_URI
    Returns:
        results (List[pd.DataFrame] or List[List[Dict[str, Any]]]):
            A list of pandas dataframes or a list of dicts. Each dataframe or dict corresponds
                to the identity information for an individual detected in the source image.

            The DataFrame columns or dict keys include:
            - id: ID of the detected individual.
            - img_name: Name of the image file in the database.
            - model_name: Name of the model used for recognition.
            - aligned: Whether face alignment was performed.
            - l2_normalized: Whether L2 normalization was applied.
            - search_method: Method used for searching identities: exact or ann.
            - target_x, target_y, target_w, target_h: Bounding box coordinates of the
                target face in the database. Notice that source image's face coordinates
                are not included in the result here.
            - threshold: threshold to determine a pair whether same person or different persons
            - confidence: Confidence score indicating the likelihood that the images
                represent the same person. The score is between 0 and 100, where higher values
                indicate greater confidence in the verification result.
            - distance_metric: Distance metric used for similarity measurement.
                Distance metric will be ignored for ann search, and set to cosine if l2_normalize
                is True, euclidean if l2_normalize is False.
            - distance: Similarity score between the faces based on the specified model
                and distance metric
    """
    return_type = package_utils.resolve_dataframe_return_type(return_type)

    # adjust distance metric
    if search_method == "ann":
        # ann does cosine for l2 normalized vectors, euclidean for non-l2 normalized vectors
        new_distance_metric = "cosine" if l2_normalize is True else "euclidean"
        if new_distance_metric != distance_metric:
            logger.warn(
                f"Overwriting distance_metric to '{new_distance_metric}' since "
                f"{'vectors are L2-norm' if l2_normalize else 'vectors are not L2-norm'}."
            )
            distance_metric = new_distance_metric
    elif search_method == "exact":
        if l2_normalize is True and distance_metric == "euclidean":
            logger.warn(
                "Overwriting distance_metric to 'euclidean_l2' since vectors are L2 normalized."
            )
            distance_metric = "euclidean_l2"

    threshold = find_threshold(model_name=model_name, distance_metric=distance_metric)

    db_client = __connect_database(
        database_type=database_type,
        connection_details=connection_details,
        connection=connection,
    )

    try:
        return __search(
            db_client=db_client,
            img=img,
            model_name=model_name,
            detector_backend=detector_backend,
            distance_metric=distance_metric,
            enforce_detection=enforce_detection,
            align=align,
            l2_normalize=l2_normalize,
            expand_percentage=expand_percentage,
            normalization=normalization,
            anti_spoofing=anti_spoofing,
            similarity_search=similarity_search,
            k=k,
            database_type=database_type,
            search_method=search_method,
            return_type=return_type,
            threshold=threshold,
        )
    finally:
        # Caller-supplied connections remain owned by the caller.
        if connection is None:
            if database_inventory[database_type]["is_graph_db"]:
                # The single worker closes this client after its pending relationship writes.
                _LINK_EXECUTOR.submit(db_client.close)
            else:
                db_client.close()


def __search(
    db_client: Database,
    img: Union[str, NDArray[Any], IO[bytes], List[str], List[NDArray[Any]], List[IO[bytes]]],
    model_name: str,
    detector_backend: str,
    distance_metric: str,
    enforce_detection: bool,
    align: bool,
    l2_normalize: bool,
    expand_percentage: int,
    normalization: str,
    anti_spoofing: bool,
    similarity_search: bool,
    k: Optional[int],
    database_type: str,
    search_method: str,
    return_type: str,
    threshold: float,
) -> Union[List["pd.DataFrame"], List[List[Dict[str, Any]]]]:
    """Search using a database client whose lifetime is managed by the caller."""
    search_results: List[List[Dict[str, Any]]] = []
    columns: Optional[List[str]] = None

    results = __get_embeddings(
        img=img,
        model_name=model_name,
        detector_backend=detector_backend,
        enforce_detection=enforce_detection,
        align=align,
        anti_spoofing=anti_spoofing,
        expand_percentage=expand_percentage,
        normalization=normalization,
        l2_normalize=l2_normalize,
        return_face=False,
    )

    is_vector_db = database_inventory[database_type]["is_vector_db"]

    if search_method == "ann" and is_vector_db is False:
        try:
            import faiss
        except ImportError as e:
            raise ValueError(
                "faiss is not installed. Please install faiss to use approximate nearest neighbour."
            ) from e

        embeddings_index_bytes = db_client.get_embeddings_index(
            model_name=model_name,
            detector_backend=detector_backend,
            aligned=align,
            l2_normalized=l2_normalize,
        )
        embeddings_index_buffer = np.frombuffer(embeddings_index_bytes, dtype=np.uint8)
        embeddings_index = faiss.deserialize_index(embeddings_index_buffer)
        logger.info("Loaded embeddings index from database.")

        for result in results:
            query_vector = np.array(result["embedding"], dtype="float32").reshape(1, -1)
            distances, indices = embeddings_index.search(query_vector, k or 20)
            instances = []
            for i, index in enumerate(indices[0]):
                if index == -1:
                    continue
                distance = float(
                    math.sqrt(distances[0][i])
                    if distance_metric == "euclidean"
                    else distances[0][i] / 2
                )
                verified = bool(distance <= threshold)
                instance = {
                    "id": int(index),
                    "img_name": None,
                    "model_name": model_name,
                    "detector_backend": detector_backend,
                    "aligned": align,
                    "l2_normalized": l2_normalize,
                    "search_method": search_method,
                    "target_x": result.get("facial_area", {}).get("x", None),
                    "target_y": result.get("facial_area", {}).get("y", None),
                    "target_w": result.get("facial_area", {}).get("w", None),
                    "target_h": result.get("facial_area", {}).get("h", None),
                    "threshold": threshold,
                    "distance_metric": distance_metric,
                    "distance": distance,
                    "confidence": find_confidence(
                        distance=distance,
                        model_name=model_name,
                        distance_metric=distance_metric,
                        verified=verified,
                    ),
                }

                if similarity_search is True or verified:
                    instances.append(instance)

            if len(instances) == 0:
                search_results.append([])
                continue

            instances = __sort_by_distance(instances=instances, k=k)

            # we should query DB to get img_name for each id
            id_mappings = db_client.search_by_id(ids=[instance["id"] for instance in instances])
            img_names = {mapping["id"]: mapping["img_name"] for mapping in id_mappings}
            for instance in instances:
                instance["img_name"] = img_names.get(instance["id"])

            search_results.append(instances)

    elif search_method == "ann" and is_vector_db is True:
        for result in results:
            target_vector: List[float] = result["embedding"]
            neighbours = db_client.search_by_vector(
                vector=target_vector,
                model_name=model_name,
                detector_backend=detector_backend,
                aligned=align,
                l2_normalized=l2_normalize,
                limit=k or 20,
            )
            if not neighbours:
                raise ValueError(
                    "No embeddings found in the database for the criteria "
                    f"{model_name=}, {detector_backend=}, {align=}, {l2_normalize=}."
                    "You must call register some embeddings to the database before using search."
                )
            instances = []
            for neighbour in neighbours:
                distance = neighbour["distance"]
                verified = bool(distance <= threshold)
                instance = {
                    "id": neighbour["id"],
                    "img_name": neighbour["img_name"],
                    "model_name": model_name,
                    "detector_backend": detector_backend,
                    "aligned": align,
                    "l2_normalized": l2_normalize,
                    "search_method": search_method,
                    "target_x": result.get("facial_area", {}).get("x", None),
                    "target_y": result.get("facial_area", {}).get("y", None),
                    "target_w": result.get("facial_area", {}).get("w", None),
                    "target_h": result.get("facial_area", {}).get("h", None),
                    "threshold": threshold,
                    "distance_metric": distance_metric,
                    "distance": distance,
                    "confidence": find_confidence(
                        distance=distance,
                        model_name=model_name,
                        distance_metric=distance_metric,
                        verified=verified,
                    ),
                }

                if similarity_search is True or verified:
                    instances.append(instance)

            if len(instances) > 0:
                search_results.append(__sort_by_distance(instances=instances, k=k))
            else:
                search_results.append([])

        __link_verified_identities(
            db_client=db_client,
            database_type=database_type,
            search_results=search_results,
            model_name=model_name,
            detector_backend=detector_backend,
            align=align,
            l2_normalize=l2_normalize,
        )

    elif search_method == "exact":
        source_embeddings = db_client.fetch_all_embeddings(
            model_name=model_name,
            detector_backend=detector_backend,
            aligned=align,
            l2_normalized=l2_normalize,
        )
        if not source_embeddings:
            raise ValueError(
                "No embeddings found in the database for the criteria "
                f"{model_name=}, {detector_backend=}, {align=}, {l2_normalize=}."
                "You must call register some embeddings to the database before using search."
            )

        # keep columns of empty dataframes when nothing is found for a face
        columns = [key for key in source_embeddings[0] if key != "embedding"] + [
            "search_method",
            "target_x",
            "target_y",
            "target_w",
            "target_h",
            "threshold",
            "distance_metric",
            "distance",
            "confidence",
        ]

        for result in results:
            target_embedding = cast(List[float], result["embedding"])

            instances = []
            for source in source_embeddings:
                if distance_metric == "cosine":
                    source_distance = find_cosine_distance(source["embedding"], target_embedding)
                elif distance_metric == "euclidean":
                    source_distance = find_euclidean_distance(source["embedding"], target_embedding)
                elif distance_metric == "angular":
                    source_distance = find_angular_distance(source["embedding"], target_embedding)
                elif distance_metric == "euclidean_l2":
                    source_distance = find_euclidean_distance(
                        find_l2_normalize(source["embedding"]),
                        find_l2_normalize(target_embedding),
                    )
                else:
                    raise ValueError(f"Unsupported distance metric: {distance_metric}")

                distance = float(source_distance)
                verified = bool(distance <= threshold)

                if similarity_search is False and not verified:
                    continue

                instance = {key: value for key, value in source.items() if key != "embedding"}
                instance.update(
                    {
                        "search_method": search_method,
                        "target_x": result.get("facial_area", {}).get("x", None),
                        "target_y": result.get("facial_area", {}).get("y", None),
                        "target_w": result.get("facial_area", {}).get("w", None),
                        "target_h": result.get("facial_area", {}).get("h", None),
                        "threshold": threshold,
                        "distance_metric": distance_metric,
                        "distance": distance,
                        "confidence": find_confidence(
                            distance=distance,
                            model_name=model_name,
                            distance_metric=distance_metric,
                            verified=verified,
                        ),
                    }
                )
                instances.append(instance)

            search_results.append(__sort_by_distance(instances=instances, k=k))

        __link_verified_identities(
            db_client=db_client,
            database_type=database_type,
            search_results=search_results,
            model_name=model_name,
            detector_backend=detector_backend,
            align=align,
            l2_normalize=l2_normalize,
        )

    else:
        raise ValueError(f"Unsupported search method: {search_method}")

    if return_type == "dict":
        return search_results

    # pandas is required only for dataframe results. do not import it in the global level.
    import pandas as pd

    return [
        pd.DataFrame(instances, columns=None if instances else columns or SEARCH_RESULT_COLUMNS)
        for instances in search_results
    ]


def identify(
    img: Union[str, NDArray[Any], IO[bytes]],
    identity_id: Union[str, int],
    model_name: str = "VGG-Face",
    detector_backend: str = "opencv",
    distance_metric: str = "cosine",
    enforce_detection: bool = True,
    align: bool = True,
    l2_normalize: bool = False,
    expand_percentage: int = 0,
    normalization: str = "base",
    anti_spoofing: bool = False,
    database_type: str = "postgres",
    connection_details: Optional[Union[Dict[str, Any], str]] = None,
    connection: Any = None,
) -> Dict[str, Any]:
    """
    Verify given image against a single identity stored in the database. Unlike search
        function, this does not scan the whole database. It pulls the embedding of the
        given id only, so it runs in O(1) instead of O(n).
    Args:
        img (str or np.ndarray or IO[bytes]): The exact path to the image, a numpy array
            in BGR format, a file object that supports at least `.read` and is opened in binary
            mode, or a base64 encoded image. This must be a single image, batch of images is
            not allowed. That single image may still have many faces.
        identity_id (str or int): ID of the embedding record in the database to compare
            the given image against.
        model_name (str): Model for face recognition. Options: VGG-Face, Facenet, Facenet512,
            OpenFace, DeepFace, DeepID, Dlib, ArcFace, SFace and GhostFaceNet (default is VGG-Face).
        detector_backend (string): face detector backend. Options: 'opencv', 'retinaface',
            'mtcnn', 'ssd', 'dlib', 'mediapipe', 'yolov8n', 'yolov8m', 'yolov8l', 'yolov11n',
            'yolov11s', 'yolov11m', 'yolov11l', 'yolov12n', 'yolov12s', 'yolov12m', 'yolov12l',
            'centerface', 'scrfd' or 'skip' (default is opencv).
        distance_metric (string): Metric for measuring similarity. Options: 'cosine',
            'euclidean', 'euclidean_l2', 'angular' (default is cosine).
        enforce_detection (boolean): If no face is detected in an image, raise an exception.
            Set to False to avoid the exception for low-resolution images (default is True).
        align (bool): Flag to enable face alignment (default is True).
        l2_normalize (bool): Flag to enable L2 normalization (unit vector normalization).
            Uses the 'euclidean_l2' metric and threshold when this is True
            and distance_metric is 'euclidean'.
        expand_percentage (int): expand detected facial area with a percentage (default is 0).
        normalization (string): Normalize the input image before feeding it to the model.
            Options: base, raw, Facenet, Facenet2018, VGGFace, VGGFace2, ArcFace (default is base).
        anti_spoofing (boolean): Flag to enable anti spoofing (default is False).
        database_type (str): Type of database storing the identities. Options: 'postgres',
            'mongo', 'weaviate', 'neo4j', 'pgvector', 'pinecone', 'milvus', 'qdrant', 'sqlite',
            'oracle', 'mssql', 'db2', 'redis', 'cassandra', 'mysql'
            (default is 'postgres').
        connection_details (dict or str): Connection details for the database.
        connection (Any): Existing database connection object. If provided, this connection
            will be used instead of creating a new one.

        Note:
            Instead of providing `connection` or `connection_details`, database connection
            information can be supplied via environment variables:
            - DEEPFACE_POSTGRES_URI
            - DEEPFACE_MONGO_URI
            - DEEPFACE_WEAVIATE_URI
            - DEEPFACE_NEO4J_URI
            - DEEPFACE_PINECONE_API_KEY
            - DEEPFACE_MILVUS_URI
            - DEEPFACE_QDRANT_URI
            - DEEPFACE_SQLITE_PATH
            - DEEPFACE_ORACLE_URI
            - DEEPFACE_MSSQL_URI
            - DEEPFACE_DB2_URI
            - DEEPFACE_REDIS_URI
            - DEEPFACE_CASSANDRA_URI
            - DEEPFACE_MYSQL_URI
    Returns:
        result (dict): A dictionary containing verification results with following keys.
            - 'verified' (bool): Indicates whether the given image and the identity in the
                database represent the same person (True) or different persons (False).
            - 'distance' (float): The distance measure between the face vectors. A lower
                distance indicates higher similarity.
            - 'threshold' (float): The maximum threshold used for verification. If the distance
                is below this threshold, the images are considered a match.
            - 'confidence' (float): Confidence score indicating the likelihood that the images
                represent the same person. The score is between 0 and 100, where higher values
                indicate greater confidence in the verification result.
            - 'model' (str): The chosen face recognition model.
            - 'detector_backend' (str): The chosen face detector backend.
            - 'similarity_metric' (str): The chosen similarity metric for measuring distances.
            - 'id': ID of the identity in the database.
            - 'img_name' (str): Name of the image file of the identity in the database.
            - 'facial_areas' (dict): Rectangular regions of interest for faces.
                - 'img1': region of interest for the given image.
                - 'img2': None, because facial area of the identity is not stored in database.
            - 'time' (float): Time taken for the identification process in seconds.
    """
    tic = time.time()

    # a single image is expected, while that image may still have many faces
    num_of_images = (
        len(img)
        if isinstance(img, list)
        else img.shape[0] if isinstance(img, np.ndarray) and img.ndim == 4 else 1
    )
    if num_of_images > 1:
        raise ValueError(
            f"identify function expects a single image, but {num_of_images} images are given."
            " Please call it once for each image."
        )

    if l2_normalize is True and distance_metric == "euclidean":
        logger.warn(
            "Overwriting distance_metric to 'euclidean_l2' since vectors are L2 normalized."
        )
        distance_metric = "euclidean_l2"

    threshold = find_threshold(model_name=model_name, distance_metric=distance_metric)

    db_client = __connect_database(
        database_type=database_type,
        connection_details=connection_details,
        connection=connection,
    )

    try:
        # criteria are required by databases storing each criteria set in its own
        # table, collection, index or node label
        source_embedding_record = db_client.fetch_embedding(
            identity_id=identity_id,
            model_name=model_name,
            detector_backend=detector_backend,
            aligned=align,
            l2_normalized=l2_normalize,
        )
    finally:
        # Close the database connection if it was created internally
        if connection is None:
            db_client.close()

    if source_embedding_record is None:
        raise ValueError(f"No embedding found in the database for {identity_id=}.")

    # criteria are available only if the database stores them along with the embedding
    registered_model_name = source_embedding_record.get("model_name")
    registered_detector_backend = source_embedding_record.get("detector_backend")
    registered_aligned = source_embedding_record.get("aligned")
    registered_l2_normalized = source_embedding_record.get("l2_normalized")

    # distances of embeddings coming from different models or normalizations are not comparable
    if registered_model_name is not None and registered_model_name != model_name:
        raise ValueError(
            f"Embedding of {identity_id=} was registered with"
            f" {registered_model_name} model while {model_name} is requested."
        )

    if registered_l2_normalized is not None and bool(registered_l2_normalized) != l2_normalize:
        raise ValueError(
            f"Embedding of {identity_id=} was registered with"
            f" l2_normalize={registered_l2_normalized} while {l2_normalize} is requested."
        )

    if (
        registered_detector_backend is not None
        and registered_detector_backend != detector_backend
    ) or (registered_aligned is not None and bool(registered_aligned) != align):
        logger.warn(
            f"Embedding of {identity_id=} was registered with"
            f" detector_backend={registered_detector_backend} and"
            f" align={registered_aligned} while {detector_backend} and"
            f" {align} are requested. This may affect the distance calculation."
        )

    results = __get_embeddings(
        img=img,
        model_name=model_name,
        detector_backend=detector_backend,
        enforce_detection=enforce_detection,
        align=align,
        anti_spoofing=anti_spoofing,
        expand_percentage=expand_percentage,
        normalization=normalization,
        l2_normalize=l2_normalize,
        return_face=False,
    )

    # if given image has many faces, then find the closest one to the identity
    min_distance, min_idx = float("inf"), None
    for idx, result in enumerate(results):
        distance = float(
            cast(
                np.float64,
                find_distance(
                    source_embedding_record["embedding"],
                    result["embedding"],
                    distance_metric,
                ),
            )
        )
        if distance < min_distance:
            min_distance, min_idx = distance, idx

    verified = bool(min_distance <= threshold)
    facial_area = None if min_idx is None else results[min_idx].get("facial_area", None)

    # database drivers may return numpy scalars, while payload must have core python types
    identity = source_embedding_record["id"]
    if isinstance(identity, np.generic):
        identity = identity.item()

    toc = time.time()

    return {
        "verified": verified,
        "distance": float(min_distance),
        "threshold": float(threshold),
        "confidence": float(
            find_confidence(
                distance=min_distance,
                model_name=model_name,
                distance_metric=distance_metric,
                verified=verified,
            )
        ),
        "model": model_name,
        "detector_backend": detector_backend,
        "similarity_metric": distance_metric,
        "id": identity,
        "img_name": str(source_embedding_record["img_name"]),
        # facial area of the identity is not stored in the database
        "facial_areas": {"img1": facial_area, "img2": None},
        "time": round(toc - tic, 2),
    }


def build_index(
    model_name: str = "VGG-Face",
    detector_backend: str = "opencv",
    align: bool = True,
    l2_normalize: bool = False,
    database_type: str = "postgres",
    connection_details: Optional[Union[Dict[str, Any], str]] = None,
    connection: Any = None,
    batch_size: int = 1000,
    max_neighbors_per_node: int = 32,
) -> None:
    """
    Build index for faster search in the database. You should set search_method to 'ann'
        in the search function to use the built index.
    Args:
        model_name (str): Model for face recognition. Options: VGG-Face, Facenet, Facenet512,
            OpenFace, DeepFace, DeepID, Dlib, ArcFace, SFace and GhostFaceNet (default is VGG-Face).
        detector_backend (string): face detector backend. Options: 'opencv', 'retinaface',
            'mtcnn', 'ssd', 'dlib', 'mediapipe', 'yolov8n', 'yolov8m', 'yolov8l', 'yolov11n',
            'yolov11s', 'yolov11m', 'yolov11l', 'yolov12n', 'yolov12s', 'yolov12m', 'yolov12l',
            'centerface', 'scrfd' or 'skip' (default is opencv).
        align (bool): Flag to enable face alignment (default is True).
        l2_normalize (bool): Flag to enable L2 normalization (unit vector normalization)
        batch_size (int): Number of embeddings added to the index at a time (default is 1000).
        max_neighbors_per_node (int): Maximum number of neighbors per node in the index
            (default is 32).
        database_type (str): Type of database to build index. Options: 'postgres', 'mongo',
            'weaviate', 'neo4j', 'pgvector', 'pinecone', 'milvus', 'qdrant', 'sqlite', 'oracle',
            'mssql', 'db2', 'redis', 'cassandra', 'mysql' (default is 'postgres').
        connection (Any): Existing database connection object. If provided, this connection
            will be used instead of creating a new one.
        connection_details (dict or str): Connection details for the database.

        Note:
            Instead of providing `connection` or `connection_details`, database connection
            information can be supplied via environment variables:
            - DEEPFACE_POSTGRES_URI
            - DEEPFACE_MONGO_URI
            - DEEPFACE_WEAVIATE_URI
            - DEEPFACE_NEO4J_URI
            - DEEPFACE_PINECONE_API_KEY
            - DEEPFACE_MILVUS_URI
            - DEEPFACE_QDRANT_URI
            - DEEPFACE_SQLITE_PATH
            - DEEPFACE_ORACLE_URI
            - DEEPFACE_MSSQL_URI
            - DEEPFACE_DB2_URI
            - DEEPFACE_REDIS_URI
            - DEEPFACE_CASSANDRA_URI
            - DEEPFACE_MYSQL_URI
    """

    if database_inventory.get(database_type) is None:
        raise ValueError(f"Unsupported database type: {database_type}")

    is_vector_db = database_inventory[database_type]["is_vector_db"]

    if is_vector_db is True:
        logger.info(f"{database_type} manages its own indexes. No need to build index manually.")
        return

    try:
        import faiss  # pylint: disable=unused-import
    except ImportError as e:
        raise ValueError("faiss is not installed. Please install faiss to use build_index.") from e

    db_client = __connect_database(
        database_type=database_type,
        connection_details=connection_details,
        connection=connection,
    )

    try:
        __build_index(
            db_client=db_client,
            model_name=model_name,
            detector_backend=detector_backend,
            align=align,
            l2_normalize=l2_normalize,
            batch_size=batch_size,
            max_neighbors_per_node=max_neighbors_per_node,
        )
    finally:
        if connection is None:
            db_client.close()


def __build_index(
    db_client: Database,
    model_name: str,
    detector_backend: str,
    align: bool,
    l2_normalize: bool,
    batch_size: int,
    max_neighbors_per_node: int,
) -> None:
    """Build the index using an already acquired database client."""
    import faiss

    index = __get_index(
        db_client=db_client,
        model_name=model_name,
        detector_backend=detector_backend,
        align=align,
        l2_normalize=l2_normalize,
    )
    if index is not None:
        indexed_indices = faiss.vector_to_array(index.id_map)
        indexed_embeddings = set(indexed_indices)
        logger.info(f"Found {len(indexed_embeddings)} embeddings already indexed in the database.")
    else:
        logger.info("No existing index found in the database. A new index will be created.")
        indexed_embeddings = set()

    tic = time.time()
    source_embeddings = db_client.fetch_all_embeddings(
        model_name=model_name,
        detector_backend=detector_backend,
        aligned=align,
        l2_normalized=l2_normalize,
    )
    toc = time.time()

    if not source_embeddings:
        raise ValueError(
            "No embeddings found in the database for the criteria "
            f"{model_name=}, {detector_backend=}, {align=}, {l2_normalize=}."
            "You must call register some embeddings to the database before using build_index."
        )
    logger.info(
        f"Fetched {len(source_embeddings)} embeddings from database in {toc - tic:.2f} seconds."
    )

    unindexed_source_embeddings = [
        item for item in source_embeddings if item["id"] not in indexed_embeddings
    ]

    if not unindexed_source_embeddings:
        logger.info("All embeddings are already indexed. No new embeddings to index.")
        return

    ids = [item["id"] for item in unindexed_source_embeddings]
    vectors = np.array([item["embedding"] for item in unindexed_source_embeddings], dtype="float32")

    embedding_dim_size = len(source_embeddings[0]["embedding"])

    if index is None:
        base_index = faiss.IndexHNSWFlat(embedding_dim_size, max_neighbors_per_node)
        index = faiss.IndexIDMap(base_index)

    tic = time.time()
    for i in range(0, len(vectors), batch_size):
        batch_ids = np.array(ids[i : i + batch_size], dtype="int64")
        batch_vectors = vectors[i : i + batch_size]
        index.add_with_ids(batch_vectors, batch_ids)

    toc = time.time()
    logger.info(f"Added {len(vectors)} embeddings to index in {toc - tic:.2f} seconds.")

    index_path = os.path.join(
        tempfile.gettempdir(), f"{model_name}_{detector_backend}_{align}_{l2_normalize}.faiss"
    )

    # now create index from scratch, then think how to load an index and add new vectors to it
    tic = time.time()
    faiss.write_index(index, index_path)
    toc = time.time()
    logger.info(f"Saved index to disk in {toc - tic:.2f} seconds")

    with open(index_path, "rb") as f:
        index_data = f.read()

    tic = time.time()
    db_client.upsert_embeddings_index(
        model_name=model_name,
        detector_backend=detector_backend,
        aligned=align,
        l2_normalized=l2_normalize,
        index_data=index_data,
    )
    toc = time.time()
    logger.info(f"Upserted index to database in {toc - tic:.2f} seconds.")

    # clean up temp file
    if os.path.exists(index_path):
        os.remove(index_path)


def __get_embeddings(
    img: Union[str, NDArray[Any], IO[bytes], List[str], List[NDArray[Any]], List[IO[bytes]]],
    model_name: str = "VGG-Face",
    detector_backend: str = "opencv",
    enforce_detection: bool = True,
    align: bool = True,
    l2_normalize: bool = False,
    expand_percentage: int = 0,
    normalization: str = "base",
    anti_spoofing: bool = False,
    return_face: bool = True,
) -> List[Dict[str, Any]]:
    """
    Get embeddings for given image(s)
    Args:
        img (str or np.ndarray or IO[bytes] or list): The exact path to the image, a numpy array
            in BGR format, a file object that supports at least `.read` and is opened in binary
            mode, or a base64 encoded image. If a list is provided, each element should be a string
            or numpy array representing an image, and the function will process images in batch.
        model_name (str): Model for face recognition. Options: VGG-Face, Facenet, Facenet512,
            OpenFace, DeepFace, DeepID, Dlib, ArcFace, SFace and GhostFaceNet (default is VGG-Face).
        detector_backend (string): face detector backend. Options: 'opencv', 'retinaface',
            'mtcnn', 'ssd', 'dlib', 'mediapipe', 'yolov8n', 'yolov8m', 'yolov8l', 'yolov11n',
            'yolov11s', 'yolov11m', 'yolov11l', 'yolov12n', 'yolov12s', 'yolov12m', 'yolov12l',
            'centerface', 'scrfd' or 'skip' (default is opencv).
        enforce_detection (boolean): If no face is detected in an image, raise an exception.
            Set to False to avoid the exception for low-resolution images (default is True).
        align (bool): Flag to enable face alignment (default is True).
        l2_normalize (bool): Flag to enable L2 normalization (unit vector normalization)
        expand_percentage (int): expand detected facial area with a percentage (default is 0).
        normalization (string): Normalize the input image before feeding it to the model.
            Options: base, raw, Facenet, Facenet2018, VGGFace, VGGFace2, ArcFace (default is base).
        anti_spoofing (boolean): Flag to enable anti spoofing (default is False).
        return_face (bool): Whether to return the aligned face along with the embedding
            (default is True).
    Returns:
        results (List[Dict]): A list of dictionaries containing embeddings and optionally
            aligned face images for each detected face in the input image(s).
    """
    results = represent(
        img_path=img,
        model_name=model_name,
        detector_backend=detector_backend,
        enforce_detection=enforce_detection,
        align=align,
        anti_spoofing=anti_spoofing,
        expand_percentage=expand_percentage,
        normalization=normalization,
        l2_normalize=l2_normalize,
        return_face=return_face,
    )

    if len(results) == 0:
        raise ValueError("No embeddings were detected in the provided image(s).")

    # img_index keeps track of which input image each face was detected in
    flat_results: List[Dict[str, Any]] = []
    for idx, result in enumerate(results):
        if isinstance(result, dict):
            flat_results.append({**result, "img_index": 0})
        elif isinstance(result, list):
            flat_results.extend({**face, "img_index": idx} for face in result)
    return flat_results


def __split_images(
    img: Union[str, NDArray[Any], IO[bytes], List[str], List[NDArray[Any]], List[IO[bytes]]],
) -> List[Any]:
    """
    Split the input of register into single images, in the same order that represent
        processes them.
    Args:
        img (str or np.ndarray or IO[bytes] or list): single image or batch of images.
    Returns:
        images (list): list of single images.
    """
    if isinstance(img, list):
        return img
    if isinstance(img, np.ndarray) and img.ndim == 4:
        return [img[i] for i in range(img.shape[0])]
    return [img]


def __assign_attributes(
    results: List[Dict[str, Any]],
    images: List[NDArray[Any]],
    attributes: List[str],
    detector_backend: str,
    enforce_detection: bool,
    align: bool,
    expand_percentage: int,
    anti_spoofing: bool,
) -> None:
    """
    Predict facial attributes of each image and assign them to the faces found by represent
        in place. Analysis detects faces on its own, so its faces are matched to the faces
        of represent by their facial areas.
    Args:
        results (List[Dict[str, Any]]): flattened represent results having img_index.
        images (List[np.ndarray]): loaded images, in the order of img_index.
        attributes (List[str]): attributes to predict. Options: 'age', 'gender', 'emotion',
            'race'.
        detector_backend (string): face detector backend.
        enforce_detection (boolean): If no face is detected in an image, raise an exception.
        align (bool): Flag to enable face alignment.
        expand_percentage (int): expand detected facial area with a percentage.
        anti_spoofing (boolean): Flag to enable anti spoofing.
    """

    def area_key(area: Dict[str, Any]) -> Tuple[Any, ...]:
        return (area.get("x"), area.get("y"), area.get("w"), area.get("h"))

    for img_index, image in enumerate(images):
        faces = [result for result in results if result["img_index"] == img_index]
        if not faces:
            continue

        analyses = cast(
            List[Dict[str, Any]],
            analyze(
                img_path=image,
                actions=attributes,
                enforce_detection=enforce_detection,
                detector_backend=detector_backend,
                align=align,
                expand_percentage=expand_percentage,
                silent=True,
                anti_spoofing=anti_spoofing,
            ),
        )
        analyses_by_area = {area_key(analysis["region"]): analysis for analysis in analyses}

        for face in faces:
            analysis = analyses_by_area.get(area_key(face["facial_area"]))
            # skip detector reports the whole image with different dummy areas
            if analysis is None and len(faces) == 1 and len(analyses) == 1:
                analysis = analyses[0]
            if analysis is None:
                logger.warn(
                    f"Could not match facial attributes to the face at {face['facial_area']}"
                    f" in image {img_index}, storing it without attributes."
                )
                continue

            if "age" in attributes:
                face["age"] = int(analysis["age"])
            # store dominant label of categorical attributes
            for attribute in ("gender", "emotion", "race"):
                if attribute in attributes:
                    face[attribute] = analysis[f"dominant_{attribute}"]



def __sort_by_distance(
    instances: List[Dict[str, Any]], k: Optional[int]
) -> List[Dict[str, Any]]:
    """
    Sort search results of a detected face by distance, and keep the closest k ones.
    Args:
        instances (List[Dict[str, Any]]): Search results of a detected face.
        k (int): Number of closest results to keep. All results are kept if not set.
    Returns:
        instances (List[Dict[str, Any]]): Sorted search results.
    """
    instances = sorted(instances, key=lambda instance: instance["distance"])
    if k is not None and k > 0:
        instances = instances[:k]
    return instances


def __link_verified_identities(
    db_client: Database,
    database_type: str,
    search_results: List[List[Dict[str, Any]]],
    model_name: str,
    detector_backend: str,
    align: bool,
    l2_normalize: bool,
) -> None:
    """
    Store relationships between identities verified as the same person in a search,
        if the database is a graph database. Only rows within the threshold are linked,
        so similarity search results are not considered as the same person. Linking runs
        in the background, so search returns without waiting for it.
    Args:
        db_client (Database): An instance of the connected database client.
        database_type (str): Type of the database.
        search_results (List[List[Dict[str, Any]]]): Search results, one list per detected face.
        model_name (str): Model for face recognition.
        detector_backend (string): face detector backend.
        align (bool): Flag to enable face alignment.
        l2_normalize (bool): Flag to enable L2 normalization (unit vector normalization)
    """
    if database_inventory[database_type]["is_graph_db"] is False:
        return

    clusters = [
        [instance["id"] for instance in instances if instance["distance"] <= instance["threshold"]]
        for instances in search_results
    ]

    if not any(len(cluster) > 1 for cluster in clusters):
        return

    def link() -> None:
        # search results are already returned, so only log if linking fails
        try:
            linked = db_client.link_verified_identities(
                clusters=clusters,
                model_name=model_name,
                detector_backend=detector_backend,
                aligned=align,
                l2_normalized=l2_normalize,
            )
            logger.debug(f"Linked {linked} verified identity pairs in {database_type}.")
        except Exception as err:  # pylint: disable=broad-except
            logger.warn(f"Could not link verified identities in {database_type}: {err}")

    _LINK_EXECUTOR.submit(link)


def __connect_database(
    database_type: str = "postgres",
    connection_details: Optional[Union[Dict[str, Any], str]] = None,
    connection: Any = None,
) -> Database:
    """
    Connect to the specified database type
    Args:
        database_type (str): Type of database to connect. Options: 'postgres', 'mongo',
            'weaviate', 'neo4j', 'pgvector', 'pinecone', 'milvus', 'qdrant', 'sqlite', 'oracle',
            'mssql', 'db2', 'redis', 'cassandra', 'mysql' (default is 'postgres').
        connection_details (dict or str): Connection details for the database.
        connection (Any): Existing database connection object. If provided, this connection
            will be used instead of creating a new one.

        Note:
            Instead of providing `connection` or `connection_details`, database connection
            information can be supplied via environment variables:
            - DEEPFACE_POSTGRES_URI
            - DEEPFACE_MONGO_URI
            - DEEPFACE_WEAVIATE_URI
            - DEEPFACE_NEO4J_URI
            - DEEPFACE_PINECONE_API_KEY
            - DEEPFACE_MILVUS_URI
            - DEEPFACE_QDRANT_URI
            - DEEPFACE_SQLITE_PATH
            - DEEPFACE_ORACLE_URI
            - DEEPFACE_MSSQL_URI
            - DEEPFACE_DB2_URI
            - DEEPFACE_REDIS_URI
            - DEEPFACE_CASSANDRA_URI
            - DEEPFACE_MYSQL_URI
    Returns:
        db_client (Database): An instance of the connected database client.
    """

    if database_inventory.get(database_type) is None:
        raise ValueError(f"Unsupported database type: {database_type}")

    client_class = database_inventory[database_type]["client"]
    return client_class(connection_details=connection_details, connection=connection)


def __get_index(
    db_client: Database,
    model_name: str,
    detector_backend: str,
    align: bool,
    l2_normalize: bool,
) -> Any:
    """
    Retrieve the embeddings index from the database
    Args:
        db_client (Database): An instance of the connected database client.
        model_name (str): Model for face recognition.
        detector_backend (string): face detector backend.
        align (bool): Flag to enable face alignment.
        l2_normalize (bool): Flag to enable L2 normalization (unit vector normalization)
    Returns:
        embeddings_index (Any): The deserialized embeddings index object, or None if not found.
    """
    import faiss

    try:
        embeddings_index_bytes = db_client.get_embeddings_index(
            model_name=model_name,
            detector_backend=detector_backend,
            aligned=align,
            l2_normalized=l2_normalize,
        )
        embeddings_index_buffer = np.frombuffer(embeddings_index_bytes, dtype=np.uint8)
        embeddings_index = faiss.deserialize_index(embeddings_index_buffer)
        return embeddings_index
    except ValueError:
        return None
