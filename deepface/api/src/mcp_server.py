# built-in dependencies
import os
import sys
import base64
import binascii
import argparse
import contextlib
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError as import_err:
    raise ImportError(
        f"{import_err.name} is required to run the deepface mcp server. "
        'Please run `pip install "deepface[mcp]"` to install it.'
    ) from import_err

# pylint: disable=wrong-import-position
# project dependencies
# Importing DeepFace can log cache-directory initialization before the transport starts.
with contextlib.redirect_stdout(sys.stderr):
    from deepface import DeepFace, __version__
    from deepface.api.src.modules.core.service import to_native
    from deepface.api.src.dependencies.variables import Variables
    from deepface.api.src.modules.models.service import ModelService
    from deepface.commons.logger import Logger

logger = Logger()

# pylint: disable=too-many-positional-arguments, too-many-arguments

INSTRUCTIONS = (
    "DeepFace is a face recognition and facial attribute analysis framework. "
    "Images can be given as an http(s) url, a base64 encoded jpg or png "
    "(with or without the data:image/...;base64, prefix), or a file path on the "
    "machine the server runs on. Models are loaded on first use and stay in memory, "
    "so later calls are fast. VGG-Face is the default recognition model, and "
    "Facenet512 is a lighter and more accurate alternative. "
    "register, search, identify and build_index work on a database that the server is configured "
    "with. Faces must be searched with the same model_name, detector_backend, align and "
    "l2_normalize as they were registered with."
)

mcp = MCPServer("deepface", instructions=INSTRUCTIONS, version=__version__)


def to_image(img: str) -> str:
    """
    Normalize an image input of a tool into a form deepface can load.

    Args:
        img (str): an http(s) url, a base64 encoded jpg or png with or without
            the data uri prefix, or an exact file path.

    Returns:
        img (str): the url or the file path as is, or the base64 string as a data uri.
    """
    if not isinstance(img, str) or not img.strip():
        raise ValueError("An image is required as a url, a base64 string or a file path")

    img = img.strip()

    if img.startswith("data:image/") or img.lower().startswith(("http://", "https://")):
        return img

    if os.path.isfile(img):
        return img

    # a raw base64 string without the data uri prefix, as many clients send it
    compact = "".join(img.split())
    try:
        base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as err:
        raise ValueError(
            "The image must be an http(s) url, a base64 encoded jpg or png, "
            f"or an existing file path, but it is none of them: {img[:64]}"
        ) from err

    # deepface detects the real format from the decoded bytes, not from this prefix
    return f"data:image/jpeg;base64,{compact}"


@contextlib.contextmanager
def tool_call() -> Iterator[None]:
    """
    Wrap the body of a tool.

    The stdio transport speaks the protocol over stdout, so anything that deepface
    prints while it works, e.g. logs, is redirected to stderr. Errors are raised as
    ToolError, because the mcp server hides the message of any other exception from
    the client, and the client needs it to correct its call, e.g. when no face is found.
    """
    with contextlib.redirect_stdout(sys.stderr):
        try:
            yield
        except ToolError:
            raise
        except Exception as err:  # pylint: disable=broad-except
            raise ToolError(str(err)) from err


@mcp.tool()  # type: ignore[misc]
def verify(
    img1: str,
    img2: str,
    model_name: str = "VGG-Face",
    detector_backend: str = "opencv",
    distance_metric: str = "cosine",
    enforce_detection: bool = True,
    align: bool = True,
    anti_spoofing: bool = False,
) -> Dict[str, Any]:
    """
    Verify whether two images show the same person.

    Args:
        img1: first image as an http(s) url, a base64 encoded jpg or png, or a file path.
        img2: second image, in the same forms as img1.
        model_name: VGG-Face, Facenet, Facenet512, OpenFace, DeepFace, DeepID, ArcFace,
            Dlib, SFace, GhostFaceNet or Buffalo_L.
        detector_backend: opencv, retinaface, mtcnn, ssd, dlib, mediapipe, yolov8n,
            yolov8m, yolov8l, yolov11n, yolov11s, yolov11m, yolov11l, yolov12n, yolov12s,
            yolov12m, yolov12l, yunet, centerface or skip.
        distance_metric: cosine, euclidean, euclidean_l2 or angular.
        enforce_detection: raise an error if no face is detected in an image.
        align: align faces by the eyes before recognition.
        anti_spoofing: check the faces for spoofing, e.g. a printed photo or a screen.

    Returns:
        verified is true when distance is below threshold. confidence is in percent.
    """
    with tool_call():
        result: Dict[str, Any] = to_native(
            DeepFace.verify(
                img1_path=to_image(img1),
                img2_path=to_image(img2),
                model_name=model_name,
                detector_backend=detector_backend,
                distance_metric=distance_metric,
                enforce_detection=enforce_detection,
                align=align,
                anti_spoofing=anti_spoofing,
            )
        )
    return result


@mcp.tool()  # type: ignore[misc]
def analyze(
    img: str,
    actions: Optional[List[str]] = None,
    detector_backend: str = "opencv",
    enforce_detection: bool = True,
    align: bool = True,
    anti_spoofing: bool = False,
) -> List[Dict[str, Any]]:
    """
    Analyze the age, gender, emotion and race of every face in an image.

    Args:
        img: image as an http(s) url, a base64 encoded jpg or png, or a file path.
        actions: any of age, gender, emotion and race. All four by default.
        detector_backend: face detector, opencv by default. See verify for the options.
        enforce_detection: raise an error if no face is detected in the image.
        align: align faces by the eyes before analysis.
        anti_spoofing: check the faces for spoofing, e.g. a printed photo or a screen.

    Returns:
        one item per face, with its region and the requested attributes.
    """
    with tool_call():
        result: List[Dict[str, Any]] = to_native(
            DeepFace.analyze(
                img_path=to_image(img),
                actions=actions or ["age", "gender", "emotion", "race"],
                detector_backend=detector_backend,
                enforce_detection=enforce_detection,
                align=align,
                anti_spoofing=anti_spoofing,
                silent=True,
            )
        )
    return result


@mcp.tool()  # type: ignore[misc]
def represent(
    img: str,
    model_name: str = "VGG-Face",
    detector_backend: str = "opencv",
    enforce_detection: bool = True,
    align: bool = True,
    anti_spoofing: bool = False,
    max_faces: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Represent every face in an image as a vector embedding.

    Args:
        img: image as an http(s) url, a base64 encoded jpg or png, or a file path.
        model_name: face recognition model, VGG-Face by default. See verify for the options.
        detector_backend: face detector, opencv by default. See verify for the options.
        enforce_detection: raise an error if no face is detected in the image.
        align: align faces by the eyes before recognition.
        anti_spoofing: check the faces for spoofing, e.g. a printed photo or a screen.
        max_faces: represent only the largest faces, up to this many.

    Returns:
        one item per face, with its embedding, facial area and detection confidence.
    """
    with tool_call():
        result: List[Dict[str, Any]] = to_native(
            DeepFace.represent(
                img_path=to_image(img),
                model_name=model_name,
                detector_backend=detector_backend,
                enforce_detection=enforce_detection,
                align=align,
                anti_spoofing=anti_spoofing,
                max_faces=max_faces,
            )
        )
    return result


@mcp.tool()  # type: ignore[misc]
def find(
    img: str,
    db_path: str,
    model_name: str = "VGG-Face",
    detector_backend: str = "opencv",
    distance_metric: str = "cosine",
    enforce_detection: bool = True,
    align: bool = True,
    threshold: Optional[float] = None,
    anti_spoofing: bool = False,
) -> List[List[Dict[str, Any]]]:
    """
    Search the faces of an image in a folder of images on the machine the server runs on.

    Embeddings of the folder are cached in a file inside it, so only new images are
    processed in later searches.

    Args:
        img: image as an http(s) url, a base64 encoded jpg or png, or a file path.
        db_path: folder of images to search in.
        model_name: face recognition model, VGG-Face by default. See verify for the options.
        detector_backend: face detector, opencv by default. See verify for the options.
        distance_metric: cosine, euclidean, euclidean_l2 or angular.
        enforce_detection: raise an error if no face is detected in an image.
        align: align faces by the eyes before recognition.
        threshold: maximum distance of a match. The model's own threshold by default.
        anti_spoofing: check the faces for spoofing, e.g. a printed photo or a screen.

    Returns:
        one list per face in img, with the matching images ordered by distance.
    """
    with tool_call():
        result: List[List[Dict[str, Any]]] = to_native(
            DeepFace.find(
                img_path=to_image(img),
                db_path=db_path,
                model_name=model_name,
                detector_backend=detector_backend,
                distance_metric=distance_metric,
                enforce_detection=enforce_detection,
                align=align,
                threshold=threshold,
                anti_spoofing=anti_spoofing,
                silent=True,
                return_type="dict",
            )
        )
    return result


def database() -> Tuple[str, Union[str, Dict[str, Any]]]:
    """
    Read the database of register, search, identify and build_index from the environment, as the
    rest api does. Credentials are never tool arguments, so they don't pass through the
    model's context.

    Returns:
        database_type (str): e.g. postgres, mongo or pinecone. postgres by default.
        connection_details (str or dict): connection string or details of the database.
    """
    variables = Variables()
    if variables.conection_details is None:
        raise ToolError(
            "The database is not configured. Set DEEPFACE_CONNECTION_DETAILS, and "
            "DEEPFACE_DATABASE_TYPE unless it is postgres, in the environment of the mcp server."
        )
    return variables.database_type, variables.conection_details


@mcp.tool()  # type: ignore[misc]
def register(
    img: str,
    img_name: Optional[str] = None,
    model_name: str = "VGG-Face",
    detector_backend: str = "opencv",
    enforce_detection: bool = True,
    align: bool = True,
    l2_normalize: bool = False,
    anti_spoofing: bool = False,
) -> Dict[str, Any]:
    """
    Register the faces in an image into the database of the server, to search them later.

    Args:
        img: image as an http(s) url, a base64 encoded jpg or png, or a file path.
        img_name: name to store the image with, e.g. the identity of the person.
            The file path or url by default.
        model_name: face recognition model, VGG-Face by default. See verify for the options.
        detector_backend: face detector, opencv by default. See verify for the options.
        enforce_detection: raise an error if no face is detected in the image.
        align: align faces by the eyes before recognition.
        l2_normalize: l2 normalize the embeddings before storing them.
        anti_spoofing: check the faces for spoofing, e.g. a printed photo or a screen.

    Returns:
        inserted is the number of faces registered.
    """
    with tool_call():
        database_type, connection_details = database()
        result: Dict[str, Any] = to_native(
            DeepFace.register(
                img=to_image(img),
                img_name=img_name,
                model_name=model_name,
                detector_backend=detector_backend,
                enforce_detection=enforce_detection,
                align=align,
                l2_normalize=l2_normalize,
                anti_spoofing=anti_spoofing,
                database_type=database_type,
                connection_details=connection_details,
            )
        )
    return result


@mcp.tool()  # type: ignore[misc]
def search(
    img: str,
    model_name: str = "VGG-Face",
    detector_backend: str = "opencv",
    distance_metric: str = "cosine",
    enforce_detection: bool = True,
    align: bool = True,
    l2_normalize: bool = False,
    anti_spoofing: bool = False,
    similarity_search: bool = False,
    k: Optional[int] = None,
    search_method: str = "exact",
) -> List[List[Dict[str, Any]]]:
    """
    Search the faces of an image in the database of the server.

    Args:
        img: image as an http(s) url, a base64 encoded jpg or png, or a file path.
        model_name: face recognition model, VGG-Face by default. Must match register.
        detector_backend: face detector, opencv by default. Must match register.
        distance_metric: cosine, euclidean, euclidean_l2 or angular.
        enforce_detection: raise an error if no face is detected in the image.
        align: align faces by the eyes before recognition. Must match register.
        l2_normalize: l2 normalize the embeddings. Must match register.
        anti_spoofing: check the faces for spoofing, e.g. a printed photo or a screen.
        similarity_search: false finds the same person, true finds look-alikes.
        k: return at most this many matches per face. All within the threshold by default.
        search_method: exact, or ann for approximate nearest neighbors, which needs
            build_index first on databases that are not vector databases.

    Returns:
        one list per face in img, with the matching identities ordered by distance.
    """
    with tool_call():
        database_type, connection_details = database()
        result: List[List[Dict[str, Any]]] = to_native(
            DeepFace.search(
                img=to_image(img),
                model_name=model_name,
                detector_backend=detector_backend,
                distance_metric=distance_metric,
                enforce_detection=enforce_detection,
                align=align,
                l2_normalize=l2_normalize,
                anti_spoofing=anti_spoofing,
                similarity_search=similarity_search,
                k=k,
                database_type=database_type,
                connection_details=connection_details,
                search_method=search_method,
                return_type="dict",
            )
        )
    return result


@mcp.tool()  # type: ignore[misc]
def identify(
    img: str,
    identity_id: Union[str, int],
    model_name: str = "VGG-Face",
    detector_backend: str = "opencv",
    distance_metric: str = "cosine",
    enforce_detection: bool = True,
    align: bool = True,
    l2_normalize: bool = False,
    anti_spoofing: bool = False,
) -> Dict[str, Any]:
    """
    Verify whether an image shows one identity registered in the database of the server.
    Faster than search, because it compares against that identity only.

    Args:
        img: image as an http(s) url, a base64 encoded jpg or png, or a file path.
            If it has many faces, the closest one to the identity is used.
        identity_id: id of the registered face, as search returns it.
        model_name: face recognition model, VGG-Face by default. Must match register.
        detector_backend: face detector, opencv by default. Must match register.
        distance_metric: cosine, euclidean, euclidean_l2 or angular.
        enforce_detection: raise an error if no face is detected in the image.
        align: align faces by the eyes before recognition. Must match register.
        l2_normalize: l2 normalize the embeddings. Must match register.
        anti_spoofing: check the faces for spoofing, e.g. a printed photo or a screen.

    Returns:
        verified is true when distance is below threshold. confidence is in percent.
    """
    with tool_call():
        database_type, connection_details = database()
        result: Dict[str, Any] = to_native(
            DeepFace.identify(
                img=to_image(img),
                identity_id=identity_id,
                model_name=model_name,
                detector_backend=detector_backend,
                distance_metric=distance_metric,
                enforce_detection=enforce_detection,
                align=align,
                l2_normalize=l2_normalize,
                anti_spoofing=anti_spoofing,
                database_type=database_type,
                connection_details=connection_details,
            )
        )
    return result


@mcp.tool()  # type: ignore[misc]
def build_index(
    model_name: str = "VGG-Face",
    detector_backend: str = "opencv",
    align: bool = True,
    l2_normalize: bool = False,
) -> Dict[str, str]:
    """
    Build the approximate nearest neighbor index of the database, for search_method=ann.
    Native vector databases don't need it. Run it again after registering many faces.

    Args:
        model_name: face recognition model, VGG-Face by default. Must match register.
        detector_backend: face detector, opencv by default. Must match register.
        align: align faces by the eyes before recognition. Must match register.
        l2_normalize: l2 normalize the embeddings. Must match register.
    """
    with tool_call():
        database_type, connection_details = database()
        DeepFace.build_index(
            model_name=model_name,
            detector_backend=detector_backend,
            align=align,
            l2_normalize=l2_normalize,
            database_type=database_type,
            connection_details=connection_details,
        )
    return {"message": "Index built successfully"}


def load_models_on_startup() -> None:
    """
    Build the models that DEEPFACE_FACE_RECOGNITION_MODELS and DEEPFACE_FACE_DETECTION_MODELS
    list, comma separated, as the rest api does, so that the first tool call skips the cold
    start. Models that are not listed are built on first use.
    """
    model_service = ModelService(
        face_recognition_models=os.getenv("DEEPFACE_FACE_RECOGNITION_MODELS") or None,
        face_detection_models=os.getenv("DEEPFACE_FACE_DETECTION_MODELS") or None,
    )
    # deepface logs to stdout, which carries the protocol in the stdio transport
    with contextlib.redirect_stdout(sys.stderr):
        model_service.load_models_on_startup()


def main() -> None:
    """
    Run deepface as an mcp server. stdio is the default transport, which is what
    local clients such as Claude Desktop and Claude Code launch.
    """
    parser = argparse.ArgumentParser(description="DeepFace MCP server")
    parser.add_argument(
        "--transport",
        default="stdio",
        choices=["stdio", "streamable-http", "sse"],
        help="transport protocol, stdio by default",
    )
    parser.add_argument("--host", default="127.0.0.1", help="host for http transports")
    parser.add_argument("--port", type=int, default=8000, help="port for http transports")
    args = parser.parse_args()

    # logs go to stderr, because stdout carries the protocol in the stdio transport
    with contextlib.redirect_stdout(sys.stderr):
        logger.info(f"Welcome to DeepFace MCP server v{__version__} ({args.transport})!")

    load_models_on_startup()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
