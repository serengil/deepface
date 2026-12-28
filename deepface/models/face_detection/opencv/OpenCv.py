# built-in dependencies
import os
from threading import Lock
from typing import Any, List, Dict, Tuple, Optional

# 3rd party dependencies
import cv2
from numpy.typing import NDArray

# project dependencies
from deepface.commons import weight_utils
from deepface.models.Detector import Detector, FacialAreaRegion
from deepface.modules.exceptions import UnimplementedError

# opencv 5 wheels do not ship haarcascade files anymore, download them if missing
HAARCASCADE_URL = "https://github.com/opencv/opencv/raw/4.9.0/data/haarcascades/{file_name}"
HAARCASCADE_FILES = {
    "haarcascade": "haarcascade_frontalface_default.xml",
    "haarcascade_eye": "haarcascade_eye.xml",
}


# mypy: disable-error-code=attr-defined
class OpenCvClient(Detector):
    """
    Class to cover common face detection functionalitiy for OpenCv backend
    """

    def __init__(self) -> None:
        """OpenCV face detector model initialization"""
        self.model = self.build_model()
        self._inference_lock = Lock()

    def build_model(self) -> Dict[str, Any]:
        """
        Build opencv's face and eye detector models
        Returns:
            model (dict): including face_detector and eye_detector keys
        """
        detector = {}
        detector["face_detector"] = self.__build_cascade("haarcascade")
        detector["eye_detector"] = self.__build_cascade("haarcascade_eye")
        return detector

    def detect_faces(self, img: NDArray[Any]) -> List[FacialAreaRegion]:
        """
        Detect and align face with opencv

        Args:
            img (np.ndarray): pre-loaded image as numpy array

        Returns:
            results (List[FacialAreaRegion]): A list of FacialAreaRegion objects
        """
        resp = []

        detected_face = None

        faces = []
        try:
            # faces = detector["face_detector"].detectMultiScale(img, 1.3, 5)

            # haarcascade scores are certainties, higher is better. They have no fixed range,
            # clear faces score around 9 and can go above 10, weak candidates can be below 0.
            # CascadeClassifier keeps mutable image buffers between native calls.
            with self._inference_lock:
                faces, _, scores = self.model["face_detector"].detectMultiScale3(
                    img, 1.1, 10, outputRejectLevels=True
                )
        except:
            pass

        if len(faces) > 0:
            for (x, y, w, h), confidence in zip(faces, scores):
                detected_face = img[int(y) : int(y + h), int(x) : int(x + w)]
                left_eye, right_eye = self.find_eyes(img=detected_face)

                # eyes found in the detected face instead image itself
                # detected face's coordinates should be added
                if left_eye is not None:
                    left_eye = (int(x + left_eye[0]), int(y + left_eye[1]))
                if right_eye is not None:
                    right_eye = (int(x + right_eye[0]), int(y + right_eye[1]))

                facial_area = FacialAreaRegion(
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    left_eye=left_eye,
                    right_eye=right_eye,
                    confidence=min(max(0.0, float(confidence) / 10), 1.0),
                )
                resp.append(facial_area)

        return resp

    def find_eyes(
        self, img: NDArray[Any]
    ) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
        """
        Find the left and right eye coordinates of given image
        Args:
            img (np.ndarray): given image
        Returns:
            left and right eye (tuple)
        """
        left_eye = None
        right_eye = None

        # if image has unexpectedly 0 dimension then skip alignment
        if img.shape[0] == 0 or img.shape[1] == 0:
            return left_eye, right_eye

        detected_face_gray = cv2.cvtColor(
            img, cv2.COLOR_BGR2GRAY
        )  # eye detector expects gray scale image

        with self._inference_lock:
            eyes = self.model["eye_detector"].detectMultiScale(detected_face_gray, 1.1, 10)

        # ----------------------------------------------------------------

        # opencv eye detection module is not strong. it might find more than 2 eyes!
        # besides, it returns eyes with different order in each call (issue 435)
        # this is an important issue because opencv is the default detector,
        # and ssd, some yolo models don't return eye coordinates, uses this function
        # this is finding the largest 2 eye. Thanks to @thelostpeace

        eyes = sorted(eyes, key=lambda v: abs(v[2] * v[3]), reverse=True)

        # ----------------------------------------------------------------
        if len(eyes) >= 2:
            # decide left and right eye

            eye_1 = eyes[0]
            eye_2 = eyes[1]

            if eye_1[0] < eye_2[0]:
                right_eye = eye_1
                left_eye = eye_2
            else:
                right_eye = eye_2
                left_eye = eye_1

            # -----------------------
            # find center of eyes
            left_eye = (
                int(left_eye[0] + (left_eye[2] / 2)),
                int(left_eye[1] + (left_eye[3] / 2)),
            )
            right_eye = (
                int(right_eye[0] + (right_eye[2] / 2)),
                int(right_eye[1] + (right_eye[3] / 2)),
            )
        return left_eye, right_eye

    def __build_cascade(self, model_name: str = "haarcascade") -> Any:
        """
        Build a opencv face&eye detector models
        Returns:
            model (Any)
        """
        file_name = HAARCASCADE_FILES.get(model_name)
        if file_name is None:
            raise UnimplementedError(f"unimplemented model_name for build_cascade - {model_name}")

        # opencv 5 moved cascade classifier from the main package to the contrib one
        if not hasattr(cv2, "CascadeClassifier"):
            raise ValueError(
                f"opencv detector requires cv2.CascadeClassifier, which is not available in "
                f"opencv {cv2.__version__}. Please install the contrib package using "
                "'pip install opencv-contrib-python-headless' or use opencv < 5."
            )

        detector_path = os.path.join(self.__get_opencv_path(), file_name)
        if not os.path.isfile(detector_path):
            detector_path = weight_utils.download_weights_if_necessary(
                file_name=file_name,
                source_url=HAARCASCADE_URL.format(file_name=file_name),
            )

        return cv2.CascadeClassifier(detector_path)

    def __get_opencv_path(self) -> str:
        """
        Returns where opencv installed
        Returns:
            installation_path (str)
        """
        return os.path.join(os.path.dirname(cv2.__file__), "data")
