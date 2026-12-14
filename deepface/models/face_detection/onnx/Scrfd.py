# built-in dependencies
import os
from typing import Any, List, Tuple, cast

# 3rd party dependencies
import cv2
import numpy as np
from numpy.typing import NDArray

# project dependencies
from deepface.commons.onnx_utils import build_session
from deepface.models.Detector import Detector, FacialAreaRegion
from deepface.commons.logger import Logger

logger = Logger()

# pylint: disable=line-too-long
# SCRFD 10G with keypoints, the detector shipped in InsightFace's buffalo_l model pack
# (det_10g.onnx in github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip)
# this mirror is byte identical to det_10g.onnx in that zip (sha256 5838f7fe...5b5b91)
WEIGHTS_URL = (
    "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/det_10g.onnx"
)

# insightface's SCRFD.detect defaults
INPUT_SIZE = 640
STRIDES = [8, 16, 32]
NUM_ANCHORS = 2
INPUT_MEAN = 127.5
INPUT_STD = 128.0
NMS_THRESHOLD = 0.4


class ScrfdClient(Detector):
    """
    SCRFD face detector of InsightFace - onnx backend
    Paper: Sample and Computation Redistribution for Efficient Face Detection (ICLR 2022)
    Reference implementation: github.com/deepinsight/insightface/blob/master/python-package/insightface/model_zoo/scrfd.py
    """

    def __init__(self) -> None:
        self.model = self.build_model()

    def build_model(self) -> Any:
        """
        Download pre-trained weights of SCRFD if necessary and load the model
        Returns:
            model (onnxruntime.InferenceSession)
        """
        return build_session(file_name="det_10g.onnx", source_url=WEIGHTS_URL)

    def detect_faces(self, img: NDArray[Any]) -> List[FacialAreaRegion]:
        """
        Detect and align faces with SCRFD

        Args:
            img (np.ndarray): pre-loaded image as numpy array in BGR

        Returns:
            results (List[FacialAreaRegion]): A list of FacialAreaRegion objects
        """
        threshold = float(os.getenv("SCRFD_THRESHOLD", "0.5"))
        detections, landmarks = self.forward(img, threshold)

        resp = []
        for detection, landmark in zip(detections, landmarks):
            x1, y1, x2, y2, score = detection
            # keypoints are ordered as eye, eye, nose, mouth corner, mouth corner from the
            # left side of the image, the first one is the right eye of the person
            facial_area = FacialAreaRegion(
                x=int(x1),
                y=int(y1),
                w=int(x2 - x1),
                h=int(y2 - y1),
                right_eye=(int(landmark[0][0]), int(landmark[0][1])),
                left_eye=(int(landmark[1][0]), int(landmark[1][1])),
                nose=(int(landmark[2][0]), int(landmark[2][1])),
                mouth_right=(int(landmark[3][0]), int(landmark[3][1])),
                mouth_left=(int(landmark[4][0]), int(landmark[4][1])),
                confidence=min(max(0.0, float(score)), 1.0),
            )
            resp.append(facial_area)
        return resp

    def forward(self, img: NDArray[Any], threshold: float) -> Tuple[NDArray[Any], NDArray[Any]]:
        """
        Run the graph and decode its outputs as insightface's SCRFD.detect does
        Args:
            img (np.ndarray): pre-loaded image in BGR
            threshold (float): minimum score of the detections to keep
        Returns:
            detections (np.ndarray): (n, 5) shaped x1, y1, x2, y2, score rows
            landmarks (np.ndarray): (n, 5, 2) shaped facial landmarks
        """
        height, width = img.shape[0], img.shape[1]

        # resize keeping the aspect ratio and zero pad bottom and right sides
        if height / width > 1:
            new_height, new_width = INPUT_SIZE, int(INPUT_SIZE * width / height)
        else:
            new_height, new_width = int(INPUT_SIZE * height / width), INPUT_SIZE
        new_height, new_width = max(new_height, 1), max(new_width, 1)
        det_scale = new_height / height
        padded = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        padded[:new_height, :new_width] = cv2.resize(img, (new_width, new_height))

        # BGR to RGB, normalize and channels last to channels first as cv2.dnn.blobFromImage
        blob = (padded[..., ::-1].astype(np.float32) - INPUT_MEAN) / INPUT_STD
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[np.newaxis])

        input_name = self.model.get_inputs()[0].name
        outputs = self.model.run(None, {input_name: blob})

        # outputs are scores, boxes and keypoints for each stride in that order
        num_strides = len(STRIDES)
        scores_list, boxes_list, kps_list = [], [], []
        for idx, stride in enumerate(STRIDES):
            scores = outputs[idx].reshape(-1)
            bbox_preds = outputs[idx + num_strides].reshape(-1, 4) * stride
            kps_preds = outputs[idx + num_strides * 2].reshape(-1, 10) * stride

            rows, cols = INPUT_SIZE // stride, INPUT_SIZE // stride
            # anchor centers in x, y order, each one repeated for its anchors
            ys, xs = np.mgrid[:rows, :cols]
            grid = (np.stack([xs, ys], axis=-1) * stride).reshape(-1, 2).astype(np.float32)
            centers = np.repeat(grid, NUM_ANCHORS, axis=0)

            keep = np.where(scores >= threshold)[0]
            scores_list.append(scores[keep])
            boxes_list.append(distance2bbox(centers[keep], bbox_preds[keep]))
            kps_list.append(distance2kps(centers[keep], kps_preds[keep]))

        scores = np.concatenate(scores_list)
        boxes = np.concatenate(boxes_list) / det_scale
        kps = np.concatenate(kps_list) / det_scale

        order = scores.argsort()[::-1]
        detections = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32)[order]
        kps = kps[order]

        kept = nms(detections, NMS_THRESHOLD)
        return detections[kept], kps[kept].reshape(-1, 5, 2)


def distance2bbox(points: NDArray[Any], distance: NDArray[Any]) -> NDArray[Any]:
    """
    Decode distances from anchor centers to the box sides into x1, y1, x2, y2 boxes
    """
    return np.stack(
        [
            points[:, 0] - distance[:, 0],
            points[:, 1] - distance[:, 1],
            points[:, 0] + distance[:, 2],
            points[:, 1] + distance[:, 3],
        ],
        axis=-1,
    )


def distance2kps(points: NDArray[Any], distance: NDArray[Any]) -> NDArray[Any]:
    """
    Decode offsets from anchor centers into 5 (x, y) keypoints
    """
    return cast(NDArray[Any], distance + np.tile(points, (1, 5)))


def nms(detections: NDArray[Any], threshold: float) -> List[int]:
    """
    Greedy non maximum suppression over score sorted x1, y1, x2, y2, score rows
    """
    x1, y1, x2, y2 = detections[:, 0], detections[:, 1], detections[:, 2], detections[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order: NDArray[Any] = np.arange(detections.shape[0])

    keep: List[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= threshold)[0] + 1]
    return keep
