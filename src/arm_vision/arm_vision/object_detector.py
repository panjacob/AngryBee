"""Open-vocabulary object detection with Ultralytics YOLO-World (or YOLOE).

COCO-trained YOLO has no "kiwi" class, so a text-promptable model is used: the class list is set
from plain words (prompts), e.g. ["kiwi", "kiwi fruit"]. All prompts of one target count as that
target. The first run downloads the weights (and the CLIP text encoder) to the Ultralytics cache.
"""

from dataclasses import dataclass


@dataclass
class Detection:
    label: str
    score: float
    box: tuple  # x1, y1, x2, y2 px

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def width(self):
        return self.box[2] - self.box[0]

    @property
    def height(self):
        return self.box[3] - self.box[1]


class OpenVocabDetector:

    def __init__(self, model='yolov8s-worldv2.pt', prompts=('kiwi',), confidence=0.15,
                 image_size=320, device='cpu'):
        from ultralytics import YOLO  # heavy import, only when a detector is created

        self.prompts = [p for p in prompts if p]
        if not self.prompts:
            raise ValueError('at least one prompt is needed')
        self.model = YOLO(model)
        if hasattr(self.model, 'set_classes'):
            self.model.set_classes(self.prompts)
        self.confidence = confidence
        self.image_size = image_size
        self.device = device

    def detect(self, bgr):
        result = self.model.predict(bgr, conf=self.confidence, imgsz=self.image_size,
                                    device=self.device, verbose=False)[0]
        names = result.names
        detections = []
        for box, score, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                   result.boxes.cls.tolist()):
            detections.append(Detection(names[int(cls)], float(score), tuple(box)))
        detections.sort(key=lambda d: d.score, reverse=True)
        return detections


def pick_target(detections, previous=None, min_score=0.0):
    """Best detection; close to the previous target when tracking, so the arm does not switch
    between two kiwis."""
    candidates = [d for d in detections if d.score >= min_score]
    if not candidates:
        return None
    if previous is None:
        return candidates[0]
    px, py = previous.center
    scale = max(previous.width, previous.height, 1.0)
    return min(candidates, key=lambda d: ((d.center[0] - px) ** 2 + (d.center[1] - py) ** 2) ** 0.5
               / scale - d.score)
