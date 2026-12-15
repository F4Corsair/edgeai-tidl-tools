import os
import sys
import numpy as np
from typing import Dict, List, Tuple, Union, Optional, Any
import PIL
from PIL import Image, ImageFont, ImageDraw, ImageEnhance
curr_dir = os.path.abspath(os.path.dirname(__file__))
sys.path.append(curr_dir)
import post_process_utils

class PostProcessDetection():
    """
    Post Process for Object Detection
    """
    def __init__(self, params: Dict):
        """
        Initialize the Object Detection Post Process
        
        Args:
            params (Dict): Post process parameters
        """
        self.framework = params.get('framework', None)
        self.od_type = params.get('od_type', None)
        self.label_names = []
        if self.framework in ('yolo', 'yolox_raw') and params.get('labels'):
            # Either a list of names or the path of a text file with one name per line
            if isinstance(params['labels'], list):
                self.label_names = params['labels']
            else:
                with open(params['labels'], 'r', encoding='utf-8') as f:
                    self.label_names = [line.strip() for line in f]
        self.score_threshold = params.get('score_threshold', 0.3)
        self.nms_threshold = params.get('nms_threshold', 0.65)
        if self.framework is None and self.od_type is None:
            raise ValueError(f"[ERROR] params is missing 'framework' or 'od_type'")
        
        supported_framework = ['MMDetection', 'yolo', 'yolox_raw']
        supported_od_type = ['SSD', 'YoloV5', 'HasDetectionPostProcLayer', 'EfficientDetLite']

        if self.framework:
            self.framework = self.framework.strip()
            if self.framework != '' and self.framework not in supported_framework:
                raise ValueError(f"[ERROR] {self.framwork} self.framework is not currently supported for post processing. Supported frameworks: {', '.join(supported_framework)}")

        elif self.od_type:
            self.od_type = self.od_type.strip()
            if self.od_type != '' and self.od_type not in supported_od_type:
                raise ValueError(f"[ERROR] {self.od_type} self.od_type is not currently supported for post processing. Supported od_type: {', '.join(supported_od_type)}")
    
    def process(self, input: Image, outputs: np.ndarray, batch: int) -> (str, Image):
        """
        Execute post processing on the image
        
        Args:
            input (Image): Input image to do post-processing on
            outputs (np.ndarray): Inference outputs
            batch (int): Output batch to pick from
            
        Returns:
            str: Detected bound boxes and confidence in "conf - [xmin, ymin, xmax, ymax]" format"
            Image: Post Processed output image with detection box overlayed
        """
        
        img = input.convert("RGBA")
        draw = ImageDraw.Draw(img)
        detections = ""

        # MMDetection
        if self.framework == "MMDetection":
            outputs = [np.squeeze(output_i) for output_i in outputs]
            if len(outputs[0].shape) == 2:
                num_boxes = int(outputs[0].shape[0])
                for i in range(num_boxes):
                    conf = outputs[0][i][4]
                    xmin = int(outputs[0][i][0])
                    ymin = int(outputs[0][i][1])
                    xmax = int(outputs[0][i][2])
                    ymax = int(outputs[0][i][3])
                    label = int(outputs[1][i])
                    if conf > 0.3:
                        color = post_process_utils.COLORS_LIST[label % len(post_process_utils.COLORS_LIST)]
                        draw.rectangle(((xmin, ymin), (xmax, ymax)), outline=color, width=2)
                        detections += f"{conf:.3f} - [{xmin, ymin, xmax, ymax}]\n"

            elif len(outputs[0].shape) == 1:
                num_boxes = 1
                for i in range(num_boxes):
                    conf = outputs[i][4]
                    xmin = int(outputs[i][0])
                    ymin = int(outputs[i][1])
                    xmax = int(outputs[i][2])
                    ymax = int(outputs[i][3])
                    label = int(outputs[i])
                    if conf > 0.3:
                        color = post_process_utils.COLORS_LIST[label % len(post_process_utils.COLORS_LIST)]
                        draw.rectangle(((xmin, ymin), (xmax, ymax)), outline=color, width=2)
                        detections += f"{conf:.3f} - [{xmin, ymin, xmax, ymax}]\n"
        
        # yolo: single output with rows of [xmin, ymin, xmax, ymax, conf, label]
        # yolox_raw: YOLOX head outputs without box decoding and NMS
        elif self.framework in ("yolo", "yolox_raw"):
            if self.framework == "yolo":
                rows = np.reshape(outputs[0], (-1, 6))
                rows = rows[rows[:, 4] > 0.3]
            else:
                rows = self._decode_yolox([output_i[batch] for output_i in outputs], img.width)
            for xmin, ymin, xmax, ymax, conf, label in rows:
                xmin, ymin, xmax, ymax, label = (int(v) for v in (xmin, ymin, xmax, ymax, label))
                name = self.label_names[label] if label < len(self.label_names) else str(label)
                color = post_process_utils.COLORS_LIST[label % len(post_process_utils.COLORS_LIST)]
                draw.rectangle(((xmin, ymin), (xmax, ymax)), outline=color, width=2)
                draw.text((xmin, ymin - 1), name, fill=color)
                detections += f"{conf:.3f} - [{xmin, ymin, xmax, ymax}], label: {name}\n"

        # SSD
        elif self.od_type == "SSD":
            outputs = [np.squeeze(output_i) for output_i in outputs]
            num_boxes = int(outputs[0].shape[0])
            for i in range(num_boxes):
                conf = outputs[2][i]
                xmin = int(outputs[0][i][0] * img.width)
                ymin = int(outputs[0][i][1] * img.height)
                xmax = int(outputs[0][i][2] * img.width)
                ymax = int(outputs[0][i][3] * img.height)
                label = int(outputs[1][i])
                if conf > 0.3:
                    color = post_process_utils.COLORS_LIST[label % len(post_process_utils.COLORS_LIST)]
                    draw.rectangle(((xmin, ymin), (xmax, ymax)), outline=color, width=2)
                    detections += f"{conf:.3f} - [{xmin, ymin, xmax, ymax}]\n"
        # YoloV5
        elif self.od_type == "YoloV5":
            outputs = [np.squeeze(output_i) for output_i in outputs]
            num_boxes = int(outputs[0].shape[0])
            for i in range(num_boxes):
                conf = outputs[0][i][4]
                xmin = int(outputs[0][i][0])
                ymin = int(outputs[0][i][1])
                xmax = int(outputs[0][i][2])
                ymax = int(outputs[0][i][3])
                label = int(outputs[0][i][5])
                if conf > 0.3:
                    color = post_process_utils.COLORS_LIST[label % len(post_process_utils.COLORS_LIST)]
                    draw.rectangle(((xmin, ymin), (xmax, ymax)), outline=color, width=2)
                    detections += f"{conf:.3f} - [{xmin, ymin, xmax, ymax}]\n"

        # Model has detection post processing layer
        elif self.od_type == "HasDetectionPostProcLayer":
            for i in range(int(outputs[3][0])):
                conf = outputs[2][0][i]
                ymin = int(outputs[0][0][i][0] * img.height)
                xmin = int(outputs[0][0][i][1] * img.width)
                ymax = int(outputs[0][0][i][2] * img.height)
                xmax = int(outputs[0][0][i][3] * img.width)
                label = int(outputs[1][0][i])
                if conf > 0.3:
                    color = post_process_utils.COLORS_LIST[label % len(post_process_utils.COLORS_LIST)]
                    draw.rectangle(((xmin,ymin), (xmax,ymax)), outline=color, width=2)
                    detections += f"{conf:.3f} - [{xmin, ymin, xmax, ymax}]\n"

        # Model does not have detection post processing layer
        elif self.od_type == "EfficientDetLite":
            for i in range(int(outputs[0].shape[1])):
                conf = outputs[0][0][i][5]
                ymin = int(outputs[0][0][i][1])
                xmin = int(outputs[0][0][i][2])
                ymax = int(outputs[0][0][i][3])
                xmax = int(outputs[0][0][i][4])
                label = int(outputs[0][0][i][6])
                if conf > 0.3:
                    color = post_process_utils.COLORS_LIST[label % len(post_process_utils.COLORS_LIST)]
                    draw.rectangle(((xmin, ymin), (xmax, ymax)), outline=color, width=2)
                    detections += f"{conf:.3f} - [{xmin, ymin, xmax, ymax}]\n"

        img = img.convert("RGB")
        return detections, img

    def _decode_yolox(self, outputs: List[np.ndarray], input_width: int) -> np.ndarray:
        """
        Decode raw YOLOX heads and apply class agnostic NMS

        Args:
            outputs (List[np.ndarray]): One [4 box + 1 objectness + N class, H, W] array of logits per stride
            input_width (int): Width of the model input

        Returns:
            np.ndarray: Rows of [xmin, ymin, xmax, ymax, conf, label], highest confidence first
        """
        rows = []
        for output in outputs:
            channels, height, width = output.shape
            stride = input_width / width
            pred = output.reshape(channels, -1).T
            scores = 1 / (1 + np.exp(-pred[:, 4:]))
            label = scores[:, 1:].argmax(axis=1)
            conf = scores[:, 0] * scores[:, 1:].max(axis=1)
            y, x = np.divmod(np.arange(height * width), width)
            center = (pred[:, :2] + np.stack([x, y], axis=1)) * stride
            half_size = np.exp(pred[:, 2:4]) * stride / 2
            level = np.column_stack([center - half_size, center + half_size, conf, label])
            rows.append(level[conf >= self.score_threshold])
        rows = np.concatenate(rows)
        rows = rows[np.argsort(-rows[:, 4])]

        keep = []
        while len(rows):
            best, rows = rows[0], rows[1:]
            keep.append(best)
            overlap = np.maximum(np.minimum(best[2:4], rows[:, 2:4]) - np.maximum(best[:2], rows[:, :2]), 0).prod(axis=1)
            union = (best[2:4] - best[:2]).prod() + (rows[:, 2:4] - rows[:, :2]).prod(axis=1) - overlap
            rows = rows[overlap / np.maximum(union, 1e-10) <= self.nms_threshold]
        return np.array(keep).reshape(-1, 6)
