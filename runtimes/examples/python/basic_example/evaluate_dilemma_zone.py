"""
Evaluate the stopline and traffic_light models on the validation subsets in dataset/validation.

Uses the same metrics as the training project, so results are comparable with its records:
  stopline      : pixel IoU, and images with at least 16 stop line pixels (1,424 images)
  traffic_light : class agnostic 1:1 matching at score >= 0.3 and IoU >= 0.5 (1,896 images)

  python3 evaluate_dilemma_zone.py --models traffic_light --disable_tidl_offload   # float
  python3 evaluate_dilemma_zone.py --models traffic_light                          # quantized
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np
import yaml
from PIL import Image

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(CURR_DIR, '../../../tidl_wrapper/python'))
sys.path.append(os.path.join(CURR_DIR, '../utils'))
from onnxrt.onnxrt_wrapper import ONNXRT
from post_process.post_process_detection import PostProcessDetection
from pre_process.pre_process import PreProcess

DATA = os.path.join(CURR_DIR, '../../../../dataset/validation')


class StoplineEvaluator:
    """Classes: 0 background, 1 stop line, 2 crosswalk, 255 ignored"""
    MIN_PIXELS = 16

    def __init__(self, info):
        with open(os.path.join(DATA, 'stopline/val_step5.jsonl'), encoding='utf-8') as f:
            self.samples = [json.loads(line) for line in f]
        self.confusion = np.zeros((3, 3), np.int64)
        self.count = collections.Counter()

    def image_path(self, sample):
        return os.path.join(DATA, 'stopline', sample['image'])

    def add(self, sample, outputs):
        truth = np.array(Image.open(os.path.join(DATA, 'stopline', sample['mask'])), np.int64)
        pred = outputs['logits'][0].argmax(axis=0)
        valid = truth != 255
        self.confusion += np.bincount(truth[valid] * 3 + pred[valid], minlength=9).reshape(3, 3)
        found = int(((pred == 1) & valid).sum() >= self.MIN_PIXELS)
        if (truth == 1).any():
            self.count.update(positive_images=1, detected=found)
        else:
            self.count.update(negative_images=1, false_alarms=found)

    def report(self):
        c = self.confusion
        iou = np.diag(c) / np.maximum(c.sum(axis=0) + c.sum(axis=1) - np.diag(c), 1)
        return {'stop_line_iou': round(iou[1], 4), 'crosswalk_iou': round(iou[2], 4), **self.count}


class TrafficLightEvaluator:
    PRIMARY = ('red', 'yellow', 'green')

    def __init__(self, info):
        with open(os.path.join(DATA, 'traffic_light/val_step3.json'), encoding='utf-8') as f:
            doc = json.load(f)
        self.samples = doc['images']
        self.names = [c['name'] for c in sorted(doc['categories'], key=lambda c: c['id'])]
        if self.names != info['post_process_info']['labels']:
            raise ValueError("[ERROR] Class names of the config and the annotations differ")
        self.truth = collections.defaultdict(list)
        self.ignore = collections.defaultdict(list)
        ids = {c['id']: c['name'] for c in doc['categories']}
        for a in doc['annotations']:
            x, y, w, h = a['bbox']
            box = np.array([x, y, x + w, y + h])
            if a.get('iscrowd'):
                self.ignore[a['image_id']].append(box)
            else:
                self.truth[a['image_id']].append((box, ids[a['category_id']]))
        self.decoder = PostProcessDetection(info['post_process_info'])
        self.total = collections.Counter()
        self.found = collections.Counter()
        self.correct = collections.Counter()
        self.false = collections.Counter()

    def image_path(self, sample):
        return os.path.join(DATA, 'traffic_light/images', sample['file_name'])

    @staticmethod
    def iou(a, b):
        inter = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
        return inter / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - inter)

    def add(self, sample, outputs):
        truth = list(self.truth[sample['id']])
        self.total.update(state for _, state in truth)
        for row in self.decoder._decode_yolox([outputs[k][0] for k in ('p8', 'p16', 'p32')], sample['width']):
            box, state = row[:4], self.names[int(row[5])]
            ious = [self.iou(box, t) for t, _ in truth]
            if ious and max(ious) >= 0.5:
                _, true_state = truth.pop(int(np.argmax(ious)))
                self.found[true_state] += 1
                self.correct[true_state] += state == true_state
            elif not any(self.iou(box, t) >= 0.5 for t in self.ignore[sample['id']]):
                self.false[state] += 1

    def report(self):
        total, found, correct = (sum(c[s] for s in self.PRIMARY) for c in (self.total, self.found, self.correct))
        return {'location_recall': round(found / max(total, 1), 4), 'joint_recall': round(correct / max(total, 1), 4),
                'false_detections': sum(self.false.values()),
                'per_state': {s: {'truth': self.total[s], 'found': self.found[s], 'correct': self.correct[s],
                                  'false_detections': self.false[s]} for s in self.names}}


def evaluate(model, info, offload, limit):
    evaluator = (TrafficLightEvaluator if model.startswith('traffic_light') else StoplineEvaluator)(info)
    samples = evaluator.samples[:limit]
    session = ONNXRT(model_path=os.path.join(CURR_DIR, info['path']), tidl_offload=offload)
    session.create_infer(options={'artifacts_folder': os.path.join(CURR_DIR, '../../model-artifacts', model, 'artifacts'),
                                  'debug_level': 0})
    pre_process = PreProcess.create_pre_process('basic', params=info['pre_process_info'])
    name = session.input_details[0].name
    start = time.time()
    for i, sample in enumerate(samples, 1):
        image = np.asarray(Image.open(evaluator.image_path(sample)).convert('RGB'), np.float32)
        data = image.transpose(2, 0, 1)[None].copy()
        if list(data.shape) != list(session.input_details[0].shape):
            raise ValueError(f"[ERROR] Unexpected image size {data.shape}: {sample}")
        evaluator.add(sample, session.run_infer({name: pre_process.process(data, 'NCHW')}))
        if i % 100 == 0 or i == len(samples):
            print(f"[{model}] {i}/{len(samples)} ({time.time() - start:.0f}s)", flush=True)
    return {'model': model, 'mode': 'offload' if offload else 'float', 'images': len(samples), **evaluator.report()}


def main():
    parser = argparse.ArgumentParser(description='Evaluate stopline and traffic_light models')
    parser.add_argument('-m', '--models', nargs='+', required=True, help='Model keys in custom_config.yaml')
    parser.add_argument('-d', '--disable_tidl_offload', action='store_true', help='Evaluate the float model on CPU')
    parser.add_argument('-l', '--limit', type=int, help='Evaluate only the first N images')
    args = parser.parse_args()
    with open(os.path.join(CURR_DIR, 'custom_config.yaml')) as f:
        config = yaml.safe_load(f)['models']
    for model in args.models:
        report = evaluate(model, config[model], not args.disable_tidl_offload, args.limit)
        text = json.dumps(report, indent=2, ensure_ascii=False)
        print(text)
        suffix = f"_first{args.limit}" if args.limit else ""
        path = os.path.join(CURR_DIR, 'outputs', f"eval_{model}_{report['mode']}{suffix}.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            f.write(text + '\n')


if __name__ == '__main__':
    main()
