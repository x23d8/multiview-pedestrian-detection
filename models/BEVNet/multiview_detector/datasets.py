"""WaveTrack / Wildtrack / MultiviewX for BEVNet: cameras (metres), labelled frames, ground positions.

The camera models match the realtime demo (MVPD_Demo/realtime_demo/datasets.py), so the projection grids used
in training are the ones the demo computes at inference. Split and drop labels follow the other models of this
repository: frame id < num_frame * train_ratio is train (WaveTrack 80/20, Wildtrack/MultiviewX 90/10), and train
labels come from drop_annotations/<drop|frame_drop>_XX when a drop ratio is set.
"""
import json
import os
from xml.etree import ElementTree

import cv2
import numpy as np

from multiview_detector.utils.calib import Camera, Roi, load_calibration

# key -> folder-name hint, number of cameras, num_frame, train ratio, image name digits, ROI (m), label cell (m)
META = {
    'wavetrack': dict(cams=5, num_frame=26071, train_ratio=0.8, digits=8),
    'wildtrack': dict(cams=7, num_frame=2000, train_ratio=0.9, digits=8),
    'multiviewx': dict(cams=6, num_frame=400, train_ratio=0.9, digits=4),
}
# Benchmarks: calibration file names, intrinsic folder, extrinsic unit (-> m), ROI bounds (m)
BENCHMARKS = {
    'wildtrack': (('CVLab1', 'CVLab2', 'CVLab3', 'CVLab4', 'IDIAP1', 'IDIAP2', 'IDIAP3'),
                  'intrinsic_zero', .01, (-3, -9, 9, 27)),
    'multiviewx': (tuple(f'Camera{k}' for k in range(1, 7)), 'intrinsic', 1, (0, 0, 25, 16)),
}
CELL = 0.025          # positionID cell size (m) of every dataset
WAVETRACK_WIDTH = 313  # WaveTrack positionID = col + row * 313


def _read_nodes(path, *names):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    try:
        return [storage.getNode(name).mat() for name in names]
    finally:
        storage.release()


def benchmark_cameras(key, root):
    names, intrinsics, unit, bounds = BENCHMARKS[key]
    x0, y0, x1, y1 = bounds
    ground_center = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.])
    cams = []
    for i, name in enumerate(names, 1):
        K, dist = _read_nodes(os.path.join(root, 'calibrations', intrinsics, f'intr_{name}.xml'),
                              'camera_matrix', 'distortion_coefficients')
        extr = os.path.join(root, 'calibrations', 'extrinsic', f'extr_{name}.xml')
        if key == 'wildtrack':
            tree = ElementTree.parse(extr)
            rvec, tvec = [np.fromstring(tree.findtext(node + '/data') or tree.findtext(node) or '', dtype=float, sep=' ')
                          for node in ('rvec', 'tvec')]
        else:
            rvec, tvec = _read_nodes(extr, 'rvec', 'tvec')
        depth_sign = 1
        if key == 'multiviewx':
            # The released XMLs put the ground in the negative camera-Z half-space (same rule as the demo).
            rotation, _ = cv2.Rodrigues(rvec)
            if rotation[2] @ ground_center + np.ravel(tvec)[2] < 0:
                depth_sign = -1
        distortion = dist if key == 'multiviewx' and dist is not None else np.zeros(5)
        cams.append(Camera(dict(name=f'Cam{i}', image_size=(1920, 1080), camera_matrix=K, dist_coeffs=distortion,
                                rvec=rvec, tvec_m=np.ravel(tvec) * unit, depth_sign=depth_sign)))
    return cams, Roi(*bounds, CELL)


class MultiviewDataset:
    """Frames of one dataset root. `labels(frame)` -> (people (n, 2) in metres, per-camera boxes)."""

    def __init__(self, key, root):
        if key not in META:
            raise ValueError(f'dataset must be one of {list(META)}')
        self.key, self.root, self.meta = key, root, META[key]
        if key == 'wavetrack':
            cams, self.roi, _ = load_calibration(os.path.join(root, 'calibrations', 'calibration.json'))
            self.cams = sorted(cams, key=lambda cam: int(cam.name[3:]))
        else:
            self.cams, self.roi = benchmark_cameras(key, root)
        if len(self.cams) != self.meta['cams']:
            raise ValueError(f'{key}: expected {self.meta["cams"]} cameras, found {len(self.cams)}')
        self.cutoff = int(self.meta['num_frame'] * self.meta['train_ratio'])
        annotations = os.path.join(root, 'annotations_positions')
        # annotation names differ from image names (MultiviewX: 00000.json, C1/0000.png)
        self.names = {int(f[:-5]): f for f in os.listdir(annotations) if f.endswith('.json') and f[:-5].isdigit()}
        self.frames = [f for f in sorted(self.names)
                       if all(os.path.isfile(self.image_path(c, f)) for c in range(len(self.cams)))]
        if not self.frames:
            raise ValueError(f'no frame of {root} has both annotations and images for every camera')

    def image_path(self, cam, frame):
        return os.path.join(self.root, 'Image_subsets', f'C{cam + 1}', f'{frame:0{self.meta["digits"]}d}.png')

    def position(self, person):
        if person.get('position_m') is not None:      # WaveTrackNew export (the label tool's authority)
            return [float(v) for v in person['position_m'][:2]]
        pos = int(person['positionID'])
        if self.key == 'wavetrack':
            return [(pos % WAVETRACK_WIDTH) * CELL, (pos // WAVETRACK_WIDTH) * CELL]
        if self.key == 'wildtrack':
            return [-3.0 + (pos % 480) * CELL, -9.0 + (pos // 480) * CELL]
        return [(pos % 1000) * CELL, (pos // 1000) * CELL]

    def split(self, train, drop_ratio=0, drop_mode='instance'):
        """[(frame, annotation file)] of the train or test split; train uses the drop labels when set."""
        frames = [f for f in self.frames if (f < self.cutoff) == train]
        folder = os.path.join(self.root, 'annotations_positions')
        if train and drop_ratio:
            prefix = 'frame_drop' if drop_mode == 'frame' else 'drop'
            folder = os.path.join(self.root, 'drop_annotations', f'{prefix}_{drop_ratio}', 'annotations_positions')
            if not os.path.isdir(folder):
                raise FileNotFoundError(f'missing drop labels {folder}: run data_tools/simulate_dropped_annotations.py')
        items = [(f, os.path.join(folder, self.names[f])) for f in frames]
        return [(f, path) for f, path in items if os.path.isfile(path)]   # frame drop: missing file = no label

    def labels(self, path):
        with open(path, encoding='utf-8') as stream:
            people = json.load(stream)
        positions = np.array([self.position(p) for p in people], np.float64).reshape(-1, 2)
        boxes = [[] for _ in self.cams]   # per camera: (xmin, ymin, xmax, ymax) in original pixels
        for person in people:
            for view in person.get('views', []):
                box = [view['xmin'], view['ymin'], view['xmax'], view['ymax']]
                if view['viewNum'] < len(self.cams) and box[0] >= 0 and box[2] > box[0] and box[3] > box[1]:
                    boxes[view['viewNum']].append(box)
        return positions, boxes
