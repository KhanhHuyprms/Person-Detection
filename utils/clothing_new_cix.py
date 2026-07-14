# utils/clothing_new_cix.py - CIX NPU variant of ClothingClassifier
# Same public API as clothing_new.py: ClothingClassifier(skin_csv_path, cix_model_path)
import cv2
import numpy as np
import csv
import os
import sys
from typing import Optional, List, Dict, Any
from collections import Counter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from utils.logging_python_orangepi import get_logger
logger = get_logger(__name__)

try:
    from utils.NOE_Engine import EngineInfer
    _LIBNOE_AVAILABLE = True
except Exception as _e:
    EngineInfer = None
    _LIBNOE_AVAILABLE = False
    logger.warning(f'[ClothingCIX] NOE_Engine / libnoe unavailable: {_e}')

CLASS_NAMES = ['Ao ngan', 'Ao dai', 'Quan ngan', 'Quan dai', 'Vay ngan', 'Vay dai']
INPUT_SIZE = (640, 640)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ClothingClassifier:
    def __init__(self, skin_csv_path, cix_model_path, min_conf=0.25,
                 sleeve_color_sim_threshold=20.0, pants_color_sim_threshold=50.0,
                 dominant_lab_threshold=18.0):
        self.min_conf = min_conf
        self.sleeve_threshold = sleeve_color_sim_threshold
        self.pants_threshold  = pants_color_sim_threshold
        self.lab_threshold    = dominant_lab_threshold
        self.cix_model_path   = cix_model_path
        self.model            = None
        self.model_load_failed = False
        self.skin_tone_palette = self._load_skin_tone_palette(skin_csv_path)
        self.SKIN_LOWER = np.array([0, 133, 77],   dtype=np.uint8)
        self.SKIN_UPPER = np.array([255, 173, 127], dtype=np.uint8)
        self.MIN_SKIN_PIXELS = 50
        logger.info(f'[ClothingCIX] init min_conf={min_conf} model={cix_model_path}')
        self._load_cix_model()

    def _load_cix_model(self):
        if not _LIBNOE_AVAILABLE:
            logger.warning('[ClothingCIX] libnoe unavailable - model disabled.')
            self.model_load_failed = True
            return
        if not os.path.exists(self.cix_model_path):
            logger.error(f'[ClothingCIX] Model not found: {self.cix_model_path}')
            self.model_load_failed = True
            return
        try:
            logger.info(f'[ClothingCIX] Loading CIX model: {self.cix_model_path}')
            self.model = EngineInfer(self.cix_model_path)
            logger.info('[ClothingCIX] CIX model loaded OK.')
        except Exception as e:
            logger.error(f'[ClothingCIX] Load error: {e}')
            self.model = None
            self.model_load_failed = True

    def _load_skin_tone_palette(self, csv_path):
        palette = []
        try:
            with open(csv_path, encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    try:
                        palette.append({'id': int(row['id']), 'bgr': (int(row['b']), int(row['g']), int(row['r']))})
                    except Exception:
                        continue
        except Exception as e:
            logger.warning(f'[ClothingCIX] skin CSV error: {e}')
        if not palette:
            palette = [{'id':1,'bgr':(145,169,210)},{'id':2,'bgr':(130,175,225)},{'id':3,'bgr':(115,155,200)}]
        return palette

    def _is_skin_color(self, bgr):
        if not bgr:
            return False
        ycrcb = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2YCrCb)[0][0]
        return bool(np.all((self.SKIN_LOWER <= ycrcb) & (ycrcb <= self.SKIN_UPPER)))

    def _extract_skin_mean(self, frame):
        if frame is None or frame.size == 0:
            return None
        try:
            ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            mask  = cv2.inRange(ycrcb, self.SKIN_LOWER, self.SKIN_UPPER)
            mask  = cv2.erode(mask, None, iterations=1)
            mask  = cv2.dilate(mask, None, iterations=1)
            pixels = frame[mask > 0]
            return None if len(pixels) < self.MIN_SKIN_PIXELS else np.mean(pixels, axis=0).astype(int).tolist()
        except Exception:
            return None

    def _find_closest_skin_tone(self, bgr):
        if not bgr:
            return None, None
        lab = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0][0].astype(float)
        best, min_dist = None, float('inf')
        for tone in self.skin_tone_palette:
            tlab = cv2.cvtColor(np.uint8([[tone['bgr']]]), cv2.COLOR_BGR2LAB)[0][0].astype(float)
            dist = np.linalg.norm(lab - tlab)
            if dist < min_dist:
                min_dist, best = dist, tone
        return (best['id'] if best else None), (best['bgr'] if best else None)

    def _dominant_color_lab(self, colors_bgr):
        if not colors_bgr or len(colors_bgr) < 3:
            return colors_bgr[0] if colors_bgr else None
        valid = [c for c in colors_bgr if 40 < sum(c) < 680]
        if len(valid) < 3:
            return valid[0] if valid else None
        clusters = []
        for c in valid:
            lab = cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2LAB)[0][0]
            clusters.append((round(int(lab[0])/10)*10, round(int(lab[1])/8)*8, round(int(lab[2])/8)*8))
        most_common = Counter(clusters).most_common(1)
        if not most_common:
            return None
        return cv2.cvtColor(np.uint8([[list(most_common[0][0])]]), cv2.COLOR_LAB2BGR)[0][0].tolist()

    def _preprocess(self, image):
        try:
            img = cv2.resize(image, INPUT_SIZE)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            img = (img - _MEAN) / _STD
            img = np.transpose(img, (2, 0, 1))
            return np.expand_dims(img, axis=0)
        except Exception as e:
            logger.error(f'[ClothingCIX] preprocess error: {e}')
            return None

    def _run_cix_inference(self, image):
        default = {'sleeve_type': 'Chua xac dinh', 'pants_type': 'Chua xac dinh'}
        if self.model is None or self.model_load_failed:
            return default
        input_tensor = self._preprocess(image)
        if input_tensor is None:
            return default
        try:
            outputs = self.model.forward([input_tensor])
        except Exception as e:
            logger.error(f'[ClothingCIX] forward error: {e}')
            return default
        if not outputs:
            return default
        sleeve_type = 'Chua xac dinh'
        pants_type  = 'Chua xac dinh'
        try:
            raw = np.array(outputs[0], dtype=np.float32)
            n = len(CLASS_NAMES)
            if raw.ndim == 1:
                scores = raw.flatten()[:n]
                idx = int(np.argmax(scores))
                if float(scores[idx]) >= self.min_conf:
                    name = CLASS_NAMES[idx].lower()
                    if 'ngan' in name and 'ao' in name: sleeve_type = 'Ao ngan'
                    elif 'dai' in name and 'ao' in name: sleeve_type = 'Ao dai'
                    if 'ngan' in name and ('quan' in name or 'vay' in name): pants_type = 'Quan ngan' if 'quan' in name else 'Vay ngan'
                    elif 'dai' in name and ('quan' in name or 'vay' in name): pants_type = 'Quan dai' if 'quan' in name else 'Vay dai'
            elif raw.ndim == 2:
                for row_s in raw[:, -n:]:
                    idx = int(np.argmax(row_s))
                    if float(row_s[idx]) < self.min_conf:
                        continue
                    name = CLASS_NAMES[idx].lower()
                    if 'ngan' in name and 'ao' in name: sleeve_type = 'Ao ngan'
                    elif 'dai' in name and 'ao' in name: sleeve_type = 'Ao dai'
                    if 'ngan' in name and ('quan' in name or 'vay' in name): pants_type = 'Quan ngan' if 'quan' in name else 'Vay ngan'
                    elif 'dai' in name and ('quan' in name or 'vay' in name): pants_type = 'Quan dai' if 'quan' in name else 'Vay dai'
        except Exception as e:
            logger.error(f'[ClothingCIX] decode error: {e}')
        return {'sleeve_type': sleeve_type, 'pants_type': pants_type}

    def classify(self, analysis_data):
        image = analysis_data.get('image')
        if image is None or (hasattr(image, 'size') and image.size == 0):
            return self._default_result()
        skin_bgr = self._extract_skin_mean(image)
        skin_id, skin_palette = self._find_closest_skin_tone(skin_bgr)
        upper_colors, lower_colors, forearm_skin_colors = [], [], []
        regional = analysis_data.get('regional_analysis') or {}
        def sl(key):
            v = regional.get(key); return v if isinstance(v, list) else []
        for item in sl('brachium_colors'):
            if isinstance(item, dict):
                bgr = item.get('bgr')
                if isinstance(bgr, list) and len(bgr)==3 and item.get('percentage',0)>5: upper_colors.append(bgr)
        for item in sl('thigh_colors'):
            if isinstance(item, dict):
                bgr = item.get('bgr')
                if isinstance(bgr, list) and len(bgr)==3 and item.get('percentage',0)>5: lower_colors.append(bgr)
        for item in sl('forearm_colors'):
            if isinstance(item, dict):
                bgr = item.get('bgr')
                if isinstance(bgr, list) and len(bgr)==3 and self._is_skin_color(bgr): forearm_skin_colors.append(bgr)
        if forearm_skin_colors:
            skin_bgr = np.mean(forearm_skin_colors, axis=0).astype(int).tolist()
            skin_id, skin_palette = self._find_closest_skin_tone(skin_bgr)
        cix_res = self._run_cix_inference(image)
        sleeve_type = cix_res.get('sleeve_type', 'Chua xac dinh')
        pants_type  = cix_res.get('pants_type',  'Chua xac dinh')
        return {
            'upper_type': sleeve_type, 'lower_type': pants_type,
            'upper_color': self._dominant_color_lab(upper_colors),
            'lower_color': self._dominant_color_lab(lower_colors),
            'skin_tone_bgr': skin_palette, 'skin_tone_id': skin_id,
            'raw_colors': {'brachium': regional.get('brachium_colors'), 'forearm': regional.get('forearm_colors'), 'thigh': regional.get('thigh_colors'), 'shin': regional.get('shin_colors')},
            'classification_details': {'sleeve': {'type': sleeve_type, 'confidence': 0.0}, 'pants': {'type': pants_type, 'confidence': 0.0}},
            'skin_flags': {'forearm_skin_detected': len(forearm_skin_colors) > 0},
        }

    def _default_result(self):
        return {'sleeve_type':'Chua xac dinh','pants_type':'Chua xac dinh',
                'upper_type':'Chua xac dinh','lower_type':'Chua xac dinh',
                'upper_color':None,'lower_color':None,'skin_tone_bgr':None,'skin_tone_id':None,
                'raw_colors':{},'classification_details':{},
                'skin_flags':{'forearm_skin_detected':False},
                'debug_info':{'color_pixels':{'brachium_count':0,'thigh_count':0,'forearm_skin_count':0}}}

    def release(self):
        if self.model:
            try:
                self.model.clean()
                logger.info('[ClothingCIX] Model released.')
            except Exception as e:
                logger.error(f'[ClothingCIX] release error: {e}')
