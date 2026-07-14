# utils/focus_quality_checker.py
import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

class FocusQualityChecker:
    """
    Kiểm tra chất lượng lấy nét của camera trước khi chốt ID
    """
    
    def __init__(self, 
                 min_face_sharpness=40,  # Laplacian variance tối thiểu cho face
                 min_body_sharpness=30,   # Laplacian variance tối thiểu cho body
                 min_face_size=50,        # Kích thước face tối thiểu (pixels)
                 min_body_area=10000):    # Diện tích body tối thiểu
        
        self.min_face_sharpness = min_face_sharpness
        self.min_body_sharpness = min_body_sharpness
        self.min_face_size = min_face_size
        self.min_body_area = min_body_area
    
    def check_face_focus(self, face_crop):
        """
        Kiểm tra độ nét của khuôn mặt
        
        Returns:
            (is_focused, sharpness_score, reason)
        """
        try:
            if face_crop is None or face_crop.size == 0:
                return False, 0.0, "Empty face crop"
            
            h, w = face_crop.shape[:2]
            
            # Check minimum size
            if h < self.min_face_size or w < self.min_face_size:
                return False, 0.0, f"Face too small ({w}x{h})"
            
            # Convert to grayscale
            if len(face_crop.shape) == 3:
                gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            else:
                gray = face_crop
            
            # Calculate sharpness (Laplacian variance)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            sharpness = laplacian.var()
            
            is_focused = sharpness >= self.min_face_sharpness
            
            reason = "In focus" if is_focused else f"Out of focus ({sharpness:.1f} < {self.min_face_sharpness})"
            
            return is_focused, sharpness, reason
            
        except Exception as e:
            logger.error(f"❌ Face focus check error: {e}")
            return False, 0.0, f"Error: {str(e)}"
    
    def check_body_focus(self, body_crop, bbox_area):
        """
        Kiểm tra độ nét của toàn thân
        
        Returns:
            (is_focused, sharpness_score, reason)
        """
        try:
            if body_crop is None or body_crop.size == 0:
                 return False, 0.0, "Empty body crop"
            
            gray = cv2.cvtColor(body_crop, cv2.COLOR_BGR2GRAY) if len(body_crop.shape) == 3 else body_crop
            
            # 1. Laplacian variance
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # 2. Sobel (edge detection) - tổng edge
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            edge_sum = np.sqrt(sobelx**2 + sobely**2).sum()
            
            # 3. Brightness
            brightness = np.mean(gray)
            
            # 4. Contrast
            contrast = np.std(gray)
            
            # 🔥 COMPOSITE SCORE thay vì chỉ dùng Laplacian
            score = (
                min(laplacian_var / 30, 1.0) * 0.3 +      # 30% Laplacian
                min(edge_sum / (gray.size * 10), 1.0) * 0.3 +  # 30% Edge
                min(brightness / 150, 1.0) * 0.2 +        # 20% Brightness
                min(contrast / 50, 1.0) * 0.2              # 20% Contrast
            )
            
            # Adaptive threshold
            if bbox_area > 80000:
                threshold = 0.45
            elif bbox_area > 40000:
                threshold = 0.35
            else:
                threshold = 0.25
            
            is_focused = score >= threshold
            
            return is_focused, score * 100, f"Score: {score:.2f}"
            
        except Exception as e:
            logger.error(f"❌ Body focus check error: {e}")
            return False, 0.0, f"Error: {str(e)}"
    
    def check_combined_quality(self, face_crop, body_crop, bbox_area):
        """
        Kiểm tra tổng hợp cả face và body
        
        Returns:
            {
                'is_good_enough': bool,
                'face_focused': bool,
                'body_focused': bool,
                'face_sharpness': float,
                'body_sharpness': float,
                'reason': str
            }
        """
        face_ok, face_sharp, face_reason = self.check_face_focus(face_crop)
        body_ok, body_sharp, body_reason = self.check_body_focus(body_crop, bbox_area)
        
        # Ưu tiên face hơn body
        if face_ok:
            is_good = True
            reason = "Face in focus"
        elif body_ok and bbox_area > 50000:
            # Chấp nhận body tốt nếu người đứng gần
            is_good = True
            reason = "Body in focus (near distance)"
        else:
            is_good = False
            reasons = []
            if not face_ok:
                reasons.append(face_reason)
            if not body_ok:
                reasons.append(body_reason)
            reason = " | ".join(reasons)
        
        return {
            'is_good_enough': is_good,
            'face_focused': face_ok,
            'body_focused': body_ok,
            'face_sharpness': face_sharp,
            'body_sharpness': body_sharp,
            'reason': reason
        }