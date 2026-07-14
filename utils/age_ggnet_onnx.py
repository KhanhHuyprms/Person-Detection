#utils/age_ggnet_onnx.py
import cv2
import numpy as np
import os
import sys
import onnxruntime as ort

# Import config để lấy đường dẫn
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

try:
    import config
except ImportError:
    print("❌ Không tìm thấy file config.")
    config = None

class AgeEstimatorGGNet:
    def __init__(self):
        # 1. Lấy đường dẫn từ Config
        self.model_path = getattr(config, 'AGE_RACE_MODEL_GGNET_ONNX_PATH', None)
        
        # Nhãn tuổi theo yêu cầu của bạn (7 lớp)
        self.age_labels = ["0-10", "11-19", "20-30", "31-40", "41-50", "50-69", "70+"]
        
        self.session = None
        self.input_name = None
        
        # Load Model
        self._load_model()

    def _load_model(self):
        if not self.model_path or not os.path.exists(self.model_path):
            print(f"❌ [Age-GGNet] Không tìm thấy model tại: {self.model_path}")
            return

        try:
            # Khởi tạo ONNX Session (Ưu tiên GPU nếu có)
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.session = ort.InferenceSession(self.model_path, providers=providers)
            
            # Lấy tên input node (để truyền dữ liệu vào cho đúng)
            self.input_name = self.session.get_inputs()[0].name
            print(f"✅ [Age-GGNet] Đã load thành công: {os.path.basename(self.model_path)}")
        except Exception as e:
            print(f"❌ [Age-GGNet] Lỗi khi load ONNX: {e}")
            self.session = None

    def predict(self, face_image):
        """
        Dự đoán tuổi từ ảnh khuôn mặt.
        Input: cv2 image (BGR)
        Output: string label (VD: "20-30")
        """
        if self.session is None or face_image is None or face_image.size == 0:
            return None

        try:
            # 1. Preprocessing cho GoogleNet
            # Resize về 224x224
            img = cv2.resize(face_image, (224, 224))
            
            # Chuyển sang float32
            img = img.astype(np.float32)
            
            # GoogleNet thường dùng Mean Subtraction (ImageNet mean)
            # Mean BGR: [104, 117, 123]
            img[:, :, 0] -= 104
            img[:, :, 1] -= 117
            img[:, :, 2] -= 123
            
            # Chuyển Channel-First: (H, W, C) -> (C, H, W)
            img = img.transpose(2, 0, 1)
            
            # Thêm Batch Dimension: (1, C, H, W)
            img = np.expand_dims(img, axis=0)

            # 2. Inference
            outputs = self.session.run(None, {self.input_name: img})
            
            # 3. Xử lý kết quả
            scores = outputs[0][0] # Lấy mảng xác suất
            max_idx = np.argmax(scores) # Lấy index có điểm cao nhất
            
            # Map sang nhãn
            if 0 <= max_idx < len(self.age_labels):
                return self.age_labels[max_idx]
            else:
                return "Unknown"

        except Exception as e:
            # print(f"⚠️ [Age-GGNet] Lỗi predict: {e}")
            return None