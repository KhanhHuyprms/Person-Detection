
import cv2
import zmq
import numpy as np
import logging
import time

# --- Cấu hình logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Webcam config (Tối ưu cho real-time smooth) ---
WEBCAM_INDEX = 1  # Đổi thành 1 nếu laptop có nhiều camera
FRAME_SIZE = (1280, 720)
FRAME_RATE = 24  # 24 FPS cho độ mượt tối đa, skip logic sẽ lọc xuống 6-8 FPS

# --- ZMQ config ---
context = zmq.Context()
socket = context.socket(zmq.PUB)
socket.setsockopt(zmq.CONFLATE, 1)
socket.bind("tcp://0.0.0.0:5556")

def main_loop():
    cap = None
    frame_count = 0
    try:
        # --- Camera setup ---
        cap = cv2.VideoCapture(WEBCAM_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_SIZE[1])
        cap.set(cv2.CAP_PROP_FPS, FRAME_RATE)
        logger.info(f"ZMQ Video Stream started on tcp://0.0.0.0:5556 at {FRAME_RATE} FPS (webcam)")
        
        while True:
            # 1. Đọc frame
            ret, frame = cap.read()
            if not ret:
                logger.warning("Không lấy được frame từ webcam!")
                time.sleep(0.1)
                continue

            frame_count += 1

            # 2. Nén JPEG (giữ quality 85% cho chất lượng tốt)
            ret2, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ret2:
                # 3. Gửi qua ZMQ
                socket.send(buffer)

            # 4. FPS control - ĐẢM BẢO ổn định 24 FPS
            time.sleep(1.0 / FRAME_RATE)
            
            # Debug: Log mỗi 100 frames
            if frame_count % 100 == 0:
                logger.info(f"Camera sent {frame_count} frames @ {FRAME_RATE} FPS")

    except KeyboardInterrupt:
        logger.info("Stopping...")
    except Exception as e:
        logger.error(f"Error: {e}")
    finally:
        if cap is not None:
            cap.release()
        socket.close()
        context.term()

if __name__ == "__main__":
    main_loop()
