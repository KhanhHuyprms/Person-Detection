import time
import cv2
import queue
import threading
import asyncio
import sys
import traceback
import numpy as np
import zmq  
import json
import os
import config
from utils.profiler import ResourceProfiler
from config.vector_database import VectorDatabase_Manager
from draw import draw_tracked_objects
from core.features import Analyzer
from core.attributes import AttributesManager
from core.tracker import TrackManager
from core.cccd.recognition_new import FastCCCDRecognition, DualStreamManager, LLMSender
from utils.centerface import YuNetDetector
from collections import deque 
import logging
from skimage import transform as trans

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

try:
    from ultralytics import YOLO
except ImportError:
    print("❌ Thiếu ultralytics")
    sys.exit(1)
DEBUG_FACES_DIR = "debug_faces"  # CCCD face crops
DEBUG_ALIGNED_DIR = "debug_aligned"  # AI input faces
if not os.path.exists(DEBUG_FACES_DIR):
    os.makedirs(DEBUG_FACES_DIR)
if not os.path.exists(DEBUG_ALIGNED_DIR):
    os.makedirs(DEBUG_ALIGNED_DIR)

# ===================================================================
# ==========   🔥 PRE-DETECTION: EXTRACT + ALIGN FACE    ==========
# ===================================================================
def quick_face_extract(frame_resized, bbox_resized, frame_original, scale_x, scale_y, yunet_detector, min_confidence=0.85, debug_count=0):
    """
    🔥 FIXED VERSION: Align face 112x112 theo chuẩn InsightFace (giống align_face_224)
    
    Args:
        frame_resized: Frame 640x480 (chỉ dùng để reference)
        bbox_resized: Bbox trên frame 640x480 [x1, y1, x2, y2]
        frame_original: Frame 2K gốc từ camera (2560x1920)
        scale_x: Tỷ lệ width (2560/640 = 4.0)
        scale_y: Tỷ lệ height (1920/480 = 4.0)
        yunet_detector: YuNet face detector
        min_confidence: Ngưỡng confidence tối thiểu
        debug_count: Frame count để debug output
    """
    try:
        # 🔥 BƯỚC 1: Scale bbox từ 640x480 LÊN 2K
        x1_640, y1_640, x2_640, y2_640 = map(int, bbox_resized)
        
        x1_2k = int(x1_640 * scale_x)
        y1_2k = int(y1_640 * scale_y)
        x2_2k = int(x2_640 * scale_x)
        y2_2k = int(y2_640 * scale_y)
        
        # Clamp về giới hạn frame 2K
        h_2k, w_2k = frame_original.shape[:2]
        x1_2k = max(0, min(x1_2k, w_2k))
        y1_2k = max(0, min(y1_2k, h_2k))
        x2_2k = max(0, min(x2_2k, w_2k))
        y2_2k = max(0, min(y2_2k, h_2k))
        
        if x2_2k <= x1_2k or y2_2k <= y1_2k:
            return None, 0
        
        # 🔥 BƯỚC 2: Padding trên frame 2K
        pad_w = int((x2_2k - x1_2k) * 0.2)
        pad_h = int((y2_2k - y1_2k) * 0.2)
        px1 = max(0, x1_2k - pad_w)
        py1 = max(0, y1_2k - pad_h)
        px2 = min(w_2k, x2_2k + pad_w)
        py2 = min(h_2k, y2_2k + pad_h)
        
        # 🔥 BƯỚC 3: Cắt person crop từ FRAME 2K GỐC
        person_crop = frame_original[py1:py2, px1:px2]
        if person_crop.size == 0:
            return None, 0
        
        # 🔥 DEBUG: Lưu person crop 2K (mỗi 30 frames)
        if debug_count % 30 == 0 and debug_count > 0:
            timestamp_debug = int(time.time() * 1000)
            debug_path_person = f"debug_person_crops/person_{timestamp_debug}_2k_{person_crop.shape[1]}x{person_crop.shape[0]}.jpg"
            cv2.imwrite(debug_path_person, person_crop)
            print(f"🖼️ [DEBUG] Saved person crop 2K: {debug_path_person}")
        
        # 🔥 BƯỚC 4: YuNet detect trên person crop 2K (chất lượng cao)
        dets, lms = yunet_detector.detect(person_crop, threshold=min_confidence)
        if dets is None or len(dets) == 0:
            return None, 0
        
        # Lấy face có confidence cao nhất
        best_idx = np.argmax(dets[:, 4])
        face_conf = dets[best_idx, 4]
        
        if face_conf < min_confidence:
            return None, 0
        
        face_landmarks = lms[best_idx].reshape(5, 2)
        
        # ✅ BƯỚC 5: ALIGN TRỰC TIẾP theo chuẩn InsightFace (giống align_face_224)
        # Tọa độ landmarks CHUẨN cho 112x112 (từ InsightFace/ArcFace)
        dst_points = np.array([
            [38.2946, 51.6963],    # right eye
            [73.5318, 51.5014],    # left eye
            [56.0252, 71.7366],    # nose
            [41.5493, 92.3655],    # right mouth corner
            [70.7299, 92.2041]     # left mouth corner
        ], dtype=np.float32)
        
        src_points = face_landmarks.astype(np.float32)
        
        # SimilarityTransform tự động tính toán rotation + scale + translation
        tform = trans.SimilarityTransform()
        tform.estimate(src_points, dst_points)
        M = tform.params[0:2, :]
        
        # Warp ảnh TRỰC TIẾP từ person_crop (không cần crop face_only)
        face_aligned = cv2.warpAffine(
            person_crop, M, (112, 112),
            borderMode=cv2.BORDER_REPLICATE,
            flags=cv2.INTER_LINEAR
        )
        
        face_final = face_aligned
        
        # 🔥 DEBUG: Lưu face crop từ 2K (mỗi 30 frames)
        try: 
            if face_final.size > 0:
                timestamp = int(time.time() * 1000)
                
                # Lưu vào folder cũ (backward compatible)
                filename = f"face_{timestamp}_conf{face_conf:.2f}.jpg"
                debug_path = os.path.join(DEBUG_FACES_DIR, filename)
                cv2.imwrite(debug_path, face_final)
                
                # 🔥 Lưu vào folder mới (mỗi 30 frames) để đánh dấu từ 2K
                if debug_count % 30 == 0 and debug_count > 0:
                    filename_2k = f"face_{timestamp}_from2K_conf{face_conf:.2f}.jpg"
                    debug_path_2k = os.path.join("debug_faces_2k", filename_2k)
                    success = cv2.imwrite(debug_path_2k, face_final)
                    if success:
                        print(f"🖼️ [DEBUG] Saved face from 2K: {debug_path_2k}")

        except Exception as save_err:
            print(f"⚠️ [DEBUG SAVE ERROR]: {save_err}")
            
        q_score = face_conf
        return face_final, q_score
        
    except Exception as e:
        # In lỗi tổng quát để biết tại sao hàm chết
        print(f"⚠️ Extract error details: {e}")
        import traceback
        traceback.print_exc() # In chi tiết dòng lỗi
        return None, 0

  
# ===================================================================
# ==========      FRAME SKIP CONTROLLER                   ==========
# ===================================================================
class FrameSkipController:
    """
    Controller quản lý việc skip frames để tránh queue bị tràn
    """
    def __init__(self, max_age_ms=200):
        self.max_age_ms = max_age_ms
        self.last_frame_time = {}
        self.frame_timestamps = {}
        self.lock = threading.Lock()
        self.frames_skipped = 0
        self.frames_processed = 0
    
    def should_process_frame(self, track_id, bbox_area, queue_size):
        with self.lock:
            current_time = time.time()
            if bbox_area > 60000:
                # Người lớn → LUÔN PROCESS (không skip)
                self.last_frame_time[track_id] = current_time
                self.frames_processed += 1
                return True

            if queue_size > 15:
                self.frames_skipped += 1
                return False
            
            if bbox_area < 20000:
                self.frames_skipped += 1
                return False
            
            if track_id in self.last_frame_time:
                time_since_last = current_time - self.last_frame_time[track_id]
                
                if bbox_area > 80000:
                    min_interval = 0.1
                elif bbox_area > 50000:
                    min_interval = 0.15
                elif bbox_area > 30000:
                    min_interval = 0.2
                else:
                    min_interval = 0.3
                
                if time_since_last < min_interval:
                    self.frames_skipped += 1
                    return False
            
            self.last_frame_time[track_id] = current_time
            self.frame_timestamps[track_id] = current_time
            self.frames_processed += 1
            return True
    
    def cleanup_old_frames(self, attribute_task_queue):
        current_time = time.time()
        cleared = 0
        kept_tasks = []
        
        try:
            while not attribute_task_queue.empty():
                try:
                    task = attribute_task_queue.get_nowait()
                    
                    if not isinstance(task, dict):
                        attribute_task_queue.task_done()
                        continue
                    
                    task_age = current_time - task.get('timestamp', 0)
                    
                    if task_age < 1.0:
                        kept_tasks.append(task)
                    else:
                        cleared += 1
                        attribute_task_queue.task_done()
                        
                except queue.Empty:
                    break
        except Exception as e:
            logger.error(f"Cleanup error: {e}")
        
        for task in kept_tasks:
            try:
                attribute_task_queue.put_nowait(task)
            except queue.Full:
                logger.warning("⚠️ Queue full during cleanup")
                break
        
        if cleared > 0:
            logger.info(f"🗑️ [Cleanup] Removed {cleared} stale frames")
        
        return cleared
    
    def cleanup_old_timestamps(self, active_track_ids):
        with self.lock:
            inactive_ids = set(self.last_frame_time.keys()) - active_track_ids
            for tid in inactive_ids:
                del self.last_frame_time[tid]
            
            inactive_ts = set(self.frame_timestamps.keys()) - active_track_ids
            for tid in inactive_ts:
                del self.frame_timestamps[tid]
    
    def get_stats(self):
        with self.lock:
            total = self.frames_processed + self.frames_skipped
            skip_rate = (self.frames_skipped / max(total, 1)) * 100
            
            return {
                'processed': self.frames_processed,
                'skipped': self.frames_skipped,
                'skip_rate': skip_rate,
                'total': total
            }
    
    def reset_stats(self):
        with self.lock:
            self.frames_processed = 0
            self.frames_skipped = 0

# ===================================================================
# ==========      WORKER 1: AI ATTRIBUTES (SIMPLIFIED)    ==========
# ===================================================================
def combined_analysis_worker(task_queue, result_queue, analyzer, track_manager, face_collector, cccd_queue):
    """
    🔥 WORKER WITH STALE TASK FILTERING
    """
    import sys
    
    logger.info("🚀 [WORKER 1] AI Worker starting...")
    sys.stdout.flush()
    
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    processed_count = 0
    skipped_stale = 0
    iteration = 0
    empty_count = 0
    MAX_TASK_AGE = 5  # 🔥 Chỉ xử lý tasks trong 2 giây gần đây
    
    try:
        while True:
            iteration += 1
            
            # 🔥 LOG THƯỜNG XUYÊN HƠN
            if iteration % 100 == 0:
                q_size = task_queue.qsize()
                logger.info(f"💓 [WORKER ALIVE] Iter {iteration} | Queue: {q_size} | Processed: {processed_count} | Skipped: {skipped_stale}")
                sys.stdout.flush()
            
            try:
                # 🔥 GET SINGLE TASK
                try:
                    task = task_queue.get(timeout=0.05)
                    empty_count = 0
                except queue.Empty:
                    empty_count += 1
                    
                    if empty_count % 200 == 0:
                        logger.warning(f"⚠️ [WORKER STARVING] No tasks for {empty_count * 0.05:.1f}s")
                        sys.stdout.flush()
                    
                    continue
                
                # 🔥 VALIDATE TASK
                if not isinstance(task, dict):
                    logger.warning(f"⚠️ [INVALID TASK] Type: {type(task)}")
                    task_queue.task_done()
                    continue
                
                # 🔥 CHECK TASK AGE - SKIP IF TOO OLD
                task_timestamp = task.get('timestamp', 0)
                task_age = time.time() - task_timestamp
                
                if task_age > MAX_TASK_AGE:
                    skipped_stale += 1
                    track_id = task.get('track_id', 'unknown')
                    
                    if skipped_stale % 10 == 0:  # Log mỗi 10 tasks cũ
                        logger.warning(f"⏭️ [SKIP STALE] Track {track_id} - Age: {task_age:.1f}s > {MAX_TASK_AGE}s")
                    
                    task_queue.task_done()
                    continue

                person_id = task.get('person_id', 'unknown')
                track_id = task.get('track_id')

                logger.info(f"📥 [WORKER] Received task for Track {track_id} (Age: {task_age:.2f}s)")
                sys.stdout.flush()
                
                # Check track còn tồn tại
                if track_id not in track_manager.tracked_objects:
                    logger.debug(f"⏭️ [SKIP] Track {track_id} not found")
                    task_queue.task_done()
                    continue
                
                # 🔥 LẤY CẢ 2 FRAMES (backward compatible với task cũ)
                frame_resized = task.get('frame_resized', task.get('frame'))  # 640x480
                frame_original = task.get('frame_original', frame_resized)     # 2K (fallback)
                bbox_resized = task.get('bbox_resized', task.get('bbox'))
                bbox_original = task.get('bbox_original', bbox_resized)
                
                # Analyze với CẢ 2 FRAMES
                try:
                    result = loop.run_until_complete(
                        asyncio.wait_for(
                            analyzer.analyze_person_by_bbox(
                                frame_resized=frame_resized,      # 640x480 cho AI analysis
                                frame_original=frame_original,    # 2K cho face extraction
                                bbox_resized=bbox_resized,        # bbox 640x480
                                bbox_original=bbox_original,      # bbox 2K
                                person_id=task['person_id'],
                                confirmed_status=task.get('confirmed_status', 'pending')  # 🔥 2-STAGE PROCESSING
                            ),
                            timeout=2.0
                        )
                    )
                    
                    if result:
                        result_queue.put((track_id, result))
                        processed_count += 1
                        logger.info(f"   ✅ Processed Track {track_id} (Total: #{processed_count})")
                        sys.stdout.flush()
                    
                except asyncio.TimeoutError:
                    logger.warning(f"⏱️ [TIMEOUT] Track {track_id}")
                except Exception as e:
                    logger.error(f"❌ [ANALYZE ERROR] Track {track_id}: {str(e)[:100]}")
                
                task_queue.task_done()
                
            except Exception as e:
                logger.error(f"❌ [WORKER ERROR] {e}")
                traceback.print_exc()
                sys.stdout.flush()
                time.sleep(0.1)
    
    finally:
        logger.info("🛑 [WORKER 1] Shutting down...")
        try:
            loop.close()
        except:
            pass

# ===================================================================
# ==========      WORKER 3: RESULT PROCESSOR              ==========
# ===================================================================
def result_processing_worker(result_queue, track_manager, reid_quality_stats, face_quality_stats):
    """
    🔥 WORKER 3 - FIXED VERSION
    
    Thứ tự xử lý ĐÚNG:
    1. Lưu vectors vào RAM
    2. Append vào history
    3. 🔥 CONSOLIDATE → Tạo final_attributes
    4. Kiểm tra điều kiện → Identify
    
    KHÔNG BAO GIỜ identify khi chưa có final_attributes!
    """
    logger.info("🚀 [WORKER 3] Result Processing Worker started")
    
    while True:
        try:
            try:
                track_id, result = result_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            
            try:
                # ============================================================
                # VALIDATE TRACK TỒN TẠI
                # ============================================================
                if track_id not in track_manager.tracked_objects:
                    logger.warning(f"⚠️ [WORKER 3] Track {track_id} not found, skipping")
                    result_queue.task_done()
                    continue
                
                obj_data = track_manager.tracked_objects[track_id]
                person_id = obj_data.get('final_id', f'Temp_{track_id}')
                
                logger.info(f"📤 [WORKER 3] Processing result for Track {track_id} ({person_id})")
                
                # ============================================================
                # EXTRACT DATA TỪ RESULT
                # ============================================================
                face_vec = result.get('face_vector')
                face_conf = result.get('face_conf', 0)
                reid_vec = result.get('reid_vector')
                
                # ============================================================
                # 📊 TRACK QUALITY STATISTICS
                # ============================================================
                # ReID Quality Tracking
                reid_quality_stats['total'] += 1
                if reid_vec is not None:
                    reid_quality_stats['accepted'] += 1
                else:
                    reason = result.get('body_quality_reason', '')
                    if 'blur' in reason.lower():
                        reid_quality_stats['rejected_blur'] += 1
                    elif 'dark' in reason.lower():
                        reid_quality_stats['rejected_dark'] += 1
                    elif 'contrast' in reason.lower():
                        reid_quality_stats['rejected_contrast'] += 1
                    elif 'small' in reason.lower():
                        reid_quality_stats['rejected_small'] += 1
                    elif 'overexposed' in reason.lower():
                        reid_quality_stats['rejected_overexposed'] += 1
                
                # Face Quality Tracking
                face_quality_stats['total'] += 1
                if face_vec is not None:
                    face_quality_stats['accepted'] += 1
                else:
                    if result.get('status') == 'skipped_blur':
                        face_quality_stats['rejected_blur'] += 1
                    elif face_conf < 0.65:
                        face_quality_stats['rejected_low_conf'] += 1
                
                # ============================================================
                # BƯỚC 1: LƯU VECTORS VÀO RAM
                # ============================================================
                MAX_VECTORS = 10
                
                # Lưu ReID vector
                if reid_vec is not None:
                    if len(obj_data['reid_vectors']) < MAX_VECTORS:
                        obj_data['reid_vectors'].append(reid_vec)
                        logger.debug(f"   → ReID vectors: {len(obj_data['reid_vectors'])}/{MAX_VECTORS}")
                
                # Lưu Face vector
                if face_vec is not None and face_conf >= 0.5:
                    if len(obj_data['face_vectors']) < MAX_VECTORS:
                        obj_data['face_vectors'].append((face_vec, face_conf))
                        logger.debug(f"   → Face vectors: {len(obj_data['face_vectors'])}/{MAX_VECTORS}")
                
                # ============================================================
                # BƯỚC 2: LƯU VÀO HISTORY
                # ============================================================
                MAX_HISTORY = 30

                try:
                    # 🔥 APPEND TRƯỚC - TRIM SAU
                    obj_data['history_attributes'].append(result)
                    
                    # 🔥 Tự động giữ đúng MAX_HISTORY frames
                    while len(obj_data['history_attributes']) > MAX_HISTORY:
                        obj_data['history_attributes'].popleft()
                    
                    history_len = len(obj_data['history_attributes'])
                    
                    # 🔥 LOG CHI TIẾT HƠN
                    logger.info(
                        f"   → History: {history_len}/{MAX_HISTORY} frames | "
                        f"ReID: {len(obj_data['reid_vectors'])} | "
                        f"Face: {len(obj_data['face_vectors'])}"
                    )
                    
                except Exception as e:
                    logger.error(f"❌ [HISTORY ERROR] Track {track_id}: {e}")
                    # 🔥 FALLBACK: Khởi tạo lại nếu bị lỗi
                    obj_data['history_attributes'] = deque(maxlen=MAX_HISTORY)
                    obj_data['history_attributes'].append(result)

                # ============================================================
                # 🔥 BƯỚC 3: CONSOLIDATE NGAY - QUAN TRỌNG NHẤT!
                # ============================================================
                logger.info(f"🔄 [CONSOLIDATE] Calling for {person_id} (Status: {obj_data['status']})")
                
                # GỌI CONSOLIDATE ĐỂ TẠO final_attributes
                track_manager.consolidator.consolidate(obj_data)
                if obj_data.get('final_attributes'):
                    attrs = obj_data['final_attributes']
                    
                    # Thử gửi SEND-1 (chỉ gửi 1 lần)
                    track_manager.dual_stream_manager.send_stage1_ai_attributes(
                        person_id=person_id,
                        ai_attributes=attrs,
                        llm_sender=track_manager.llm_sender,
                        obj_data=obj_data
                    )
                # Check xem đã có final_attributes chưa
                    logger.info(f"   ✅ final_attributes created:")
                    logger.info(f"      Gender: {obj_data['final_attributes'].get('gender')}")
                    logger.info(f"      Age: {obj_data['final_attributes'].get('age_onnx')}")
                    logger.info(f"      Race: {obj_data['final_attributes'].get('race')}")
                else:
                    logger.warning(f"   ⚠️ final_attributes still None after consolidate!")
                
                # ============================================================
                # 🔥 BƯỚC 4: IDENTIFY CHỈ KHI ĐỦ ĐIỀU KIỆN
                # ============================================================
                if obj_data['status'] == 'pending':
                    history_len = len(obj_data['history_attributes'])
                    has_any_vector = (
                        len(obj_data['reid_vectors']) > 0 or 
                        len(obj_data['face_vectors']) > 0
                    )
                    
                    # 🔥 CHỈ CẦN 1 FRAME + CÓ VECTOR → IDENTIFY NGAY
                    if history_len >= 1 and has_any_vector:
                        logger.info(f"⚡ [INSTANT IDENTIFY] Track {track_id} after 1st result")
                        track_manager._identify_or_register(track_id)

                    elif obj_data['status'] == 'confirmed':
                        if obj_data.get('final_attributes'):
                            track_manager.dual_stream_manager.send_stage3_confirmed(
                                person_id=person_id,
                                ai_attributes=obj_data['final_attributes'],
                                llm_sender=track_manager.llm_sender,
                                obj_data=obj_data
                            )

                    # logger.info(
                    #     f"🔍 [CHECK IDENTIFY] Track {track_id}\n"
                    #     f"   Status: {obj_data['status']}\n"
                    #     f"   History: {history_len} frames\n"
                    #     f"   Has vectors: {has_vectors}\n"
                    #     f"   ReID: {len(obj_data['reid_vectors'])} | Face: {len(obj_data['face_vectors'])}"
                    # )
                    
                    # 🔥 ĐIỀU KIỆN IDENTIFY: Có ít nhất 3 frames + có vectors
                    has_vectors = (
                        len(obj_data['reid_vectors']) > 0 or 
                        len(obj_data['face_vectors']) > 0
                    )

                    if history_len >= 3 and has_vectors:
                        logger.info(f"🎯 [TRIGGER IDENTIFY] Track {track_id} - Ready!")
                        track_manager._identify_or_register(track_id)
                        
                        # Log status sau khi identify
                        new_status = obj_data.get('status', 'unknown')
                        new_id = obj_data.get('final_id', 'unknown')
                        logger.info(f"   → New status: {new_status} | ID: {new_id}")
                    else:
                        logger.debug(
                            f"⏳ [WAITING] Track {track_id} needs more data\n"
                            f"   Need: history>=3 AND has_vectors\n"
                            f"   Current: history={history_len}, vectors={has_vectors}"
                        )
                
                # ============================================================
                # 🔥 BƯỚC 5: LƯU FACE VECTORS VÀO DB (NẾU IDENTIFIED/CONFIRMED)
                # ============================================================
                elif obj_data['status'] in ['identified', 'confirmed']:
                    logger.debug(f"✅ [SKIP IDENTIFY] Track {track_id} already {obj_data['status']}")
                    
                    # 🔥 LƯU FACE VECTOR VÀO DB NẾU CÒN THIẾU
                    if face_vec is not None and not person_id.startswith('Temp_'):
                        import config
                        face_count = track_manager.db_manager.count_vectors_for_id(
                            config.FACE_NAMESPACE, 
                            person_id
                        )
                        
                        if face_count < config.MAX_FACE_VECTORS_PER_PROFILE:
                            track_manager.db_manager.add_vectors(
                                config.FACE_NAMESPACE, 
                                person_id, 
                                [face_vec]
                            )
                            logger.info(
                                f"💾 [DB SAVE] Face vector for {person_id} "
                                f"({face_count + 1}/{config.MAX_FACE_VECTORS_PER_PROFILE})"
                            )
                        else:
                            logger.debug(
                                f"⏭️ [SKIP DB] {person_id} already has "
                                f"{face_count}/{config.MAX_FACE_VECTORS_PER_PROFILE} vectors"
                            )
                
                # ============================================================
                # MARK TASK DONE
                # ============================================================
                result_queue.task_done()
                
            except Exception as e:
                logger.error(f"❌ [WORKER 3] Process error for track {track_id}: {e}")
                import traceback
                traceback.print_exc()
                result_queue.task_done()
                
        except Exception as e:
            logger.error(f"❌ [WORKER 3] Fatal error: {e}")
            import traceback
            traceback.print_exc()
            time.sleep(0.1)

# ===================================================================
# ==========      WORKER 2: FAST CCCD                     ==========
# ===================================================================
def apply_cccd_result_to_track(obj_data, cccd_result):
    """Attach CCCD match data to the in-memory tracked object for drawing."""
    if not obj_data or not cccd_result:
        return

    cccd_meta = cccd_result.get("cccd_metadata") or {}
    obj_data.update({
        "cccd_matched": True,
        "cccd_id": cccd_result.get("cccd_id", "Unknown"),
        "cccd_confidence": cccd_result.get("cccd_confidence", 0.0),
        "cccd_name": cccd_meta.get("name", "Unknown"),
        "cccd_age": cccd_meta.get("age", "unknown"),
        "cccd_gender": cccd_meta.get("gender", "unknown"),
        "cccd_race": cccd_meta.get("race", "unknown"),
        "cccd_country": cccd_meta.get("country", "unknown"),
        "cccd_number": cccd_meta.get("cccd_number", cccd_result.get("cccd_id", "Unknown")),
    })

    if obj_data.get("final_attributes") is None:
        obj_data["final_attributes"] = {}

    obj_data["final_attributes"].update({
        "name": obj_data["cccd_name"],
        "gender": obj_data["cccd_gender"],
        "age_onnx": obj_data["cccd_age"],
        "country": obj_data["cccd_country"],
    })

    if cccd_meta.get("race"):
        obj_data["final_attributes"]["race"] = cccd_meta.get("race")

def fast_cccd_worker(cccd_queue, fast_cccd_instance, llm_sender, dual_stream_manager, track_manager, face_collector):
    """
    🔥 WORKER 2 - WITH EARLY STOP CALLBACK
    """
    logger.info("🚀 [WORKER 2] FastCCCD Worker started")
    
    processed_count = 0
    empty_count = 0
    
    while True:
        try:
            try:
                task = cccd_queue.get(timeout=0.5)
                empty_count = 0
                
            except queue.Empty:
                empty_count += 1
                
                if empty_count % 20 == 0:
                    logger.info(
                        f"💤 [WORKER 2 IDLE] No tasks for {empty_count * 0.5:.1f}s | "
                        f"Processed: {processed_count}"
                    )
                
                continue
            
            if task == "STOP":
                logger.info("🛑 [WORKER 2] Stopped")
                break
            
            if not isinstance(task, dict):
                logger.warning(f"⚠️ [WORKER 2] Invalid task type: {type(task)}")
                cccd_queue.task_done()
                continue
            
            person_id = task.get('person_id')
            face_crops = task.get('face_crops', [])
            track_id = task.get('track_id')
            avg_quality = task.get('avg_quality', 0)
            
            if not person_id or not face_crops or track_id is None:
                logger.warning(
                    f"⚠️ [WORKER 2] Incomplete task: "
                    f"person_id={person_id}, crops={len(face_crops)}, track_id={track_id}"
                )
                cccd_queue.task_done()
                continue
            
            processed_count += 1
            logger.info(
                f"📥 [WORKER 2] #{processed_count} | "
                f"Track: {track_id} | "
                f"Person: {person_id} | "
                f"Crops: {len(face_crops)} | "
                f"AvgConf: {avg_quality:.3f}"
            )
            
            # 🔥 GIẢM NGƯỠNG
            if avg_quality < 0.4:  # Chỉ bỏ những ảnh quá tệ
                logger.warning(
                    f"⏭️ [WORKER 2 SKIP] {person_id} - "
                    f"Low confidence: {avg_quality:.3f} < 0.4"
                )
                cccd_queue.task_done()
                continue
            
            obj_data = None
            if track_id in track_manager.tracked_objects:
                obj_data = track_manager.tracked_objects[track_id]
            
            logger.info(f"🔍 [WORKER 2] Processing {len(face_crops)} crops for {person_id}...")
            
            result = fast_cccd_instance._process_images_improved(
                track_id=track_id,
                images=face_crops,
                person_id=person_id
            )
            
            if result and result.get('matched'):
                cccd_meta = result['cccd_metadata']
                cccd_name = cccd_meta.get('name', 'Unknown')
                cccd_conf = result.get('cccd_confidence', 0)
                
                logger.info(
                    f"   🎯 [MATCH] {person_id} → {cccd_name} "
                    f"(Conf: {cccd_conf:.3f})"
                )
                
                # 🔥 DỪNG COLLECTION NGAY KHI MATCH
                face_collector.mark_person_matched(person_id)
                
                if obj_data is not None:
                    current_final_id = obj_data.get('final_id', person_id)
                    if current_final_id and not current_final_id.startswith('Temp_') and result.get('person_id') != current_final_id:
                        dual_stream_manager.remap_person_id(result.get('person_id'), current_final_id)
                        result = result.copy()
                        result['person_id'] = current_final_id
                        person_id = current_final_id
                        face_collector.mark_person_matched(person_id)

                    apply_cccd_result_to_track(obj_data, result)

                dual_stream_manager.on_cccd_result(result)
                dual_stream_manager.send_stage2_cccd_match(
                    person_id=person_id,
                    llm_sender=llm_sender,
                    obj_data=obj_data
                )
                
            else:
                logger.info(f"   ⚠️ [NO MATCH] {person_id}")
            
            cccd_queue.task_done()
            
        except Exception as e:
            logger.error(f"❌ [WORKER 2] Error: {e}")
            import traceback
            traceback.print_exc()
            
            try:
                cccd_queue.task_done()
            except:
                pass
            
            continue
    
    logger.info("✅ [WORKER 2] Shutdown complete")




# ===================================================================
# ==========      ZMQ CAMERA                              ==========
# ===================================================================
class ZMQCamera:
    def __init__(self, server_url, max_retries=5, retry_delay=2.0):
        self.server_url = server_url
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.context = None
        self.socket = None
        self.connected = False
        self.retry_count = 0
        self.last_frame_time = None
        self.frame_timeout = 5.0
        self.first_frame_received = False
        
        self._connect()
    
    def _connect(self):
        try:
            if self.socket is not None:
                try:
                    self.socket.close()
                except:
                    pass
            
            if self.context is not None:
                try:
                    self.context.term()
                except:
                    pass
            
            self.context = zmq.Context()
            self.socket = self.context.socket(zmq.SUB)
            
            self.socket.setsockopt(zmq.RCVHWM, 1)
            self.socket.setsockopt(zmq.LINGER, 0)
            self.socket.connect(self.server_url)
            self.socket.setsockopt(zmq.SUBSCRIBE, b"")
            self.socket.setsockopt(zmq.CONFLATE, 1)
            
            self.connected = True
            self.retry_count = 0
            self.last_frame_time = time.time()
            self.first_frame_received = False
            logger.info(f"✅ Connected to camera: {self.server_url}")
            
        except Exception as e:
            self.connected = False
            logger.error(f"❌ Connection failed: {e}")
            self.retry_count += 1
            
            if self.retry_count < self.max_retries:
                logger.warning(f"⏳ Retry {self.retry_count}/{self.max_retries} in {self.retry_delay}s...")
                time.sleep(self.retry_delay)
                self._connect()
            else:
                logger.error(f"❌ Max retries ({self.max_retries}) exceeded!")
    
    def read(self):
        try:
            if self.first_frame_received:
                current_time = time.time()
                if current_time - self.last_frame_time > self.frame_timeout:
                    logger.warning(f"⏱️ Frame timeout ({self.frame_timeout}s) - Reconnecting...")
                    self._connect()
                    return False, None
            
            if self.socket.poll(timeout=100):
                raw_image = self.socket.recv()
                img_array = np.frombuffer(raw_image, dtype=np.uint8)
                frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                
                if frame is not None:
                    current_time = time.time()
                    self.last_frame_time = current_time
                    
                    if not self.first_frame_received:
                        self.first_frame_received = True
                        logger.info(f"✅ First frame received! ({frame.shape[1]}x{frame.shape[0]})")
                    
                    return True, frame
                else:
                    logger.warning("⚠️ Failed to decode image")
                    return False, None
            
            return False, None
            
        except zmq.error.Again:
            return False, None
        
        except zmq.error.ContextTerminated:
            logger.warning("⚠️ Context terminated - Reconnecting...")
            self._connect()
            return False, None
        
        except Exception as e:
            logger.error(f"❌ Read error: {e}")
            
            if not self.connected or self.retry_count >= self.max_retries:
                self._connect()
            
            return False, None

    def isOpened(self):
        return self.connected and self.socket is not None

    def release(self):
        try:
            if self.socket is not None:
                self.socket.close()
            if self.context is not None:
                self.context.term()
            self.connected = False
            logger.info("✅ Camera closed")
        except Exception as e:
            logger.error(f"❌ Error closing camera: {e}")

class FaceCropsCollector:
    """
    Collector frame mặt để gửi CCCD: 5 frame gửi 1 lần, max 100 frame (20 lần) → dừng
    """
    def __init__(self, batch_size=5, max_frames=100, min_quality=0.25):
        self.batch_size = batch_size
        self.max_frames = max_frames  # Max 100 frame / track_id
        self.min_quality = min_quality
        self.collections = {}
        self.lock = threading.Lock()
        self.sent_person_ids = set()
        self.matched_person_ids = set()
        
    def add_crop(self, track_id, face_crop, person_id, q_score=0.0):
        """
        Thu thập frame mặt: 5 frame gửi 1 lần, max 100 frame → dừng
        """
        with self.lock:
            # Bỏ qua nếu đã matched CCCD
            if person_id in self.matched_person_ids:
                return False
            
            # Bỏ qua nếu đã identified
            if person_id in self.sent_person_ids and not person_id.startswith('Temp_'):
                return False
            
            # Khởi tạo collection
            if track_id not in self.collections:
                self.collections[track_id] = {
                    'crops': [],
                    'quality_scores': [],
                    'person_id': person_id,
                    'frame_count': 0,
                    'batches_sent': 0,
                    'is_done': False,
                    'total_quality': 0.0
                }
            
            col = self.collections[track_id]
            
            if col['is_done']:
                return False
            
            col['person_id'] = person_id
            col['frame_count'] += 1
            
            # Limit 100 frames - sau 100 frame thì dừng âm thầm
            if col['frame_count'] > self.max_frames:
                col['is_done'] = True
                logger.info(f"[CCCD STOP] Track {track_id} ({person_id}) - Reached {self.max_frames} frames limit")
                return False
            
            # CHỈ CHECK CONFIDENCE
            if q_score < self.min_quality:
                return False
            
            # THU THẬP CROPS - luôn append khi quality OK
            col['crops'].append(face_crop.copy())
            col['quality_scores'].append(q_score)
            col['total_quality'] += q_score
            
            logger.info(
                f"[COLLECT] Track {track_id} | "
                f"Person: {person_id} | "
                f"Crop {len(col['crops'])}/5 (frame {col['frame_count']}) | "
                f"Conf: {q_score:.3f}"
            )
            
            # CHECK READY TO SEND mỗi 5 frame
            is_time_to_check = (col['frame_count'] % self.batch_size == 0)
            
            if is_time_to_check:
                has_enough = len(col['crops']) >= 3  # Min 3 crops
                
                logger.info(
                    f"[CHECK] Track {track_id} | "
                    f"Frame {col['frame_count']}/{self.max_frames} | "
                    f"Crops: {len(col['crops'])} | "
                    f"Ready: {has_enough}"
                )
                
                if has_enough:
                    return True  # GỬI NGAY
                else:
                    # Reset nếu không đủ crops
                    col['crops'] = []
                    col['quality_scores'] = []
                    col['total_quality'] = 0.0
                    col['batches_sent'] += 1
            
            return False
    
    def get_crops(self, track_id):
        """
        Lấy crops để gửi CCCD: lấy batch hiện tại
        """
        with self.lock:
            if track_id not in self.collections:
                return None
            
            col = self.collections[track_id]
            
            if not col['crops']:
                return None
            
            # Lấy tất cả crops hiện tại
            crops_to_send = col['crops'][:self.batch_size]
            avg_q = col['total_quality'] / len(col['crops']) if col['crops'] else 0
            
            data_to_send = {
                'crops': crops_to_send,
                'person_id': col['person_id'],
                'timestamp': time.time(),
                'batch_index': col['batches_sent'] + 1,
                'avg_quality': avg_q
            }
            
            # Reset để lặp tiếp lần gửi tiếp theo (5 frame tiếp theo)
            col['crops'] = []
            col['quality_scores'] = []
            col['total_quality'] = 0.0
            col['batches_sent'] += 1
            
            # Không thêm vào sent_person_ids - để CCCD cứ chạy mãi cho đến khi matched
            # Chỉ stop khi mark_person_matched() được gọi
            
            logger.info(
                f"[GET CROPS] Track {track_id} - "
                f"Batch {col['batches_sent']}: {len(crops_to_send)} crops | "
                f"AvgConf: {avg_q:.3f}"
            )
            
            return data_to_send
    
    def should_process_track(self, track_id):
        with self.lock:
            if track_id not in self.collections:
                return True
            col = self.collections[track_id]
            # 🔥 Dừng nếu person đã matched CCCD
            if col['person_id'] in self.matched_person_ids:
                return False
            return not col['is_done']
    
    def mark_person_matched(self, person_id):
        """Đánh dấu person đã matched CCCD - dừng collection"""
        with self.lock:
            self.matched_person_ids.add(person_id)
            logger.info(f"[STOP COLLECT] Person {person_id} matched CCCD - Stop collection")
            
            # Đánh dấu tất cả tracks của person này là done
            for tid, col in self.collections.items():
                if col['person_id'] == person_id:
                    col['is_done'] = True
    
    def cleanup_old(self, active_track_ids):
        with self.lock:
            to_remove = [tid for tid in self.collections if tid not in active_track_ids]
            for tid in to_remove:
                del self.collections[tid]


    
class SmartFrameBuffer:
    def __init__(self, max_size=50):
        self.max_size = max_size
        self.buffer = []
        self.lock = threading.Lock()
        self.frame_count = 0
        self.dropped_frames = 0
        
    def put(self, frame):
        with self.lock:
            self.frame_count += 1
            self.buffer.append({
                'frame': frame,
                'idx': self.frame_count,
                'timestamp': time.time()
            })
            
            if len(self.buffer) > self.max_size:
                dropped = len(self.buffer) - self.max_size
                self.dropped_frames += dropped
                self.buffer = self.buffer[-self.max_size:]
    
    def get_latest(self):
        with self.lock:
            if not self.buffer:
                return None
            
            latest = self.buffer[-1]
            self.buffer = []
            
            return latest['frame']
    
    def get_stats(self):
        with self.lock:
            return {
                'buffered_frames': len(self.buffer),
                'total_received': self.frame_count,
                'dropped': self.dropped_frames,
                'latency_estimate': len(self.buffer) * 0.033
            }

# ===================================================================
# ==========                 HÀM MAIN                     ==========
# ===================================================================
def main():
    print("=== HỆ THỐNG 3 WORKERS: AI + CCCD + RESULT ===\n")
    
    profiler = ResourceProfiler()
    frame_count = 0
    is_idle = False
    idle_start_time = None
    YOLO_WIDTH = config.YOLO_WIDTH
    YOLO_HEIGHT = config.YOLO_HEIGHT
    frame_buffer = SmartFrameBuffer(max_size=10)
    
    consecutive_failures = 0
    max_consecutive_failures = 100
    reid_quality_stats = {
        'total': 0,
        'accepted': 0,
        'rejected_blur': 0,
        'rejected_dark': 0,
        'rejected_contrast': 0,
        'rejected_small': 0,
        'rejected_overexposed': 0
    }
    
    # 🔥 THÊM: Face quality stats (bonus)
    face_quality_stats = {
        'total': 0,
        'accepted': 0,
        'rejected_blur': 0,
        'rejected_low_conf': 0
    }

    try:
        context = zmq.Context()
        pub_socket = context.socket(zmq.PUB)
        pub_socket.bind("tcp://*:5557")
        print("📡 ZeroMQ PUB: tcp://*:5557")
        
        # 1. Databases
        logger.info("⏳ Init databases...")
        db_manager = VectorDatabase_Manager(index_dir=config.FAISS_INDEX_DIR)
        cccd_db_manager = VectorDatabase_Manager(index_dir=config.CCCD_FAISS_INDEX_DIR)
        logger.info("✅ Databases ready\n")

        frame_skip_controller = FrameSkipController(max_age_ms=config.CLOTHING_ANALYSIS_INTERVAL * 1000)
        logger.info("✅ Frame Skip Controller\n")

        # 2. Analyzers
        reid_face_analyzer = Analyzer()
        attributes_manager = AttributesManager(
            reid_face_analyzer=reid_face_analyzer,
            db_manager=db_manager
        )
        attributes_manager.profiler = profiler
        reid_face_analyzer.profiler = profiler
        
        # ========== 🔥 QUEUES - STANDARD QUEUE ==========
        cccd_task_queue = queue.Queue(maxsize=config.MAX_CCCD_QUEUE_SIZE)
        attribute_task_queue = queue.Queue(maxsize=config.MAX_ATTRIBUTE_QUEUE_SIZE)
        attribute_result_queue = queue.Queue()
        
        logger.info("✅ Queues created (Standard Queue)\n")
        
        # 3. Models
        logger.info("⏳ Loading models...")
        asyncio.run(attributes_manager.load_models())
        yolo_model = YOLO(config.YOLO_MODEL_PATH)
        
        yunet_main = YuNetDetector(
            model_path=config.YuNet_MODEL_PATH,
            input_size=(640, 640),
            score_threshold=0.6,
            nms_threshold=0.85
        )
        logger.info("✅ Models loaded\n")
        
        # 4. LLM & CCCD
        llm_sender = LLMSender(
            endpoint="http://192.168.1.186:8000/receive-jsonl",
            timeout=5,
            max_retries=3
        )
        
        mobilefacenet = attributes_manager.reid_face_analyzer.face_model
        fast_cccd = FastCCCDRecognition(
            cccd_db_manager=cccd_db_manager,
            mobilefacenet_model=mobilefacenet,
            top_k=5,
            threshold=0.58
        )
        
        cccd_count = cccd_db_manager.count_total_vectors(config.CCCD_FACE_NAMESPACE)
        logger.info(f"✅ CCCD ready: {cccd_count} vectors\n")
        
        # 5. Dual Stream
        dual_stream_manager = DualStreamManager(db_manager=db_manager)
        logger.info("✅ Dual Stream ready\n")
        
        # 6. Face Collector
        face_collector = FaceCropsCollector()
        
        # 7. Track Manager
        last_id = db_manager.get_max_person_id()
        track_manager = TrackManager(
            attributes_manager, 
            db_manager,
            dual_stream_manager=dual_stream_manager,
            llm_sender=llm_sender
        )
        track_manager.next_person_id = last_id + 1
        track_manager.frame_skip_controller = frame_skip_controller
        
        logger.info("✅ Track Manager ready (with LLM integration)\n")
        
        # ========== 🔥 START WORKERS ==========
        result_worker = threading.Thread(
            target=result_processing_worker,
            args=(attribute_result_queue, track_manager, reid_quality_stats, face_quality_stats),  # ← THÊM STATS
            daemon=True,
            name="Result-Worker"
        )
        result_worker.start()
        logger.info("✅ WORKER 3 started\n")

        cccd_worker = threading.Thread(
            target=fast_cccd_worker,
            args=(cccd_task_queue, fast_cccd, llm_sender, dual_stream_manager, track_manager, face_collector), 
            daemon=True,
            name="CCCD-Worker"
        )
        cccd_worker.start()
        logger.info("✅ WORKER 2 started\n")
        
        ai_worker = threading.Thread(
            target=combined_analysis_worker,
            args=(attribute_task_queue, attribute_result_queue, attributes_manager, 
                track_manager, face_collector, cccd_task_queue),
            daemon=True,
            name="AI-Worker"
        )
        ai_worker.start()
        logger.info("✅ WORKER 1 started\n")
        
        # 10. Camera
        url = "http://192.168.1.85:5000/video_feed"
        logger.info(f"📡 Connecting to Camera via HTTP: {url}")
        #http://192.168.1.129:5000/video_feed
        #tcp://192.168.1.224:5000
        #http://192.168.1.171:5000/video_feed rpi
        cap = cv2.VideoCapture(url,cv2.CAP_FFMPEG)

        if not cap.isOpened():
            logger.warning(f"⚠️ Cannot connect to camera initially. Will retry in loop...")
        else:
            logger.info("✅ Camera connected successfully!")
        
        logger.info("🚀 SYSTEM READY. Press 'Q' to quit.\n")
        
        # YOLO Frame Skip Counter (5 FPS @ 30fps camera)
        yolo_frame_counter = 0
        last_yolo_results = None
        
        pre_detection_stats = {
            'total_attempts': 0,
            'success_count': 0,
            'sent_to_cccd': 0
        }
        
        last_frame_time = time.time()
        reconnect_notified = False
        
        # ============================================================
        # 🔥 MAIN LOOP
        # ============================================================
        while True:
            profiler.start("Total_Frame")
            
            # 🔥 READ CAMERA
            profiler.start("1. Read_Cam")
            # đã thay đổi
            ret, frame_original = cap.read()  # Frame 2K gốc (2560x1920)
            frame_resized = cv2.resize(frame_original, (YOLO_WIDTH, YOLO_HEIGHT))  # Resize cho YOLO
            # frame_buffer.put(frame_resized)
            # đã thay đổi
            profiler.stop("1. Read_Cam")
            
            if not ret:
                consecutive_failures += 1
                
                if not cap.isOpened():
                    if not reconnect_notified:
                        logger.warning("📡 Camera disconnected - Attempting to reconnect...")
                        reconnect_notified = True
                    
                    cap.release() 
                    time.sleep(1.0) # Nghỉ 1s trước khi thử lại
                    cap.open(url, cv2.CAP_FFMPEG)
                    
                    if cap.isOpened():
                        consecutive_failures = 0
                        logger.info("✅ Camera reconnected!")
                        reconnect_notified = False
                
                # Bỏ qua vòng lặp này để chờ kết nối
                time.sleep(0.01)
                continue
            
            consecutive_failures = 0
            if reconnect_notified:
                logger.info("✅ Camera reconnected!")
                reconnect_notified = False
            
            # đã thay đổi
            
            # Tính scale factors để convert bbox ngược lại
            scale_x = frame_original.shape[1] / YOLO_WIDTH  # width scale (2560/640 = 4.0)
            scale_y = frame_original.shape[0] / YOLO_HEIGHT  # height scale (1920/480 = 4.0)
            
            # 🔥 DEBUG: Lưu YOLO output (mỗi 30 frames)
            if frame_count % 30 == 0 and frame_count > 0:
                debug_yolo_path = f"debug_yolo/frame_{frame_count}_{YOLO_WIDTH}x{YOLO_HEIGHT}.jpg"
                cv2.imwrite(debug_yolo_path, frame_resized)
                print(f"🖼️ [DEBUG] Saved YOLO frame: {debug_yolo_path} | Original: {frame_original.shape[1]}x{frame_original.shape[0]}")
            
            # 🔥 BUFFER FRAME (640x480 cho processing)
            frame_buffer.put(frame_resized)
            # đã thay đổi
            
            # 🔥 FRAME RATE CONTROL
            current_frame_time = time.time()
            time_since_last = current_frame_time - last_frame_time

            ai_queue_size = attribute_task_queue.qsize()  
            if ai_queue_size > 10:
                min_interval = 0.2
            elif ai_queue_size > 5:
                min_interval = 0.1
            else:
                min_interval = 0.066
            
            if time_since_last < min_interval:
                continue
            
            last_frame_time = current_frame_time
            frame_count += 1
            yolo_frame_counter += 1
            
            # 🔥 GET LATEST FRAME
            latest_frame = frame_buffer.get_latest()
            if latest_frame is None:
                continue
            
            frame_resized = latest_frame
            
            # 🔥 YOLO FRAME SKIP LOGIC - Chi chay YOLO moi N+1 frames (5 FPS)
            should_run_yolo = (yolo_frame_counter % (config.YOLO_SKIP_FRAMES + 1) == 0)
            
            if should_run_yolo:
                # 🔥 YOLO TRACKING tren frame 640x480 (chi chay 5 FPS)
                profiler.start("2. YOLO_Track")
                results = yolo_model.track(
                    frame_resized, persist=True, verbose=False,
                    conf=0.45, iou=0.4, classes=[0],
                    tracker=config.TRACKER_CONFIG_PATH
                )
                last_yolo_results = results
                profiler.stop("2. YOLO_Track")
            else:
                # Skip YOLO frame - dung ket qua cu
                if last_yolo_results is None:
                    continue
                results = last_yolo_results
            
            track_ids, bboxes, raw_confs = [], [], []
            if results[0].boxes.id is not None:
                track_ids = results[0].boxes.id.int().cpu().tolist()
                raw_confs = results[0].boxes.conf.cpu().numpy()  # ← LẤY CONFIDENCE

                for box in results[0].boxes.xyxy.cpu().numpy():
                    bboxes.append([int(box[0]), int(box[1]), int(box[2]), int(box[3])])
            
            clean_ids, clean_bboxes = [], []
            for tid, bbox, conf in zip(track_ids, bboxes, raw_confs):
                x1, y1, x2, y2 = bbox
                area = (x2 - x1) * (y2 - y1)
                
                # 🔥 LOGIC MỚI: Confidence tự động theo kích thước
                if area > 80000:
                    # Người GẦN camera → yêu cầu confidence thấp (0.4)
                    min_conf = 0.40
                elif area > 40000:
                    # Người TRUNG BÌNH → yêu cầu vừa (0.45)
                    min_conf = 0.45
                else:
                    # Người XA → chấp nhận confidence thấp hơn (0.50)
                    min_conf = 0.50
                
                # Kiểm tra
                if conf >= min_conf and config.MIN_BBOX_AREA < area < config.MAX_BBOX_AREA:
                    clean_ids.append(tid)
                    clean_bboxes.append(bbox)
                else:
                    logger.debug(
                        f"⏭️ [FILTER] Track {tid} | "
                        f"Area: {area:.0f} | Conf: {conf:.2f} < {min_conf:.2f}"
                    )

            # 🔥 DEBUG: Log detection results
            if frame_count % 30 == 0:
                logger.info(f"🎯 [DETECTION] Frame {frame_count}: Total={len(track_ids)} | Clean={len(clean_ids)}")
                if len(track_ids) > 0:
                    logger.info(f"   Raw IDs: {track_ids}")
                    logger.info(f"   Clean IDs: {clean_ids}")
            
            # 🔥 AUTO CLEANUP
            if frame_count % 10 == 0:
                ai_size = attribute_task_queue.qsize()
                if ai_size > 5:
                    cleared = frame_skip_controller.cleanup_old_frames(attribute_task_queue)
            
            # ============================================================
            # IDLE STATE
            # ============================================================
            if not clean_ids:
                if not is_idle:
                    is_idle = True
                    idle_start_time = time.time()
                    
                    try:
                        while not attribute_task_queue.empty():
                            attribute_task_queue.get_nowait()
                            attribute_task_queue.task_done()
                    except:
                        pass
                    
                    try:
                        while not cccd_task_queue.empty():
                            cccd_task_queue.get_nowait()
                            cccd_task_queue.task_done()
                    except:
                        pass

                profiler.start("3. Track_Logic")
                # đã thay đổi
                track_manager.update_tracks([], [], frame_resized, attribute_task_queue=None)
                # đã thay đổi
                profiler.stop("3. Track_Logic")
                
                idle_duration = int(time.time() - idle_start_time) if idle_start_time else 0
                system_status = f"IDLE ({idle_duration}s)"
                status_color = (0, 255, 255)
            
            # ============================================================
            # ACTIVE STATE
            # ============================================================
            else:
                if is_idle:
                    is_idle = False
                    idle_duration = time.time() - idle_start_time if idle_start_time else 0
                    logger.info(f"🚀 [ACTIVE] {len(clean_ids)} people")
                    idle_start_time = None
                
                cccd_queue_size = cccd_task_queue.qsize()
                
                if ai_queue_size > 8 or cccd_queue_size > 4:
                    continue
                
                profiler.start("3a. Pre-Detection")
                current_time = time.time()
                
                for tid, bbox in zip(clean_ids, clean_bboxes):
                    x1, y1, x2, y2 = bbox
                    bbox_area = (x2 - x1) * (y2 - y1)
                    
                    if not frame_skip_controller.should_process_frame(
                        track_id=tid,
                        bbox_area=bbox_area,
                        queue_size=ai_queue_size
                    ):
                        continue
                    
                    needs_collection = False
                    
                    if tid not in track_manager.tracked_objects:
                        needs_collection = True
                        logger.info(f"[CHECK COLLECT] Track {tid} - New track, needs_collection=True")
                    else:
                        obj = track_manager.tracked_objects[tid]
                        person_id = obj.get('final_id', f'Temp_{tid}')
                        
                        # Dùng should_process_track() - đơn giản hơn
                        # Nó check: person chưa matched CCCD và collection chưa done
                        should_process = face_collector.should_process_track(tid)
                        
                        # Thêm log debug
                        col = face_collector.collections.get(tid)
                        col_status = {
                            'exists': col is not None,
                            'is_done': col['is_done'] if col else None,
                            'frame_count': col['frame_count'] if col else 0,
                            'matched': person_id in face_collector.matched_person_ids
                        }
                        
                        if should_process:
                            needs_collection = True
                            if frame_count % 30 == 0:
                                logger.info(f"[CHECK COLLECT] Track {tid} ({person_id}) - should_process=True | {col_status}")
                        else:
                            if frame_count % 30 == 0:
                                logger.info(f"[SKIP COLLECT] Track {tid} ({person_id}) - should_process=False | {col_status}")


                    
                    if needs_collection:
                        pre_detection_stats['total_attempts'] += 1
                        # đã thay đổi
                        # 🔥 EXTRACT FACE: Dùng frame 2K gốc với bbox scaled
                        face_crop, q_score = quick_face_extract(
                            frame_resized=frame_resized,      # 640x480 (reference)
                            bbox_resized=bbox,                # bbox trên 640x480
                            frame_original=frame_original,    # Frame 2K gốc
                            scale_x=scale_x,                  # 4.0
                            scale_y=scale_y,                  # 4.0
                            yunet_detector=yunet_main,
                            min_confidence=0.85,
                            debug_count=frame_count
                        )
                        # đã thay đổi
                        if face_crop is not None:
                            pre_detection_stats['success_count'] += 1
                            
                            if tid in track_manager.tracked_objects:
                                current_person_id = track_manager.tracked_objects[tid].get('final_id', f'Temp_{tid}')
                            else:
                                current_person_id = f'Temp_{tid}'
                            
                            # Biến được đặt tên là 'is_ready'
                            is_ready = face_collector.add_crop(tid, face_crop, current_person_id,q_score)
                            
                            if is_ready:
                                data = face_collector.get_crops(tid)
                                    
                                if data:
                                    try:
                                        cccd_task_queue.put_nowait({
                                            'track_id': tid,
                                            'person_id': data['person_id'],
                                            'face_crops': data['crops'],
                                            'avg_quality': data.get('avg_quality', 0.0),
                                            'timestamp': data.get('timestamp', current_time)
                                        })
                                        pre_detection_stats['sent_to_cccd'] += 1
                                        
                                        # --- SỬA LỖI TẠI ĐÂY ---
                                        # Thay 'result' bằng 'is_ready'
                                        logger.info(
                                            f"📤 [{'⚡INSTANT' if is_ready == 'instant' else 'READY'}] "
                                            f"Sent {data['person_id']} with {len(data['crops'])} crop(s)"
                                        )
                                        
                                    except queue.Full:
                                        pass
                    
                profiler.stop("3a. Pre-Detection")
                
                profiler.start("3b. Track_Logic")

                # 🔥 DEBUG: Before update
                before_count = len(track_manager.tracked_objects)
                logger.info(f"🔄 [TRACK UPDATE] Before: {before_count} tracks")
                # đã thay đổi
                # 🔥 Cập nhật tracks với frame 640x480
                track_manager.update_tracks(
                    track_ids=clean_ids,
                    bboxes=clean_bboxes,
                    frame=frame_resized,  # Worker AI nhận frame 640x480 (chính)
                    attribute_task_queue=attribute_task_queue,
                    frame_original=frame_original, # 🔥 2K FRAME CHO FACE
                    scale_x=scale_x,
                    scale_y=scale_y
                )
                # đã thay đổi
                # 🔥 DEBUG: After update
                after_count = len(track_manager.tracked_objects)
                logger.info(f"🔄 [TRACK UPDATE] After: {after_count} tracks")
                
                # 🔥 REMOVED: AGGRESSIVE SEND TASKS LOOP
                # Logic đã được tích hợp vào track_manager.update_tracks ở trên
                
                profiler.stop("3b. Track_Logic")
                
                # 🔥 CLEANUP GHOST TRACKS
                profiler.start("3b2. Cleanup_Ghost_Tracks")
                
                current_tracked_ids = set(clean_ids)
                all_tracked_ids = set(track_manager.tracked_objects.keys())
                ghost_ids = all_tracked_ids - current_tracked_ids
                
                for ghost_id in ghost_ids:
                    obj_data = track_manager.tracked_objects[ghost_id]
                    
                    if 'ghost_start_time' not in obj_data:
                        obj_data['ghost_start_time'] = current_time
                    
                    ghost_duration = current_time - obj_data['ghost_start_time']
                    
                    if ghost_duration > 0.01:
                        person_id = obj_data.get('final_id', f'Temp_{ghost_id}')
                        logger.info(f"🗑️ [REMOVE] Track {ghost_id} ({person_id}) - Ghost for {ghost_duration:.2f}s")
                        del track_manager.tracked_objects[ghost_id]
                        
                        if ghost_id in face_collector.collections:
                            del face_collector.collections[ghost_id]
                        
                        if ghost_id in frame_skip_controller.last_frame_time:
                            del frame_skip_controller.last_frame_time[ghost_id]
                        if ghost_id in frame_skip_controller.frame_timestamps:
                            del frame_skip_controller.frame_timestamps[ghost_id]
                
                profiler.stop("3b2. Cleanup_Ghost_Tracks")
                
                if frame_count % 50 == 0:
                    logger.info(f"🧹 [PERIODIC CLEANUP] Frame {frame_count}")
                    
                    cleared_results = 0
                    temp_results = []
                    try:
                        while not attribute_result_queue.empty():
                            try:
                                item = attribute_result_queue.get_nowait()
                                temp_results.append(item)
                            except queue.Empty:
                                break
                    except:
                        pass
                    
                    for item in temp_results:
                        try:
                            attribute_result_queue.put_nowait(item)
                        except:
                            cleared_results += 1
                    
                    if cleared_results > 0:
                        logger.warning(f"🗑️ [CLEANUP] Dropped {cleared_results} old results")
                    
                    import psutil
                    process = psutil.Process()
                    mem_mb = process.memory_info().rss / 1024 / 1024
                    logger.info(f"💾 [MEMORY] {mem_mb:.0f} MB | Tracked: {len(track_manager.tracked_objects)}")
                
                profiler.start("3c. Process_Results")
                
                for track_id, obj_data in track_manager.tracked_objects.items():
                    person_id = obj_data.get('final_id')
                    
                    if person_id and not person_id.startswith('Temp_'):
                        state = dual_stream_manager.get_state(person_id)
                        
                        if state and state.get('cccd_name'):
                            if 'cccd_name' not in obj_data or obj_data['cccd_name'] != state['cccd_name']:
                                obj_data['cccd_name'] = state['cccd_name']

                profiler.stop("3c. Process_Results")
                
                if frame_count % 5 == 0:
                    profiler.start("3e. Periodic_LLM")
                    
                    for track_id, obj_data in track_manager.tracked_objects.items():
                        person_id = obj_data.get('final_id')
                        
                        if not person_id or person_id.startswith('Temp_'):
                            continue
                        
                        status = obj_data.get('status', 'pending')
                        if status not in ['identified', 'confirmed', 'tentative']:
                            continue
                        
                        try:
                            dual_stream_manager.send_periodic_update(
                                person_id=person_id,
                                current_frame=frame_count,
                                llm_sender=llm_sender,
                                obj_data=obj_data,
                                db_manager=db_manager
                            )
                        except Exception as e:
                            logger.error(f"❌ Periodic error: {e}")
                    
                    profiler.stop("3e. Periodic_LLM")
                
                if frame_count % 100 == 0:
                    active_ids = set(track_manager.tracked_objects.keys())
                    face_collector.cleanup_old(active_ids)
                    frame_skip_controller.cleanup_old_timestamps(active_ids)
                
                system_status = f"ACTIVE ({len(clean_ids)})"
                status_color = (0, 255, 0)
            
            # Visualization trên frame 640x480 - với CCCD metadata priority
            vis_frame = draw_tracked_objects(
                frame_resized.copy(), 
                track_manager.tracked_objects,
                db_manager=db_manager
            )
            # stats, cpu_p, mem_mb = profiler.get_stats()
            # fps_est = 1000 / (stats.get("Total_Frame", 1) + 1e-5)
            # # đã thay đổi
            # buffer_stats = frame_buffer.get_stats()

            # cv2.rectangle(vis_frame, (5, 5), (285, 165), (0, 0, 0), -1)
            # cv2.putText(vis_frame, f"SYS: {system_status[:15]}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)
            # cv2.putText(vis_frame, f"FPS:{fps_est:.1f} CPU:{cpu_p:.0f}%", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            # cv2.putText(vis_frame, f"RAM:{mem_mb:.0f}MB Q:{attribute_task_queue.qsize()}/{cccd_task_queue.qsize()}", (10, 71), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # if pre_detection_stats['total_attempts'] > 0:
            #     success_rate = (pre_detection_stats['success_count'] / pre_detection_stats['total_attempts']) * 100
            #     cv2.putText(vis_frame, f"Face:{pre_detection_stats['success_count']}/{pre_detection_stats['total_attempts']} ({success_rate:.0f}%)", (10, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            # success_rate_llm = 0
            # if (llm_sender.total_sent + llm_sender.total_failed) > 0:
            #     success_rate_llm = (llm_sender.total_sent / (llm_sender.total_sent + llm_sender.total_failed)) * 100

            # llm_color = (0, 255, 0) if success_rate_llm > 90 else (0, 165, 255)
            # cv2.putText(vis_frame, f"LLM: {llm_sender.total_sent}S/{llm_sender.total_failed}F ({success_rate_llm:.0f}%)", (10, 117), cv2.FONT_HERSHEY_SIMPLEX, 0.5, llm_color, 1)
            # cv2.putText(vis_frame, f"Frame: {frame_count}", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
            
            # latency_ms = buffer_stats['latency_estimate'] * 1000
            # camera_status = "📡 OK" if cap.isOpened() else "📡 RECONNECTING..."
            # camera_color = (0, 255, 0) if cap.isOpened() else (0, 165, 255)
            # cv2.putText(vis_frame, f"Camera: {camera_status} | Latency: {latency_ms:.0f}ms", (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.4, camera_color, 1)

            # profiler.stop("3d. Draw")
            cv2.imshow("System", vis_frame)
            
            # KEYBOARD
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == ord('Q'):
                logger.info("🛑 Quit")
                break

            if frame_count % 100 == 0 and frame_count > 0:
                logger.info("\n" + "="*60)
                logger.info("📊 [QUALITY STATISTICS REPORT]")
                logger.info("="*60)
                
                # ReID Quality
                total_reid = reid_quality_stats['total']
                if total_reid > 0:
                    accept_rate_reid = (reid_quality_stats['accepted'] / total_reid) * 100
                    logger.info(
                        f"\n🚶 [REID BODY QUALITY]\n"
                        f"   Total processed: {total_reid}\n"
                        f"   ✅ Accepted: {reid_quality_stats['accepted']} ({accept_rate_reid:.1f}%)\n"
                        f"   ❌ Rejected:\n"
                        f"      - Blur: {reid_quality_stats['rejected_blur']}\n"
                        f"      - Dark: {reid_quality_stats['rejected_dark']}\n"
                        f"      - Low contrast: {reid_quality_stats['rejected_contrast']}\n"
                        f"      - Too small: {reid_quality_stats['rejected_small']}\n"
                        f"      - Overexposed: {reid_quality_stats['rejected_overexposed']}"
                    )
                
                # Face Quality
                total_face = face_quality_stats['total']
                if total_face > 0:
                    accept_rate_face = (face_quality_stats['accepted'] / total_face) * 100
                    logger.info(
                        f"\n😊 [FACE QUALITY]\n"
                        f"   Total processed: {total_face}\n"
                        f"   ✅ Accepted: {face_quality_stats['accepted']} ({accept_rate_face:.1f}%)\n"
                        f"   ❌ Rejected:\n"
                        f"      - Blur/Dark: {face_quality_stats['rejected_blur']}\n"
                        f"      - Low confidence (<0.65): {face_quality_stats['rejected_low_conf']}"
                    )
                
                logger.info("="*60 + "\n")
                
                # 🔥 OPTIONAL: Reset stats mỗi 500 frames để tránh overflow
                if frame_count % 500 == 0:
                    reid_quality_stats = {k: 0 for k in reid_quality_stats}
                    face_quality_stats = {k: 0 for k in face_quality_stats}
                    logger.info("🔄 [RESET] Quality stats reset for next 500 frames\n")
            
            profiler.stop("Total_Frame")
            
            if frame_count % 30 == 0:
                profiler.print_report()
    
    except KeyboardInterrupt:
        logger.info("\n🛑 Interrupted")
    
    except Exception as e:
        logger.error(f"❌ Fatal: {e}")
        traceback.print_exc()
    
    finally:
        logger.info("\n🧹 Cleanup...")
        cap.release()
        cv2.destroyAllWindows()
        logger.info("✅ Done")

if __name__ == "__main__":
    main()
