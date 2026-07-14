import argparse
import asyncio
import queue
import threading
import time
import traceback

import cv2
import config

from core.attributes import AttributesManager
from core.cccd.recognition_new import DualStreamManager, FastCCCDRecognition
from core.features import Analyzer
from core.tracker import TrackManager
from draw import draw_tracked_objects
from main_dual_stream import (
    FaceCropsCollector,
    FrameSkipController,
    SmartFrameBuffer,
    apply_cccd_result_to_track,
    combined_analysis_worker,
    fast_cccd_worker,
    logger,
    quick_face_extract,
    result_processing_worker,
)
from utils.centerface import YuNetDetector
from utils.profiler import ResourceProfiler
from config.vector_database import VectorDatabase_Manager

try:
    from ultralytics import YOLO
except ImportError:
    print("Missing ultralytics. Install dependencies in the project venv first.")
    raise


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the dual-stream tracker pipeline with a local webcam."
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--camera-width", type=int, default=1280)
    parser.add_argument("--camera-height", type=int, default=720)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument(
        "--backend",
        choices=["auto", "dshow", "msmf", "any"],
        default="auto",
        help="Windows webcam backend. auto tries DirectShow, MSMF, then default.",
    )
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N processed frames. 0 means run until Q/Ctrl+C.",
    )
    parser.add_argument(
        "--dry-run-init",
        action="store_true",
        help="Initialize models/workers, then exit before opening webcam.",
    )
    return parser.parse_args()


def _backend_candidates(name):
    if name == "dshow":
        return [("DirectShow", cv2.CAP_DSHOW)]
    if name == "msmf":
        return [("MSMF", cv2.CAP_MSMF)]
    if name == "any":
        return [("Default", None)]
    return [
        ("DirectShow", cv2.CAP_DSHOW),
        ("MSMF", cv2.CAP_MSMF),
        ("Default", None),
    ]


def open_webcam(args):
    for backend_name, backend_id in _backend_candidates(args.backend):
        if backend_id is None:
            cap = cv2.VideoCapture(args.camera_index)
        else:
            cap = cv2.VideoCapture(args.camera_index, backend_id)

        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
        cap.set(cv2.CAP_PROP_FPS, args.camera_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)

        logger.info(
            "Webcam opened: index=%s backend=%s resolution=%sx%s fps=%.1f",
            args.camera_index,
            backend_name,
            actual_width,
            actual_height,
            actual_fps,
        )
        return cap

    return None


def clear_queue(work_queue):
    try:
        while not work_queue.empty():
            work_queue.get_nowait()
            work_queue.task_done()
    except Exception:
        pass


class DisabledJsonSender:
    """No-op sender to keep the pipeline running without sending LLM JSON."""

    total_sent = 0
    total_failed = 0

    def send_json(self, *args, **kwargs):
        return False

    def send_custom_message(self, *args, **kwargs):
        return False


def sync_cccd_state_to_track(obj_data, track_id, dual_stream_manager, db_manager):
    """Copy CCCD Faiss match data back to the active track for display."""
    final_id = obj_data.get("final_id", f"Temp_{track_id}")
    temp_id = f"Temp_{track_id}"

    candidate_ids = []
    for person_id in (final_id, temp_id):
        if person_id and person_id not in candidate_ids:
            candidate_ids.append(person_id)

    for person_id in candidate_ids:
        state = dual_stream_manager.get_state(person_id)
        if not state or not state.get("cccd_data"):
            continue

        cccd_result = state["cccd_data"]
        if final_id and not final_id.startswith("Temp_") and cccd_result.get("person_id") != final_id:
            dual_stream_manager.remap_person_id(cccd_result.get("person_id"), final_id)
            cccd_result = cccd_result.copy()
            cccd_result["person_id"] = final_id

            if not db_manager.get_metadata(final_id).get("cccd_matched"):
                dual_stream_manager.on_cccd_result(cccd_result)

        apply_cccd_result_to_track(obj_data, cccd_result)
        return True

    if final_id and not final_id.startswith("Temp_"):
        db_meta = db_manager.get_metadata(final_id)
        if db_meta and db_meta.get("cccd_matched"):
            obj_data.update({
                "cccd_matched": True,
                "cccd_name": db_meta.get("cccd_name", "Unknown"),
                "cccd_age": db_meta.get("cccd_age", "unknown"),
                "cccd_gender": db_meta.get("cccd_gender", "unknown"),
                "cccd_race": db_meta.get("cccd_race", "unknown"),
                "cccd_country": db_meta.get("cccd_country", "unknown"),
                "cccd_number": db_meta.get("cccd_number", "Unknown"),
                "cccd_confidence": db_meta.get("cccd_confidence", 0.0),
            })
            return True

    return False


def main():
    args = parse_args()
    print("=== DUAL STREAM TRACKER: WEBCAM MODE ===\n")

    profiler = ResourceProfiler()
    frame_count = 0
    is_idle = False
    idle_start_time = None
    yolo_width = config.YOLO_WIDTH
    yolo_height = config.YOLO_HEIGHT
    frame_buffer = SmartFrameBuffer(max_size=10)

    consecutive_failures = 0
    max_consecutive_failures = 100
    reid_quality_stats = {
        "total": 0,
        "accepted": 0,
        "rejected_blur": 0,
        "rejected_dark": 0,
        "rejected_contrast": 0,
        "rejected_small": 0,
        "rejected_overexposed": 0,
    }
    face_quality_stats = {
        "total": 0,
        "accepted": 0,
        "rejected_blur": 0,
        "rejected_low_conf": 0,
    }

    cap = None

    try:
        logger.info("Init databases...")
        db_manager = VectorDatabase_Manager(index_dir=config.FAISS_INDEX_DIR)
        cccd_db_manager = VectorDatabase_Manager(index_dir=config.CCCD_FAISS_INDEX_DIR)
        logger.info("Databases ready")

        frame_skip_controller = FrameSkipController(
            max_age_ms=config.CLOTHING_ANALYSIS_INTERVAL * 1000
        )
        logger.info("Frame Skip Controller ready")

        reid_face_analyzer = Analyzer()
        attributes_manager = AttributesManager(
            reid_face_analyzer=reid_face_analyzer,
            db_manager=db_manager,
        )
        attributes_manager.profiler = profiler
        reid_face_analyzer.profiler = profiler

        cccd_task_queue = queue.Queue(maxsize=config.MAX_CCCD_QUEUE_SIZE)
        attribute_task_queue = queue.Queue(maxsize=config.MAX_ATTRIBUTE_QUEUE_SIZE)
        attribute_result_queue = queue.Queue()
        logger.info("Queues ready")

        logger.info("Loading models...")
        asyncio.run(attributes_manager.load_models())
        yolo_model = YOLO(config.YOLO_MODEL_PATH)
        yunet_main = YuNetDetector(
            model_path=config.YuNet_MODEL_PATH,
            input_size=(640, 640),
            score_threshold=0.6,
            nms_threshold=0.85,
        )
        logger.info("Models loaded")

        llm_sender = DisabledJsonSender()
        logger.info("LLM JSON sending disabled")

        mobilefacenet = attributes_manager.reid_face_analyzer.face_model
        fast_cccd = FastCCCDRecognition(
            cccd_db_manager=cccd_db_manager,
            mobilefacenet_model=mobilefacenet,
            top_k=5,
            threshold=0.58,
        )
        cccd_count = cccd_db_manager.count_total_vectors(config.CCCD_FACE_NAMESPACE)
        logger.info("CCCD ready: %s vectors", cccd_count)

        dual_stream_manager = DualStreamManager(db_manager=db_manager)
        face_collector = FaceCropsCollector()

        last_id = db_manager.get_max_person_id()
        track_manager = TrackManager(
            attributes_manager,
            db_manager,
            dual_stream_manager=dual_stream_manager,
            llm_sender=llm_sender,
        )
        track_manager.next_person_id = last_id + 1
        track_manager.frame_skip_controller = frame_skip_controller
        logger.info("Track Manager ready")

        result_worker = threading.Thread(
            target=result_processing_worker,
            args=(
                attribute_result_queue,
                track_manager,
                reid_quality_stats,
                face_quality_stats,
            ),
            daemon=True,
            name="Result-Worker",
        )
        result_worker.start()

        cccd_worker = threading.Thread(
            target=fast_cccd_worker,
            args=(
                cccd_task_queue,
                fast_cccd,
                llm_sender,
                dual_stream_manager,
                track_manager,
                face_collector,
            ),
            daemon=True,
            name="CCCD-Worker",
        )
        cccd_worker.start()

        ai_worker = threading.Thread(
            target=combined_analysis_worker,
            args=(
                attribute_task_queue,
                attribute_result_queue,
                attributes_manager,
                track_manager,
                face_collector,
                cccd_task_queue,
            ),
            daemon=True,
            name="AI-Worker",
        )
        ai_worker.start()
        logger.info("Workers started")

        if args.dry_run_init:
            logger.info("Dry-run init completed. Exiting before webcam open.")
            return

        cap = open_webcam(args)
        if cap is None:
            raise RuntimeError(
                f"Cannot open webcam index {args.camera_index}. "
                "Try --camera-index 1 or --backend msmf."
            )

        logger.info("SYSTEM READY. Press Q to quit.")

        yolo_frame_counter = 0
        last_yolo_results = None
        last_frame_time = time.time()
        reconnect_notified = False
        pre_detection_stats = {
            "total_attempts": 0,
            "success_count": 0,
            "sent_to_cccd": 0,
        }

        while True:
            profiler.start("Total_Frame")

            profiler.start("1. Read_Cam")
            ret, frame_original = cap.read()
            profiler.stop("1. Read_Cam")

            if not ret or frame_original is None:
                consecutive_failures += 1

                if not reconnect_notified:
                    logger.warning("Webcam read failed. Attempting reconnect...")
                    reconnect_notified = True

                if consecutive_failures >= max_consecutive_failures or not cap.isOpened():
                    cap.release()
                    time.sleep(1.0)
                    cap = open_webcam(args)
                    consecutive_failures = 0 if cap is not None else consecutive_failures
                    reconnect_notified = cap is None

                time.sleep(0.01)
                continue

            consecutive_failures = 0
            if reconnect_notified:
                logger.info("Webcam stream restored.")
                reconnect_notified = False

            frame_resized = cv2.resize(frame_original, (yolo_width, yolo_height))
            scale_x = frame_original.shape[1] / yolo_width
            scale_y = frame_original.shape[0] / yolo_height

            frame_buffer.put(frame_resized)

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

            latest_frame = frame_buffer.get_latest()
            if latest_frame is None:
                continue
            frame_resized = latest_frame

            should_run_yolo = (
                yolo_frame_counter % (config.YOLO_SKIP_FRAMES + 1) == 0
            )

            if should_run_yolo:
                profiler.start("2. YOLO_Track")
                results = yolo_model.track(
                    frame_resized,
                    persist=True,
                    verbose=False,
                    conf=0.45,
                    iou=0.4,
                    classes=[0],
                    tracker=config.TRACKER_CONFIG_PATH,
                )
                last_yolo_results = results
                profiler.stop("2. YOLO_Track")
            else:
                if last_yolo_results is None:
                    continue
                results = last_yolo_results

            track_ids, bboxes, raw_confs = [], [], []
            if results[0].boxes.id is not None:
                track_ids = results[0].boxes.id.int().cpu().tolist()
                raw_confs = results[0].boxes.conf.cpu().numpy()
                for box in results[0].boxes.xyxy.cpu().numpy():
                    bboxes.append([int(box[0]), int(box[1]), int(box[2]), int(box[3])])

            clean_ids, clean_bboxes = [], []
            for tid, bbox, conf in zip(track_ids, bboxes, raw_confs):
                x1, y1, x2, y2 = bbox
                area = (x2 - x1) * (y2 - y1)

                if area > 80000:
                    min_conf = 0.40
                elif area > 40000:
                    min_conf = 0.45
                else:
                    min_conf = 0.50

                if conf >= min_conf and config.MIN_BBOX_AREA < area < config.MAX_BBOX_AREA:
                    clean_ids.append(tid)
                    clean_bboxes.append(bbox)

            if frame_count % 30 == 0:
                logger.info(
                    "[DETECTION] Frame %s: Total=%s | Clean=%s",
                    frame_count,
                    len(track_ids),
                    len(clean_ids),
                )

            if frame_count % 10 == 0 and attribute_task_queue.qsize() > 5:
                frame_skip_controller.cleanup_old_frames(attribute_task_queue)

            if not clean_ids:
                if not is_idle:
                    is_idle = True
                    idle_start_time = time.time()
                    clear_queue(attribute_task_queue)
                    clear_queue(cccd_task_queue)

                profiler.start("3. Track_Logic")
                track_manager.update_tracks(
                    [],
                    [],
                    frame_resized,
                    attribute_task_queue=None,
                )
                profiler.stop("3. Track_Logic")

                idle_duration = int(time.time() - idle_start_time) if idle_start_time else 0
                system_status = f"IDLE ({idle_duration}s)"
            else:
                if is_idle:
                    is_idle = False
                    logger.info("[ACTIVE] %s people", len(clean_ids))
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
                        queue_size=ai_queue_size,
                    ):
                        continue

                    needs_collection = False
                    if tid not in track_manager.tracked_objects:
                        needs_collection = True
                    else:
                        obj = track_manager.tracked_objects[tid]
                        person_id = obj.get("final_id", f"Temp_{tid}")
                        needs_collection = face_collector.should_process_track(tid)
                        if frame_count % 30 == 0:
                            logger.info(
                                "[COLLECT CHECK] Track %s (%s) needs=%s",
                                tid,
                                person_id,
                                needs_collection,
                            )

                    if needs_collection:
                        pre_detection_stats["total_attempts"] += 1
                        face_crop, q_score = quick_face_extract(
                            frame_resized=frame_resized,
                            bbox_resized=bbox,
                            frame_original=frame_original,
                            scale_x=scale_x,
                            scale_y=scale_y,
                            yunet_detector=yunet_main,
                            min_confidence=0.85,
                            debug_count=frame_count,
                        )

                        if face_crop is not None:
                            pre_detection_stats["success_count"] += 1
                            if tid in track_manager.tracked_objects:
                                current_person_id = track_manager.tracked_objects[
                                    tid
                                ].get("final_id", f"Temp_{tid}")
                            else:
                                current_person_id = f"Temp_{tid}"

                            is_ready = face_collector.add_crop(
                                tid,
                                face_crop,
                                current_person_id,
                                q_score,
                            )

                            if is_ready:
                                data = face_collector.get_crops(tid)
                                if data:
                                    try:
                                        cccd_task_queue.put_nowait(
                                            {
                                                "track_id": tid,
                                                "person_id": data["person_id"],
                                                "face_crops": data["crops"],
                                                "avg_quality": data.get(
                                                    "avg_quality",
                                                    0.0,
                                                ),
                                                "timestamp": data.get(
                                                    "timestamp",
                                                    current_time,
                                                ),
                                            }
                                        )
                                        pre_detection_stats["sent_to_cccd"] += 1
                                    except queue.Full:
                                        logger.warning("CCCD queue is full")

                profiler.stop("3a. Pre-Detection")

                profiler.start("3b. Track_Logic")
                track_manager.update_tracks(
                    track_ids=clean_ids,
                    bboxes=clean_bboxes,
                    frame=frame_resized,
                    attribute_task_queue=attribute_task_queue,
                    frame_original=frame_original,
                    scale_x=scale_x,
                    scale_y=scale_y,
                )
                profiler.stop("3b. Track_Logic")

                profiler.start("3b2. Cleanup_Ghost_Tracks")
                current_tracked_ids = set(clean_ids)
                all_tracked_ids = set(track_manager.tracked_objects.keys())
                ghost_ids = all_tracked_ids - current_tracked_ids

                for ghost_id in ghost_ids:
                    obj_data = track_manager.tracked_objects[ghost_id]
                    if "ghost_start_time" not in obj_data:
                        obj_data["ghost_start_time"] = current_time

                    ghost_duration = current_time - obj_data["ghost_start_time"]
                    if ghost_duration > 0.01:
                        person_id = obj_data.get("final_id", f"Temp_{ghost_id}")
                        logger.info(
                            "[REMOVE] Track %s (%s) - Ghost for %.2fs",
                            ghost_id,
                            person_id,
                            ghost_duration,
                        )
                        del track_manager.tracked_objects[ghost_id]
                        face_collector.collections.pop(ghost_id, None)
                        frame_skip_controller.last_frame_time.pop(ghost_id, None)
                        frame_skip_controller.frame_timestamps.pop(ghost_id, None)

                profiler.stop("3b2. Cleanup_Ghost_Tracks")

                if frame_count % 50 == 0:
                    logger.info(
                        "[MEMORY] Tracked=%s AI_Q=%s CCCD_Q=%s",
                        len(track_manager.tracked_objects),
                        attribute_task_queue.qsize(),
                        cccd_task_queue.qsize(),
                    )

                profiler.start("3c. Process_Results")
                for track_id, obj_data in track_manager.tracked_objects.items():
                    sync_cccd_state_to_track(
                        obj_data=obj_data,
                        track_id=track_id,
                        dual_stream_manager=dual_stream_manager,
                        db_manager=db_manager,
                    )
                profiler.stop("3c. Process_Results")

                if frame_count % 100 == 0:
                    active_ids = set(track_manager.tracked_objects.keys())
                    face_collector.cleanup_old(active_ids)
                    frame_skip_controller.cleanup_old_timestamps(active_ids)

                system_status = f"ACTIVE ({len(clean_ids)})"

            vis_frame = draw_tracked_objects(
                frame_resized.copy(),
                track_manager.tracked_objects,
                db_manager=db_manager,
            )

            if not args.no_display:
                cv2.putText(
                    vis_frame,
                    f"WEBCAM | {system_status} | Frame {frame_count}",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    1,
                )
                cv2.imshow("System - Webcam", vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    logger.info("Quit requested")
                    break

            if frame_count % 100 == 0 and frame_count > 0:
                logger.info(
                    "[QUALITY] ReID accepted=%s/%s | Face accepted=%s/%s",
                    reid_quality_stats["accepted"],
                    reid_quality_stats["total"],
                    face_quality_stats["accepted"],
                    face_quality_stats["total"],
                )

            profiler.stop("Total_Frame")
            if frame_count % 30 == 0:
                profiler.print_report()

            if args.max_frames > 0 and frame_count >= args.max_frames:
                logger.info("Reached --max-frames=%s", args.max_frames)
                break

    except KeyboardInterrupt:
        logger.info("Interrupted")
    except Exception as exc:
        logger.error("Fatal: %s", exc)
        traceback.print_exc()
    finally:
        logger.info("Cleanup...")
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        logger.info("Done")


if __name__ == "__main__":
    main()
