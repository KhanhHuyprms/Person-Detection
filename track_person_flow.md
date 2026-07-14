# Luong hoat dong va cach xu ly track person

Tai lieu nay mo ta cach he thong xu ly mot nguoi tu luc webcam/camera doc frame, YOLO tao `track_id`, cho den khi track duoc cap nhat, phan tich AI, gan `Person_x`, va bi xoa khi bien mat.

## 1. Tong quan luong chay

```mermaid
flowchart TD
    A[Doc frame tu webcam/camera] --> B[Resize frame ve YOLO_WIDTH x YOLO_HEIGHT]
    B --> C[YOLO track person]
    C --> D[Lay track_ids + bboxes + confidence]
    D --> E[Loc bbox hop le]
    E --> F{Co nguoi?}

    F -- Khong --> G[IDLE: clear queue + update_tracks rong]
    F -- Co --> H[ACTIVE: pre-detect face CCCD]

    H --> I[TrackManager.update_tracks]
    I --> J[tracked_objects]
    I --> K[attribute_task_queue]
    K --> L[AI Worker phan tich person]
    L --> M[attribute_result_queue]
    M --> N[Result Worker]
    N --> O[Luu vector + history]
    O --> P[Consolidate attributes]
    P --> Q[Identify/Register Person]
    Q --> R[Draw tracked objects]
```

## 2. Cac khoi chinh

- `main_dual_stream_webcam.py`: entrypoint chay bang webcam, doc frame, chay YOLO, goi `TrackManager.update_tracks()`.
- `TrackManager`: quan ly toan bo track person trong bien `tracked_objects`.
- `combined_analysis_worker()`: lay task AI tu `attribute_task_queue`.
- `result_processing_worker()`: nhan ket qua AI, luu vector, consolidate, va trigger identify.
- `FaceCropsCollector`: gom crop mat de match CCCD.
- `draw_tracked_objects()`: ve bbox va thong tin track/person len frame.

## 3. Luong frame vao he thong

1. Doc `frame_original` tu webcam/camera.
2. Resize ve `frame_resized` theo `config.YOLO_WIDTH`, `config.YOLO_HEIGHT`.
3. Tinh:

```python
scale_x = frame_original.shape[1] / YOLO_WIDTH
scale_y = frame_original.shape[0] / YOLO_HEIGHT
```

4. Day `frame_resized` vao `SmartFrameBuffer`.
5. Neu queue AI dang day, tang `min_interval` de giam toc xu ly.
6. Chay YOLO theo frame skip:
   - Den luot thi goi `yolo_model.track(...)`.
   - Chua den luot thi dung lai `last_yolo_results`.

## 4. YOLO tao track person nhu the nao

YOLO tracking tra ve:

- `track_ids`: ID tam thoi cua tracker, vi du `1`, `2`, `3`.
- `bboxes`: bbox tren frame resize, dang `[x1, y1, x2, y2]`.
- `raw_confs`: confidence cua detection.

He thong chi giu bbox hop le:

1. Dien tich bbox phai nam trong `config.MIN_BBOX_AREA` va `config.MAX_BBOX_AREA`.
2. Confidence toi thieu thay doi theo kich thuoc bbox:
   - bbox lon: nguong thap hon.
   - bbox nho/xa camera: nguong cao hon.

Ket qua sau loc:

```python
clean_ids
clean_bboxes
```

Day moi la danh sach person duoc dua vao track logic.

## 5. Trang thai IDLE va ACTIVE

### IDLE

Neu `clean_ids` rong:

1. He thong chuyen sang IDLE.
2. Clear `attribute_task_queue` va `cccd_task_queue`.
3. Goi:

```python
track_manager.update_tracks([], [], frame_resized, attribute_task_queue=None)
```

4. Khong tao task AI moi.

### ACTIVE

Neu co `clean_ids`:

1. Pre-detect face de gom crop cho CCCD.
2. Goi `TrackManager.update_tracks(...)`.
3. Cleanup ghost tracks.
4. Sync metadata CCCD vao `tracked_objects`.
5. Ve ket qua bang `draw_tracked_objects()`.

## 6. Cau truc mot track person

Mot track duoc luu trong:

```python
track_manager.tracked_objects[track_id]
```

Khi track moi xuat hien, `TrackManager.update_tracks()` tao object:

```python
{
    "status": "pending",
    "final_id": "Temp_<track_id>",
    "bbox": bbox,
    "reid_vectors": deque(...),
    "face_vectors": deque(...),
    "disappeared_frames": 0,
    "quality_score": 0.0,
    "history_attributes": deque(maxlen=30),
    "final_attributes": None,
    "frames_since_last_attr_analysis": 4,
    "last_analysis_frame": 0,
}
```

Y nghia cac field quan trong:

- `track_id`: ID tracker tam thoi do YOLO/BOTSort tao.
- `final_id`: ID nguoi trong database. Ban dau la `Temp_x`, sau do co the thanh `Person_x`.
- `status`: trang thai dinh danh cua track.
- `bbox`: vi tri nguoi tren frame resize.
- `reid_vectors`: vector toan than.
- `face_vectors`: vector khuon mat.
- `history_attributes`: lich su ket qua AI.
- `final_attributes`: attribute da tong hop sau consolidate.
- `disappeared_frames`: so frame track vang mat.

## 7. Vong doi cua status

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> identified: co vector + identify/register thanh cong
    identified --> confirmed: attributes on dinh, consolidator xac nhan
    confirmed --> confirmed: cap nhat nhe / luu them vector neu can
```

### `pending`

Track moi, chua biet la ai.

He thong uu tien:

- Gui task AI som.
- Lay face vector / reid vector.
- Gom attribute gender/age/race.
- Thu match DB hoac tao person moi.

### `identified`

Track da co `final_id` that, vi du `Person_12`, nhung chua chac attributes da on dinh.

He thong:

- Tiep tuc cap nhat history.
- Consolidate attributes.
- Luu vector neu DB chua du.

### `confirmed`

Track da du on dinh.

He thong:

- Giam tan suat xu ly.
- Co the chi cap nhat nhe.
- Neu du dieu kien fully locked thi bo qua task AI.

## 8. `TrackManager.update_tracks()` xu ly track nhu the nao

Ham nay la trung tam xu ly track person.

### Buoc 1: Tang frame count

```python
self.global_frame_count += 1
current_track_ids = set(track_ids)
```

### Buoc 2: Neu khong co nguoi

Neu `track_ids` rong:

- Clear queue AI neu co.
- Return.

### Buoc 3: Tao track moi

Neu `track_id` chua co trong `tracked_objects`:

- Tao object moi.
- Gan `status = "pending"`.
- Gan `final_id = "Temp_<track_id>"`.
- Khoi tao deque luu vector/history.

### Buoc 4: Cap nhat track cu

Neu `track_id` da ton tai:

- Cap nhat `bbox`.
- Reset `disappeared_frames = 0`.
- Tang `frames_since_last_attr_analysis`.

### Buoc 5: Quyet dinh co gui AI task khong

Theo `status`:

- `pending`: gui nhanh hon de co du lieu identify.
- `identified`: gui thua hon.
- `confirmed`: gui nhe hoac skip neu fully locked.

Ngoai ra con bi chan neu:

- Queue AI qua day.
- `FrameSkipController` bao skip.
- Person da fully locked.

### Buoc 6: Tao task AI

Task day vao `attribute_task_queue`:

```python
{
    "track_id": track_id,
    "frame_resized": frame.copy(),
    "frame_original": frame_for_face,
    "bbox_resized": bbox,
    "bbox_original": bbox_original,
    "person_id": target_id,
    "confirmed_status": obj_data["status"],
    "created_at_frame": self.global_frame_count,
    "timestamp": current_time,
}
```

`bbox_original` duoc scale tu bbox resize len frame goc bang `scale_x`, `scale_y`.

### Buoc 7: Cleanup track bien mat

Sau khi xu ly cac track hien tai:

```python
disappeared_ids = set(self.tracked_objects.keys()) - current_track_ids
```

Voi moi track bien mat:

- Tang `disappeared_frames`.
- Neu vuot nguong thi xoa khoi `tracked_objects`.
- Neu da co `Person_x`, save database.

## 9. AI Worker xu ly person task

`combined_analysis_worker()` lay task tu `attribute_task_queue`.

Flow:

1. Lay task.
2. Bo task cu hon `MAX_TASK_AGE`.
3. Bo task neu `track_id` khong con ton tai.
4. Goi:

```python
analyzer.analyze_person_by_bbox(
    frame_resized=frame_resized,
    frame_original=frame_original,
    bbox_resized=bbox_resized,
    bbox_original=bbox_original,
    person_id=task["person_id"],
    confirmed_status=task.get("confirmed_status", "pending"),
)
```

5. Neu co result, day vao:

```python
attribute_result_queue.put((track_id, result))
```

## 10. Result Worker cap nhat track

`result_processing_worker()` nhan `(track_id, result)`.

Flow:

1. Kiem tra track con ton tai.
2. Lay `obj_data = tracked_objects[track_id]`.
3. Luu `reid_vector` vao `obj_data["reid_vectors"]`.
4. Luu `face_vector` vao `obj_data["face_vectors"]`.
5. Append result vao `history_attributes`.
6. Goi:

```python
track_manager.consolidator.consolidate(obj_data)
```

7. Neu `status == "pending"` va da co vector/history, goi:

```python
track_manager._identify_or_register(track_id)
```

## 11. Identify/Register person

`_identify_or_register(track_id)` doi track tu `Temp_x` sang person that.

Thu tu xu ly:

1. Lay `obj_data`.
2. Neu da `confirmed` va khong con la Temp thi return.
3. Lay query vector:
   - ReID query tu `reid_vectors`.
   - Face query tu `face_vectors`.
4. Thu rematch voi confirmed person gan day.
5. Neu rematch thanh cong:
   - Gan `final_id`.
   - Gan `status = "identified"`.
   - Luu vector.
   - Consolidate.
6. Neu rematch fail:
   - Search face DB.
   - Search ReID DB.
7. Chon ID theo uu tien:
   - Face va ReID cung match mot ID: dung ID do.
   - Face score cao: uu tien face.
   - Neu face khong tot: fallback ReID.
8. Neu tim thay ID cu:
   - Gan `final_id = matched_id`.
   - Gan `status = "identified"`.
9. Neu khong tim thay:
   - Tao `Person_<next_person_id>`.
   - Tang `next_person_id`.
   - Gan `status = "identified"`.

## 12. CCCD face collection lien quan track person

Truoc khi `update_tracks()`, main loop thu crop mat:

1. Voi moi `track_id`, kiem tra co can thu crop khong.
2. Goi `quick_face_extract()` de:
   - Scale bbox len frame goc.
   - Crop nguoi.
   - Detect face bang YuNet.
   - Align face 112x112.
3. Day crop vao `FaceCropsCollector`.
4. Khi du batch, day task vao `cccd_task_queue`.
5. `fast_cccd_worker()` match voi DB CCCD.
6. Neu match:
   - Luu CCCD metadata vao `DualStreamManager`.
   - Dung collection cho person da match.

LLM JSON sending trong `main_dual_stream_webcam.py` da duoc disable, nen buoc CCCD chi cap nhat state/DB, khong gui JSON ra server LLM.

## 13. Cach xu ly track person dung trong code

Khi can xu ly mot person dang track, nen dua logic theo thu tu nay:

1. Dung `track_id` de truy cap:

```python
obj_data = track_manager.tracked_objects.get(track_id)
```

2. Neu `obj_data is None`, bo qua vi track da bien mat.
3. Lay ID hien tai:

```python
person_id = obj_data.get("final_id", f"Temp_{track_id}")
```

4. Neu `person_id.startswith("Temp_")`, nguoi nay chua duoc dinh danh.
5. Neu `status == "pending"`, uu tien thu vector/attribute.
6. Neu `status == "identified"`, co the luu vector va consolidate them.
7. Neu `status == "confirmed"`, han che xu ly nang, chi update can thiet.
8. Khong nen sua truc tiep `track_id`; neu can doi danh tinh, sua `final_id`.
9. Khi xoa track, can xoa cac state phu:

```python
del track_manager.tracked_objects[track_id]
face_collector.collections.pop(track_id, None)
frame_skip_controller.last_frame_time.pop(track_id, None)
frame_skip_controller.frame_timestamps.pop(track_id, None)
```

## 14. Dieu kien de track person chay on dinh

- Camera phai doc frame on dinh.
- YOLO model va tracker config phai dung.
- `config.MIN_BBOX_AREA` / `MAX_BBOX_AREA` khong qua chat.
- Queue AI khong duoc de tran qua lau.
- `FrameSkipController` khong nen skip qua manh voi nguoi nho/xa.
- `tracked_objects` phai duoc cleanup khi track bien mat.
- Task AI cu phai bi bo qua de tranh cap nhat nham nguoi.
- Khi dung frame goc va frame resize, luon giu dung cap:
  - `frame_resized` + `bbox_resized`
  - `frame_original` + `bbox_original`

## 15. Checklist debug track person

Neu track person khong chay dung, kiem tra theo thu tu:

1. YOLO co detect person khong?
   - Log `Total` va `Clean`.
2. Bbox co bi filter bo het khong?
   - Kiem tra area/confidence.
3. `track_ids` co ton tai khong?
   - Neu `results[0].boxes.id is None`, tracker chua gan ID.
4. `tracked_objects` co tao entry moi khong?
   - Tim log `Track moi`.
5. `attribute_task_queue` co task khong?
   - Neu queue rong mai, check throttle/FrameSkipController.
6. AI worker co nhan task khong?
   - Tim log `Received task for Track`.
7. Result worker co nhan result khong?
   - Tim log `Processing result for Track`.
8. Co vector khong?
   - Kiem tra `ReID` va `Face` count trong log.
9. `_identify_or_register()` co duoc goi khong?
   - Neu khong, co the thieu vector/history.
10. Track co bi xoa qua nhanh khong?
   - Kiem tra `disappeared_frames`, ghost cleanup.

