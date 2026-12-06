# PHASE 0 – AUDIT (chỉ đọc) – VLA Navigation LightNav-0 trên robot Mecanum 4 bánh

> Ngày audit: 2026-12-06. Không có file nào trong `src/` bị sửa. Chỉ tạo file này.

**Phạm vi đã đọc và các phát hiện về tình trạng repo (quan trọng):**

| Hạng mục | Tình trạng thực tế |
|---|---|
| `src/vla_web_oneclick/` | Bản đang chạy = **r22_base + bản vá stop_only**. Đã kiểm tra hash: `pc/velocity_stream.py` ≡ `ref/stop_only/patch/velocity_stream.py`; `pc/motion_policy.py`, `pc/obstacle_pass.py` ≡ `ref/r22_base/pc/…`. Có rất nhiều file rác: 20+ thư mục `backup_r14…r21`, 14 file `velocity_stream.py.before_*`, 5 file `arrival_check.py.before_*` (bản thân `arrival_check.py` không còn). |
| `ref/r22_base/r22_original/` | **Không tồn tại.** Bản R22 gốc nằm trực tiếp ở `ref/r22_base/pc/` (và `ref/stop_only/original/velocity_stream.py`). |
| `ref/LightNav-0/` | **Working tree bị xoá, chỉ còn `.git`** (git status: các file nằm trong index nhưng không có trên đĩa). Mọi trích dẫn dưới đây được đọc bằng `git show HEAD:<path>` (commit `3015508`). Cần `git restore .` trước Phase 1. |
| `logs/` | Thư mục rỗng. Log thật nằm ở `src/vla_web_oneclick/web_logs/` (465 file `console.txt`). Các file `pc_logs/*.jsonl` được nhắc trong `ref/*/AUDIT.txt` **không có trong repo**. |

Thống kê kết thúc phiên trong `web_logs/*/console.txt`: `PASSAGE_NOT_VERIFIED` ×65, `FINISHED,AI_STOP` ×53, lỗi handshake Pi/Hub ×~70 (`Motor driver not found`, `Serial handshake timed out`, `Hub program exited before READY,VLA_VELOCITY_V1`), `CLOSE_OBSTACLE_NO_CLEAR_EXIT` ×9, `AI_STOP_UNVERIFIED` ×9, `PLAN_EXPIRED` ×8, `OBSTACLE_NO_CLEAR_WAYPOINT` ×5.

---

## 1. So sánh 3 bản: v1 – r22_base – stop_only

### 1.1 Tổng quan

| | `ref/v1` | `ref/r22_base` | `ref/stop_only` |
|---|---|---|---|
| Kiến trúc | Vòng lặp mỏng: đọc LightNav → waypoint[0] → vận tốc Mecanum | v1 + ~180 KB heuristic thị giác (floor segmentation, obstacle pass, target history, goal memory, chair/jug vision) | r22_base, chỉ thay `pc/velocity_stream.py` (STOP contract) |
| Kích thước PC | `velocity_stream.py` 12 KB + `velocity_geometry.py` 3 KB | `velocity_stream.py` 41 KB, `motion_policy.py` 39 KB, `obstacle_pass.py` 43 KB, `target_history.py` 20 KB … | như r22 |
| STOP | Chấp nhận STOP ngay (`ref/v1/.../pc/velocity_stream.py:49-51, 202-204`) | Bỏ phiếu 2 STOP + kiểm tra vật cản, có thể **bác bỏ STOP hợp lệ** (`ref/r22_base/pc/motion_policy.py:275-300`) | STOP + `visible=True` + `opos∈1..1296` ⇒ kết thúc ngay (`src/.../pc/velocity_stream.py:374-392`) |
| Kết quả test | Không có test thật | Log lịch sử: AI_STOP 3 lần, `CLOSE_OBSTACLE_NO_CLEAR_EXIT` 2 lần (`ref/r22_base/AUDIT.txt`) | 13 test tổng hợp (mock), **chưa test thật** (`ref/stop_only/TEST_RESULTS.txt`, `AUDIT.txt`) |

### 1.2 Phần có giá trị kỹ thuật – NÊN GIỮ

1. **`pc/velocity_geometry.py` (từ v1)** – lõi đúng và gọn:
   - `Odometry.add()` – động học thuận Mecanum từ encoder 4 bánh (`forward=(fl+fr+rl+rr)/4`, `left=(-fl+fr+rl-rr)/4`, `turn=(-fl+fr-rl+rr)/(4·arm)`), tích phân midpoint.
   - `Odometry.at(t)` – nội suy pose tại **thời điểm chụp ảnh**, và `world_waypoint(origin, wp)` – chiếu waypoint thân xe sang khung odom. Đây chính là cơ chế "pose alignment at capture time" mà LightNav dùng trong `robot_deploy/src/vln_mpc/vln_mpc/geometry.py` (`pose_at_stamp`, `project_body_to_odom`) ⇒ giữ, chỉ mở rộng cho cả chunk.
   - `load_geometry()` có kiểm tra đơn vị/giới hạn.
   - ⚠️ Hằng `TPR = (1090, 1088, 2539.3, 2538.3)` (bánh sau gấp ~2,3 lần bánh trước) “thấy trong driver Hub” – phải xác minh trên máy thật (xem mục 4).
   - ⚠️ Khác biệt duy nhất v1↔src: `velocity()` giới hạn yaw `.75` → `.35` rad/s (patch giảm tốc quay, trong khi Hub cho phép 750 mrad/s – `hub/motion_hub_velocity_v1.py:12`).
2. **Giao thức Hub/Pi an toàn (v1)**: `hub/motion_hub_velocity_v1.py` – watchdog 250 ms, lease, seq tăng dần, giới hạn `MAX_AXIS=(120,80,750)`, scale giữ tỉ lệ RPM; `pi/motion_pi_velocity_v1.py` – relay SSH↔USB độc quyền, regex lọc lệnh `V,seq,x,y,yaw`. Shutdown handshake `STOP → STOPPED,QUIT` + `stop_confirmed` trong `start_stream()` (`src/.../pc/velocity_stream.py:620-664`). **Giữ nguyên.**
3. **STOP contract (stop_only)** – `src/.../pc/velocity_stream.py:374-392`: STOP mới, đúng identity/freshness ⇒ gửi ZERO ngay, xoá plan/goal; nếu `visible is True` và `opos` hợp lệ ⇒ `AI_STOP`; STOP mơ hồ ⇒ **giữ đứng yên** (`STOP_UNVERIFIED`), không bao giờ cấp quyền vòng tránh/tìm kiếm; chỉ một kết quả non-STOP chụp *sau* thời điểm giữ mới được chạy tiếp (`:395-415`). Đây là hành vi đúng tinh thần `docs/DEPLOYMENT.md` (“Treat `stop=true` as goal reached: halt and end the episode”). **Giữ.**
4. **`model_result()`** (`src/.../pc/velocity_stream.py:98-137`) – kiểm tra session/generation/instruction, `observed_frame_seqs`, độ tươi `MAX_PLAN_AGE`, convention ego-frame/CCW. **Giữ** (chuyển sang kiểm tra trên payload WebSocket chính thức).
5. **`passage_geometry.swept_poses()` / `path_gap()` / `rect_gap()` / `turn_gap()`** (`src/.../pc/passage_geometry.py`) – sweep thân cứng hình chữ nhật dưới twist hằng (có góc sau, có allowance nội suy). Đây là thuật toán kiểm tra va chạm đúng cho Mecanum (holonomic + quay). **Giữ làm safety filter** cho chunk 10 waypoint, nhưng **bỏ các hằng số margin chồng chất** (xem 1.3 và 3b).
6. **`footprint()` đọc kích thước từ `robot_geometry.json`** (`src/.../pc/obstacle_pass.py:17-32`) – ý tưởng đúng, nhưng phải có số đo thân xe thật (`body_width_mm`, `body_length_mm`).
7. **`floor_camera.FloorCamera.configure()`** – hiệu chuẩn homography 1-D mặt sàn từ 3 vạch (horizon/scale/bias). Giữ ý tưởng; dữ liệu `floor_camera_r21.json` **đang thiếu**.

### 1.3 Phần hardcode / patch gây regression – NÊN BỎ

| Thành phần | Vị trí | Vì sao bỏ |
|---|---|---|
| `stop_evidence()` – bỏ phiếu 2 STOP, yêu cầu FOLLOW + `confirmations≥2`, bearing <.23/.38 rad, cửa sổ 1,65 s; bác STOP nếu có bất kỳ `scene_threat` | `ref/r22_base/pc/motion_policy.py:275-300` | Bác bỏ STOP hợp lệ của model (log: frame 1201/1862 `apos=1299, visible=true` bị `WAIT_SECOND_TARGET_STOP`; frame 1899/1908 bị `OBSTACLE_OR_TARGET_UNVERIFIED`) ⇒ xe tiếp tục chạy. Gốc của lỗi (a). |
| Quyền “bypass/look” sinh ra từ STOP bị bác | `ref/r22_base/pc/velocity_stream.py:400-424` | STOP lại trở thành giấy phép vòng tránh – ngược ngữ nghĩa LightNav. |
| `native_pass()` – lọc waypoint model bằng `vx≥30`, `|vy|≤.42vx`, `|w|≤2vx`, `creep_views≥2`, corridor `length=.44` margin `.035`, sweep `.025` | `src/.../pc/motion_policy.py:485-530` | Model chỉ được “xin phép” chạy; heuristic có quyền phủ quyết cuối. Gốc của lỗi (b). |
| `MotionPolicy.set_plan()` có thể từ chối proposal trước khi thành goal | `src/.../pc/velocity_stream.py` (accept_plan) / `motion_policy.py:302+` | Không có trong LightNav. |
| Search/scan state machine tự chế: `SEARCH_TURN`, `SEARCH_ROLL`, `TARGET_CHECK`, `SCAN_BEFORE_ADVANCE=105°`, `TURN_RATE=320`, `SEARCH_TRANSLATE=65`, `TURN_SETTLE` 0,13 s | `motion_policy.py:12-39`, `velocity_stream.py:456-466` | Trùng chức năng `apos` rot_left/rot_right (id 1297/1298) của model. |
| Phát hiện vật thể bằng màu sàn ở ảnh 160×120: `floor_objects.py` (`GROUND_END` nội suy tay, ngưỡng màu `>12`, `>23`, tỉ lệ `.48..4.6`), `chair_vision.py`, `jug_vision.py`, `goal_memory.py`, `target_history.py`, `arrival_check.py*`, `chair_arrival.json` | `src/.../pc/` | Hardcode theo vật thể (ghế, bình) và theo sàn gạch cụ thể; không tổng quát, không có ground-truth; trùng `opos`/`visible` của model. |
| Hằng camera không hiệu chuẩn: `FOCAL=94`, `HORIZON=51`, `GROUND_SCALE=14`, `CAMERA_FORWARD=.10`, cột tâm `80` | `passage_geometry.py:7-10`, `obstacle_pass.py:46` | Tự đặt cho ảnh 160×120; `floor_camera_r21.json` không có ⇒ chạy bằng giá trị mặc định. |
| Margin chồng chất: `MARGIN=.05`, overhang mặc định 45/55 mm, bán kính vật tối thiểu `.055`, `.025/.035/.018/.015/.02` rải rác | `obstacle_pass.py:14,25-29,47`; `motion_policy.py:514-521` | Gốc lỗi (b). |
| Patch tuning cục bộ: yaw `.35` thay `.75`; `PLAN_SLOWDOWN`, `TURN_SETTLE`, các bản `before_*` | `velocity_geometry.py:85`, `velocity_stream.py:453-466` | Vá triệu chứng, gây regression qua từng R. |
| `HUB_BUILD = "R17_DIRECTIONAL_EXIT"` bắt buộc khớp | `velocity_stream.py:35, 320-321` | Firmware R17 không có trong repo (file Hub trong repo là `VLA_VELOCITY_V1`) ⇒ không tái lập được. |
| Toàn bộ thư mục `backup_*`, file `*.before_*`, `control_web.py.before_pause_reset.*` | `src/vla_web_oneclick/` | Rác versioning; thay bằng git. |

**Kết luận mục 1:** Nền tảng nên lấy là **v1 (động học + giao thức Hub/Pi) + STOP contract của stop_only + `swept_poses/path_gap` làm safety filter đơn giản**. Bỏ toàn bộ lớp heuristic thị giác/obstacle-pass/search của r22.

---

## 2. Đối chiếu với `ref/LightNav-0/` – tính năng native chưa dùng hoặc dùng sai

> Trích dẫn theo đường dẫn trong repo LightNav-0 (đọc từ git HEAD).

| # | Tính năng native | Tài liệu / code LightNav-0 | Hiện trạng trong `src/` | Đánh giá |
|---|---|---|---|---|
| 1 | **Server & giao thức chính thức**: `lightnav-serve` WebSocket `login/reset/next`, mỗi request 1 response, `reset` ở mỗi episode | `docs/PROTOCOL.md`, `docs/DEPLOYMENT.md` (“Robot client loop”), `src/lightnav/serving/ws_server.py`, `src/lightnav/cli/ws_client.py` | Dùng server tự chế `~/Downloads/LightNav_Local_PC_v1/LightNav_Only/run_lightnav.py` qua **HTTP polling** `127.0.0.1:8785/api/state` (`velocity_stream.py:140-168`, `start.py:14,25,45,77`) – mã nguồn server **không có trong repo** | Sai lệch kiến trúc; không kiểm chứng được tham số model. |
| 2 | **Chunk H=10 waypoint** (`--horizon`, mặc định `DEFAULT_TRAJ_HORIZON`; docs: `--horizon 10`) – rows là pose tích luỹ | `docs/PROTOCOL.md` “Waypoint convention”; `src/lightnav/serving/ws_server.py:26,661`; `docs/DEPLOYMENT.md:240` | Chỉ lấy `points[0]`, loại nếu `hypot>0.50` (`velocity_stream.py:129-136`); 9 điểm còn lại bị bỏ | Chưa tận dụng – mất look-ahead để làm mượt và để kiểm tra sweep toàn chunk. |
| 3 | **MPC tracker** theo chunk, căn pose theo `capture_stamp_ns`, 10 Hz, horizon 5, dt 0,1 s, ràng buộc v/w/gia tốc | `robot_deploy/src/vln_mpc/README.md`, `vln_mpc/mpc.py`, `vln_mpc/mpc_node.py`, `vln_mpc/geometry.py`; sim: `mujoco_demo/vln_mujoco/mpc.py` (`MpcTracker`, `build_pose_aligned_reference`) | Bộ P đơn giản hướng tới 1 waypoint: `v/.45`, giới hạn `.12 m/s`, `.08`, `.35 rad/s` (`velocity_geometry.py:78-86`) + ramp | Chưa dùng. **Lưu ý:** MPC LightNav là mô hình **unicycle (v, w)** – `_rollout_unicycle` – phải mở rộng thêm `vy` cho Mecanum. |
| 4 | **`--aspect_mode keep`** cho camera không 16:9 (4:3 640×480 → 288×384 thay vì bị ép 256×448) | `docs/CONFIGURATION.md:96, 158-180`; `docs/GETTING_STARTED.md:200`; `src/lightnav/inference/config.py:46`; `src/lightnav/serving/ws_server.py:196,714`; `tests/test_aspect_mode.py` | Camera Pi chạy `--width 640 --height 480` (`start.py:73`); server riêng không rõ có `aspect_mode` ⇒ khả năng cao đang **stretch** (ảnh bị bóp ngang 33 %) | Chưa dùng/không kiểm chứng. Docs cảnh báo `keep` khác lưới token lúc train ⇒ phải A/B trên robot. |
| 5 | **Apos / Opos** (lưới 48×27=1296; `apos` 1297=rot_left, 1298=rot_right, 1299=stop; `opos` 0=not visible) + payload `pointing` px theo frame client | `src/lightnav/vln_utils.py:176-212`; `src/lightnav/serving/protocol.py:104-152`; `docs/PROTOCOL.md` “pointing payload” | `apos_id==1299` coi là STOP (`velocity_stream.py:116-117`) – đúng id; `opos` chỉ dùng để duyệt STOP. **rot_left/rot_right không dùng** – thay bằng search state machine tự chế | Dùng một phần. PROTOCOL: “`apos_state=stop` là directive; **field `stop` top-level mới là field để hành động**”. |
| 6 | **`visible`** (từ `<tpos_k>`/`opos_id>0`) | `docs/PROTOCOL.md` bảng response | Chỉ dùng trong điều kiện STOP; khi `visible=false` r22 vẫn chạy heuristic bypass/occlusion (`r22 velocity_stream.py:403-410`) | Dùng chưa đúng. |
| 7 | **STOP** = chunk toàn 0, “halt and end the episode” | `docs/DEPLOYMENT.md:287-289`; `docs/PROTOCOL.md:162-163`; `vln_mpc/mpc_node.py:157` (`should_complete_task`: chỉ mode `objnav` dừng, `track` bỏ qua stop) | r22: bỏ phiếu/bác bỏ; stop_only: đúng hơn nhưng thêm điều kiện `visible+opos` | Cần chọn rõ mode objnav vs track như `vln_mpc`. |
| 8 | **Chuẩn hoá vận tốc tham chiếu**: `vx=clip(fwd/0.375)`, `vy=clip(lat/0.25)`, `vyaw=clip(yaw/(π/20))` rồi × tốc độ tối đa; mỗi bước ≤~0,25 m, 30° | `docs/PROTOCOL.md:165-169`; `docs/DEPLOYMENT.md:272-289`; `src/lightnav/velocity.py` | Không dùng; hệ số tay `.45`, `.006`, `.015` | Chưa dùng. |
| 9 | **Tần số khung = `video_fps` (≈4 Hz)**, gửi frame native, `num_history_frames`, buffer-only `instruction=""` | `docs/DEPLOYMENT.md:266-270`; `ws_server.py:702` | Camera MJPEG 15 fps qua HTTP; không rõ server lấy mẫu thế nào | Không kiểm chứng. |
| 10 | **Ghi hình & render** `--record_dir --cam_hfov_deg --cam_height`, `lightnav-render` | `docs/DEPLOYMENT.md:355-377`, `docs/VISUALIZATION.md` | Tự ghi ảnh/zip debug (`control_web.py:226-258`) | Nên dùng để debug STOP/chunk (cần HFOV + chiều cao camera thật). |
| 11 | **Adapter an toàn robot** (watchdog, chọn nguồn lệnh) | `robot_deploy/src/robot_adapters/*/safety.py` | Đã có tương đương ở Hub (watchdog 250 ms) | OK – giữ. |
| 12 | Client tham chiếu differential-drive cho sim | `mujoco_demo/vln_mujoco/control.py` (`waypoint_command`: chọn điểm ≥0,35 m trong chunk) | — | Tham khảo cách dùng cả chunk. |

---

## 3. Root cause 2 lỗi lớn

### (a) Xung đột AI STOP ↔ obstacle avoidance

**Bản chất:** hai “bộ não” cùng có quyền quyết định chuyển động mà không có trọng tài: (1) LightNav (semantic, nhìn ảnh 640×480) và (2) pipeline heuristic phân vùng màu sàn trên ảnh 160×120 (`floor_objects.py` → `obstacle_pass.threat()`/`body_disks()`).

Chuỗi nhân quả (r22_base):
1. Khi tới gần mục tiêu (ví dụ ghế), **chính chân ghế/mục tiêu được `floor_objects` phát hiện là vật cản** nằm trong hành lang `threat(scene, rails, ahead=1.18)` (`obstacle_pass.py:73-76`). Việc “miễn trừ” mục tiêu phụ thuộc `goal_support.matching()` / `goal_feet()` (`motion_policy.py:263-273`) – liên kết opos↔hộp sàn rất mong manh.
2. Model trả STOP (`apos=1299`, `visible=true`, `opos` hợp lệ – log 165041/165150 trong `ref/stop_only/AUDIT.txt`). `stop_evidence()` (`motion_policy.py:281-287`) bác ngay nếu `scene_threat(...)` khác None, hoặc `pass_route.stage`/`votes`/`rejoin_heading` đang hoạt động ⇒ `OBSTACLE_OR_TARGET_UNVERIFIED`; nếu không thì đòi phiếu thứ 2 ⇒ `WAIT_SECOND_TARGET_STOP`.
3. STOP bị bác lại **cấp `bypass_permission`/`look_permission`** (`r22 velocity_stream.py:403-412`) ⇒ xe vòng tránh chính mục tiêu; và một plan non-STOP sau đó được chạy tiếp (log: 32 bản ghi vận tốc khác 0 sau STOP).
4. Khi càng sát, `near_intrusion`/`deck_contacts` ⇒ `NEAR_VIEW_BLOCKED` 8 s ⇒ `CLOSE_OBSTACLE_NO_CLEAR_EXIT` hoặc `PASSAGE_NOT_VERIFIED` (`velocity_stream.py:527-544`).

stop_only chỉ chữa bước 2-3 (STOP hợp lệ ⇒ kết thúc ngay). **Chưa chữa gốc**: obstacle pipeline vẫn chạy song song, vẫn có thể chặn/điều khiển trước khi STOP tới, vẫn coi mục tiêu là vật cản; và STOP có `visible=false` hoặc `opos` không hợp lệ thì xe treo ở `STOP_UNVERIFIED` tới khi `TARGET_STOP_NOT_VERIFIED`.

**Hướng xử lý cho Phase 1 (để thiết kế, chưa làm):** thứ tự ưu tiên cứng `E-STOP/watchdog > model STOP > safety filter (chỉ được giảm tốc/dừng, không được tự sinh quỹ đạo) > MPC theo chunk`. Safety filter không bao giờ sinh lệnh vòng tránh; vòng tránh là việc của model.

### (b) Khe hở thực 610 mm nhưng robot báo thiếu chỗ (`PASSAGE_NOT_VERIFIED`, 65 lần)

Tính từ code + cấu hình hiện tại (`robot_geometry.json`: track 215, wheelbase 155, **không có `body_width_mm`/`body_length_mm`**):

| Thành phần (mỗi bên) | Giá trị | Nguồn |
|---|---|---|
| Nửa bề rộng thân **giả định** = (215 + 2×45)/2 | 152,5 mm | `obstacle_pass.py:25-29` (overhang mặc định 45 mm, không đo) |
| `MARGIN` | +50 mm | `obstacle_pass.py:14` |
| ⇒ `rails` | 202,5 mm | |
| Ngưỡng corridor trong `native_pass` | +35 mm | `motion_policy.py:514` (`<=.035`) |
| Bán kính vật tối thiểu `max(.055, half_width)` – chân ghế/khung 20 mm bị phình thành đĩa 55 mm | +~35 mm | `obstacle_pass.py:47` |
| `face_disks` phủ mặt vật bằng lưới ô ≤10 cm, bán kính phủ `0.5·hypot(dx,dy)` + `front_pad=.065` | +~20–35 mm | `obstacle_pass.py:57-70` |
| Allowance nội suy của `path_gap` + ngưỡng sweep `.025` | +~25–30 mm | `passage_geometry.py` `path_gap`, `motion_policy.py:520` |

Tổng yêu cầu ≈ 2 × (152,5 + 50 + 35 + 35 + ~25 + ~25) ≈ **640–680 mm** > 610 mm ⇒ luôn “thiếu chỗ” **ngay cả khi phép chiếu hoàn hảo**. Margin bị cộng nhiều lần ở nhiều lớp (thân, MARGIN, ngưỡng, bán kính vật, allowance), mỗi patch R thêm một lớp.

Các yếu tố khuếch đại thêm:
1. **Không có hiệu chuẩn mặt sàn**: `floor_camera_r21.json` không tồn tại ⇒ `ground.rows=()` ⇒ dùng `HORIZON=51, GROUND_SCALE=14` mặc định; `calibrated_contact()` trả None (`floor_camera.py:46-50`). Vị trí ngang `y=(80-col)·z/FOCAL` tỉ lệ thuận sai số độ sâu z.
2. **Độ phân giải 160×120, `FOCAL=94` px** (HFOV ngầm ≈ 81°, chưa đo): ở 1 m mỗi pixel ≈ 10,6 mm; biên vật lượng tử hoá ±1–2 px ⇒ ±10–20 mm mỗi bên.
3. **Điều kiện “thấy sàn” bắt buộc**: `visible_tracks(scene, rails-.025)` cần thấy gạch ở 3 làn y∈{−177,0,+177 mm} tại hàng 78–84 (`passage_geometry.py`), `front_strip` 5 làn; `allows_side_exit` thử `rails+.05`, `rails+.11` (`obstacle_pass.py:882-886`). Sàn bị che/bóng/phản chiếu ⇒ “không xác minh được” ⇒ chặn.
4. **Corridor dài `.44 m` theo hướng waypoint** (`motion_policy.py:511-516`) – mọi vật trong 44 cm phía trước đều tính, kể cả vật ngoài khe.
5. **Kích thước thân thật chưa đo** (bumper, camera, dây, bánh Mecanum Ø60 mm `188.496/π`): nếu thân thật < 305 mm thì margin còn bị thừa thêm.
6. Khi bị chặn ≥ 8 s mà không dịch chuyển ≥ 4 cm ⇒ trả `PASSAGE_NOT_VERIFIED` (`velocity_stream.py:529-544`).

---

## 4. Danh sách file / thông số còn thiếu cần thu thập trên máy thật trước Phase 1

### 4.1 Inference server (PC GPU)
- [ ] Toàn bộ thư mục `~/Downloads/LightNav_Local_PC_v1/` (đặc biệt `LightNav_Only/run_lightnav.py` và UI cổng 8785) – mã nguồn server đang chạy thật.
- [ ] Phiên bản LightNav-0 dùng (commit hash), đường dẫn checkpoint, `eval_config.json` của checkpoint (`video_size`, `video_fps`, `num_history_frames`, `horizon`, loại pointing grid/posxy).
- [ ] Lệnh khởi chạy/flags thực tế: `--task` (tracking/vln), `--backend`, `--aspect_mode`, `--horizon`, `--num_history_frames`, `--max_new_tokens`; GPU model/VRAM, driver/CUDA; `startup_logs/gpu_status.txt`.
- [ ] Prompt/instruction thực tế đã dùng (tiếng Anh/Việt).
- [ ] Đo latency thật (`latency_ms`, `timings_ms`) và tần số kết quả.
- [ ] Khôi phục working tree `ref/LightNav-0` (`git restore .`).

### 4.2 Firmware Hub & Pi
- [ ] **Firmware Hub R17 `R17_DIRECTIONAL_EXIT`** (PC đang đòi `HUB_BUILD` này – `velocity_stream.py:35`) – repo chỉ có `motion_hub_velocity_v1.py` (`VLA_VELOCITY_V1`).
- [ ] Các module phụ thuộc bị thiếu: `motion_forward_r040.py` (Hub, `ShortMove`, đọc encoder, `MAX_PWM`), `motion_pi_long_v1.py` (Pi: `await_line/read_until/send`).
- [ ] Danh sách file trên Hub (`ls /`), phiên bản MicroPython/firmware Hub (log thấy `Firmware version: 2.2`, `READY,ORC,MOTOR_PULSE_SAFE_V1` – một firmware khác đang chiếm cổng), file `config` của Hub.
- [ ] Trên Pi `admin123@192.168.1.45`: `/home/admin123/camera_live/camera_web_mjpeg.py`, script relay đã cài, cổng serial (`/dev/ttyACM*`), lỗi `Motor driver not found. Expected: 84, scanned: 0` (địa chỉ I²C 0x54 driver động cơ) – sơ đồ đấu nối.
- [ ] Các file `pc_logs/velocity_*.jsonl` (đã được nhắc trong `ref/*/AUDIT.txt`) và ZIP `VLA_DEBUG_*`.

### 4.3 Hiệu chuẩn camera & mặt sàn
- [ ] `floor_camera_r21.json` (3 vạch sàn) – hiện **thiếu**; hoặc làm lại hiệu chuẩn.
- [ ] Model camera Pi, độ phân giải/fps thật, **HFOV/VFOV đo được**, intrinsics (fx, fy, cx, cy, méo) từ bàn cờ ở 640×480.
- [ ] **Chiều cao camera so với sàn**, góc chúc (pitch), độ lệch ngang, khoảng cách camera → mép bumper trước (thay `CAMERA_FORWARD=.10`).
- [ ] Ảnh mẫu 640×480 tại khe 610 mm (kèm thước) để kiểm định phép chiếu.

### 4.4 Số đo cơ khí & động học (điền vào `robot_geometry.json`)
- [ ] `body_width_mm`, `body_length_mm` **tổng thể ngoài cùng** (gồm bánh Mecanum, bumper, camera, dây) – hiện không có, code tự giả định 305 × 265 mm.
- [ ] Xác minh `wheelbase_mm=155`, `track_width_mm=215` (tâm–tâm bánh), đường kính bánh thật (188.496 mm chu vi ⇒ Ø60 mm).
- [ ] **TPR encoder từng bánh** (FL, FR, RL, RR) – kiểm tra giá trị bất đối xứng `1090/1088/2539/2538`; đo bằng cách quay 10 vòng.
- [ ] Chiều quay/chiều đếm encoder từng bánh (log có `ENCODER_STALL_OR_WRONG_SIGN_RL`), thứ tự bánh, hướng con lăn (cấu hình X/O).
- [ ] Tốc độ/gia tốc tối đa thực tế (vx, vy, ω), RPM tối đa, deadband PWM – để đặt ràng buộc MPC (`v_max`, `a_max_v`, `a_max_w`).
- [ ] Sai số odometry: chạy thẳng 2 m, ngang 1 m, quay 360° – đo lệch.

### 4.5 Kịch bản kiểm thử chuẩn
- [ ] Định nghĩa bài test cố định (mục tiêu, khoảng cách dừng mong muốn, khe 610 mm, ánh sáng) và tiêu chí PASS để so sánh Phase 1 với r22/stop_only.
