# PHASE 1 – THIẾT KẾ KIẾN TRÚC HỆ THỐNG (ARCHITECTURE DESIGN)

> **Phạm vi:** Thiết kế kiến trúc chuẩn cho hệ thống điều hướng VLA LightNav-0 trên robot Mecanum 4 bánh (PC điều khiển ↔ Pi/Hub `VLA_VELOCITY_V1`). Tài liệu này kế thừa kết quả audit từ [`docs/PHASE0_AUDIT.md`](./PHASE0_AUDIT.md), giải quyết triệt để hai lỗi gốc: **(a) xung đột AI STOP ↔ obstacle avoidance** và **(b) cộng dồn margin khiến khe hở 610 mm bị báo `PASSAGE_NOT_VERIFIED`**, đồng thời giữ tương thích chạy ngay trên phần cứng hiện có.

---

## 1. Sơ đồ kiến trúc phân tầng & Bảng thứ tự ưu tiên cứng

### 1.1 Sơ đồ kiến trúc phân tầng

Hệ thống được tách bạch thành **4 tầng độc lập** theo mô hình một trọng tài duy nhất (**Single Command Arbitrator**). Không có mô-đun thị giác heuristic nào được phép phủ quyết `AI_STOP` hoặc tự ý phát sinh trạng thái tìm kiếm/vòng tránh kéo dài.

```mermaid
flowchart TD
    subgraph SENSORS["Tầng 1: Cảm biến & Nhận thức (Inputs)"]
        CAM["Pi MJPEG Camera (640x480)"]
        ENC["Hub 4-Wheel Encoders (ODOM)"]
        LN_SRV["LightNav Server (HTTP 8785 / WS lightnav-serve)"]
    end

    subgraph ADAPT["Tầng 2: Chuẩn hóa & Căn chỉnh Thời gian (Adapters & State)"]
        ODOM["Odometry Buffer (velocity_geometry.py)\npose(t) & capture_pose = odom.at(t_cap)"]
        LN_CLI["LightNavClient Adapter\n(HttpLegacyAdapter | WebSocketLightNavAdapter)\nChuẩn hóa chunk H=1..10, stop, visible, opos"]
        FS_EST["Local Free-Space Estimator\n(floor_projection.py + local_freespace.py)\nLưới FREE / OCCUPIED / UNKNOWN"]
    end

    subgraph GATE["Tầng 3: Bộ Trọng Tài Ưu Tiên Cứng (Priority Arbitrator - 12.5 Hz)"]
        P0["P0: E-STOP / Watchdog / Link & Terrain Fault\n(halt, link_lost, ack_hold, turn_bind)"]
        P1["P1: STOP Supervisor (Độc lập)\nLatch terminal AI_STOP | Hold STOP_UNVERIFIED\nCẤM sinh lệnh bypass / look / search"]
        P2["P2: Safety & Local Planner\nSingle-Margin Swept-Footprint Checker\n+ Local Mecanum Rollout (chỉ khi gốc không an toàn)"]
        P3["P3: Holonomic Mecanum Trajectory Tracker\n(Mở rộng LightNav MPC sang vx, vy, wz)"]
    end

    subgraph ACT["Tầng 4: Cổng Xuất Vận Tốc & Phần Cứng (Actuation)"]
        RAMP["Rate Limiter & Axis Clamp\n(Bypass ngay khi P0/P1 kích hoạt)"]
        RELAY["SSH / USB Relay (motion_pi_velocity_v1.py)\nV,seq,vx,vy,wz | Watchdog 250ms | STOPPED,QUIT"]
        HUB["Hub Firmware (R17_DIRECTIONAL_EXIT / VLA_VELOCITY_V1)"]
    end

    CAM --> FS_EST
    ENC --> ODOM
    LN_SRV --> LN_CLI

    ODOM --> P0
    LN_CLI --> P0
    LN_CLI --> P1
    ODOM --> P2
    LN_CLI --> P2
    FS_EST --> P2
    ODOM --> P3
    LN_CLI --> P3

    P0 -- "1. Fault / E-STOP -> ZERO" --> RAMP
    P0 -- "OK" --> P1
    P1 -- "2. STOP -> ZERO (Latch/Hold)" --> RAMP
    P1 -- "Non-STOP" --> P2
    P2 -- "3a. Quỹ đạo gốc không an toàn -> Rollout / ZERO" --> RAMP
    P2 -- "3b. Quỹ đạo gốc AN TOÀN (Pass-through)" --> P3
    P3 -- "4. (vx, vy, wz) bám chunk" --> RAMP

    RAMP --> RELAY --> HUB
```

### 1.2 Bảng thứ tự ưu tiên cứng tại cổng xuất vận tốc cuối (Final Velocity Gate)

Tại mỗi chu kỳ điều khiển (`PERIOD = 0.08 s`, tần số 12.5 Hz), cổng xuất vận tốc cuối duyệt **tuần tự từ P0 đến P3** và dừng ngay ở tầng đầu tiên kích hoạt:

| Mức ưu tiên | Thành phần | Điều kiện kích hoạt | Đầu ra vận tốc `(vx, vy, wz)` | Trạng thái / Kết thúc phiên | Quy tắc bất biến (Invariant) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **P0** (Cao nhất) | **E-STOP / Watchdog / Link & Hardware Fault** | - Người dùng nhấn dừng (`halt()` / `Ctrl+C`)<br>- Mất feedback Hub (`odom_gap >= 0.30s`, `ack_hold >= 0.34s`, `link_lost >= 1.10s`)<br>- Lỗi AI/Camera (`AI_STATE_TIMEOUT`, `CAMERA_OR_LIGHTNAV_NOT_READY`, `LIGHTNAV_CLOCK_MISMATCH`)<br>- `TURN_BIND` / `terrain_zero_seq` chưa được ACK<br>- Đổi task (`TASK_CHANGED`) hoặc `AI_PAUSED` | **`(0, 0, 0)` ngay lập tức** (bypass ramp) | Tạm giữ `HUB_FEEDBACK_WAIT` / `TERRAIN_ARM` hoặc thoát phiên an toàn (`STOP → STOPPED,QUIT`) | Không một tầng nào bên dưới được phép ghi đè P0. Hub tự cắt động cơ nếu quá watchdog 250 ms. |
| **P1** | **STOP Supervisor** *(độc lập hoàn toàn)* | Nhận `LightNavPrediction` hợp lệ (đúng identity, freshness, `job_id` mới) có `stop == True` (`decoder_stop is True` hoặc `signals.stop is True` hoặc `apos_id == 1299`). | **`(0, 0, 0)` ngay lập tức** (bypass ramp), xóa `plan`, `goal` và hủy mọi rollout đang chạy. | - Nếu `visible is True` và `opos_id ∈ 1..1296` (mode `objnav`): **Latch terminal `AI_STOP`**, lưu ảnh `goal_stop`, kết thúc phiên ngay.<br>- Nếu STOP mơ hồ (`visible != True` hoặc `opos` không hợp lệ): giữ `STOP_UNVERIFIED`. Quá 8 s ⇒ `TARGET_STOP_NOT_VERIFIED`. | **Cấm tuyệt đối** sinh lệnh `bypass`, `look`, `search`, hay rollout từ tín hiệu STOP. Trong trạng thái `STOP_UNVERIFIED`, chỉ một prediction `stop == False` có `capture_mono > held_stop_at` mới được gỡ hold. |
| **P2** | **Safety & Local Planner** | Đánh giá quỹ đạo gốc của LightNav trên lưới `FREE / OCCUPIED / UNKNOWN` bằng **Single-Margin Swept-Footprint Checker**.<br>Kích hoạt **chỉ khi** `min_clearance < 0` (quỹ đạo gốc chạm `OCCUPIED`). | - Nếu quỹ đạo gốc **an toàn** (`clearance >= 0`): **Pass-through xuống P3**.<br>- Nếu quỹ đạo gốc **không an toàn**: chọn 1 ứng viên Mecanum `(vx, vy, wz)` an toàn từ Local Rollout.<br>- Nếu **mọi ứng viên đều không an toàn**: xuất `(0, 0, 0)`. | `LOCAL_AVOID` (đang né cục bộ) hoặc `LOCAL_BLOCKED` (chờ đường thoáng / LightNav cập nhật, quá timeout 8 s ⇒ `LOCAL_PATH_BLOCKED`). | Không có state machine vòng tránh nhiều bước; **không bao giờ tự ý lùi mù/xoay mù**. Trả quyền về LightNav (P3) ngay khi quỹ đạo gốc an toàn trở lại (hysteresis 2 chu kỳ ≈ 160 ms). |
| **P3** (Mặc định) | **Holonomic Mecanum Trajectory Tracker** | Không có sự kiện ở P0, P1; quỹ đạo gốc LightNav đã vượt qua P2 (an toàn) và `plan` còn hạn (`age <= MOTION_PLAN_MAX_AGE`). | `(vx, vy, wz)` tối ưu bám chunk `H=1..10` waypoints của LightNav, qua Rate Limiter. | `FOLLOW` (hoặc `FOLLOW_SLOWDOWN` khi `age` gần hết hạn). | Chỉ thực thi quỹ đạo đã được căn pose tại thời điểm chụp ảnh `odom.at(capture_mono)`. |

### 1.3 Mở rộng Holonomic Mecanum Trajectory Tracker từ Unicycle MPC của LightNav

Bộ MPC gốc trong `ref/LightNav-0/robot_deploy/src/vln_mpc/vln_mpc/mpc.py` mô hình hóa robot **unicycle** với 2 biến điều khiển $(v, \omega)$ và ràng buộc $v \ge 0$ (không có thành phần trượt ngang $v_y$). Để tận dụng đầy đủ khả năng **holonomic** của xe Mecanum 4 bánh và tương thích trực tiếp với lệnh `V,seq,vx,vy,wz` của Hub, bộ bám quỹ đạo được mở rộng như sau:

1. **Pose Alignment & Chọn đoạn tham chiếu (Kế thừa trực tiếp từ `vln_mpc/geometry.py` và `mpc.py`):**
   - Tại thời điểm nhận chunk `waypoints_body` (độ dài $K \in [1, 10]$) chụp ở `capture_mono`:
     - Nội suy pose chụp ảnh: $\mathbf{p}_{\text{cap}} = \text{odom.at}(\text{capture\_mono})$.
     - Chiếu toàn bộ chunk từ khung thân xe sang khung odom: $\mathcal{T}_{\text{odom}} = \text{project\_body\_to\_odom}(\text{waypoints\_body}, \mathbf{p}_{\text{cap}})$.
   - Tại mỗi chu kỳ 12.5 Hz với pose hiện tại $\mathbf{p}_t$:
     - Dùng `build_pose_aligned_reference` (chọn điểm gần nhất theo trọng số $w_x, w_y, w_\theta$ rồi lấy $N$ bước kế tiếp, đệm bằng điểm cuối nếu $K < N$, đồng thời unwrap góc yaw liên tục).
     - Chuyển đoạn tham chiếu sang khung thân cố định tại $\mathbf{p}_t$ (`project_odom_to_local`) để trạng thái đầu luôn là $\mathbf{x}_0 = [0, 0, 0]^T$.

2. **Mô hình động học Mecanum rời rạc (Horizon $N = 5$, $\Delta t = 0.10\text{ s}$):**
   - Trạng thái: $\mathbf{x}_k = [x_k, y_k, \theta_k]^T$.
   - Điều khiển: $\mathbf{u}_k = [v_{x,k}, v_{y,k}, \omega_k]^T$ (đơn vị: m/s, m/s, rad/s).
   - Phương trình cập nhật:
     $$x_{k+1} = x_k + \Delta t \cdot \left(v_{x,k}\cos\theta_k - v_{y,k}\sin\theta_k\right)$$
     $$y_{k+1} = y_k + \Delta t \cdot \left(v_{x,k}\sin\theta_k + v_{y,k}\cos\theta_k\right)$$
     $$\theta_{k+1} = \theta_k + \Delta t \cdot \omega_k$$

3. **Hàm mục tiêu & Ràng buộc phần cứng (khớp Hub `MAX_AXIS = (120, 80, 750)`):**
   $$\min_{\mathbf{u}_{0..N-1}} \sum_{k=0}^{N-1} \left( (\mathbf{x}_{k+1} - \mathbf{x}^{\text{ref}}_k)^T Q (\mathbf{x}_{k+1} - \mathbf{x}^{\text{ref}}_k) + \mathbf{u}_k^T R \mathbf{u}_k + (\mathbf{u}_k - \mathbf{u}_{k-1})^T R_\Delta (\mathbf{u}_k - \mathbf{u}_{k-1}) \right)$$
   với ràng buộc hộp và gia tốc:
   - Tốc độ: $-0.06 \le v_{x,k} \le 0.12\text{ m/s}$ (cho phép lùi nhẹ nếu waypoint yêu cầu, hoặc $0 \le v_{x,k} \le 0.12$ ở mode tiến chuẩn), $|v_{y,k}| \le 0.08\text{ m/s}$, $|\omega_k| \le \omega_{\max}$ (mặc định $0.50\text{ rad/s}$, cấu hình trong dải $[0.35, 0.75]\text{ rad/s}$).
   - Ràng buộc tốc độ tuyến tính tổng hợp: $\sqrt{v_{x,k}^2 + v_{y,k}^2} \le 0.12\text{ m/s}$ (giữ nguyên tỷ lệ khi bảo hòa như `velocity_geometry.py`).
   - Gia tốc giữa hai bước liên tiếp: $|\Delta v_x| \le a_{x,\max}\Delta t$, $|\Delta v_y| \le a_{y,\max}\Delta t$, $|\Delta \omega| \le a_{\omega,\max}\Delta t$.

4. **Chiến lược giải tối ưu nhẹ & Fallback (đảm bảo thời gian thực < 5 ms trên PC):**
   - Trong khung thân cục bộ ($\theta_0 = 0$), góc xoay trong cửa sổ $0.5\text{ s}$ nhỏ ($|\theta_k| \le 0.35\text{ rad}$), nên có thể giải nhanh bằng **Sequential Quadratic Programming / Gauss-Newton 2–3 vòng lặp (chỉ dùng `numpy`)** — không phụ thuộc nặng vào cài đặt `casadi/ipopt` trên Windows, thời gian giải `< 1 ms`. (Vẫn hỗ trợ tùy chọn backend `casadi` nếu cần đối chiếu với `vln_mpc`).
   - **Fallback 1 điểm ($K = 1$):** Khi server chỉ trả `waypoint[0]`, đệm đoạn tham chiếu nội suy tuyến tính $N$ bước từ $\mathbf{p}_t$ tới `waypoint[0]` (giúp cùng 1 bộ solver xử lý đồng nhất cả $K=1$ và $K=10$, giữ được ràng buộc gia tốc mượt và deadband).

---

## 2. Tương thích chạy ngay với máy thật

### 2.1 Giữ nguyên hoàn toàn giao thức Hub / Pi (KHÔNG sửa firmware Pi / ESP32)

Mọi thay đổi chỉ nằm trong `src/vla_web_oneclick/pc/` và file cấu hình PC. Phần mềm trên Raspberry Pi và firmware trên Hub được giữ nguyên 100%:

| Hạng mục giao tiếp | Quy chuẩn giữ nguyên | Cơ chế bảo vệ trên PC |
| :--- | :--- | :--- |
| **Lệnh khởi chạy Pi Relay** | SSH gọi `/home/admin123/mecanum_robot/.venv/bin/python -u /home/admin123/mecanum_robot/tests/motion_pi_velocity_v1.py --circ-mm <C> --arm-mm <A>` | Giữ nguyên tham số CLI và chữ ký `start_stream(ssh, geometry, identity, halt)` để `control_web.py` gọi trực tiếp không cần sửa. |
| **Handshake khởi động** | Chờ đủ 3 điều kiện trong 12 s: `BRIDGE_READY,VLA_VELOCITY_V1`, gói `ODOM,...` đầu tiên, và `HUB_BUILD,R17_DIRECTIONAL_EXIT`. | Mặc định giữ kiểm tra cứng `PROTOCOL = "VLA_VELOCITY_V1"` và `HUB_BUILD = "R17_DIRECTIONAL_EXIT"`. Chỉ cho phép nới lỏng qua biến môi trường khi chạy unit test/mô phỏng. |
| **Khung lệnh vận tốc** | `V,<seq>,<vx_mm_s>,<vy_mm_s>,<wz_mrad_s>\n` (số nguyên, `seq` tăng đơn điệu). | Gửi đều ở `PERIOD = 0.08 s` (12.5 Hz), nhỏ hơn gấp 3 lần **watchdog 250 ms** của Hub. Không bao giờ phát lại gói di chuyển cũ. |
| **Phản hồi & Giám sát liên kết** | Nhận `ODOM,<seq>,<fl>,<fr>,<rl>,<rr>`, `TURN_BIND,...`, `TERRAIN_CLEAR,...`, `TERRAIN_AXIS,...`. | Giữ nguyên ngưỡng Wi-Fi/USB đã kiểm chứng: `ODOM_HOLD_S = 0.30 s`, `ACK_HOLD_S = 0.34 s`, `LINK_LOST_S = 1.10 s`. Khi `TURN_BIND`, gửi gói ZERO và chờ ACK `terrain_zero_seq`. |
| **Shutdown Handshake** | Gửi `STOP\n`, đóng `stdin`, chờ dòng `STOPPED,QUIT` (hoặc bắt `HUB_STOP_UNCONFIRMED`, `BRIDGE_EOF`). | Giữ nguyên biến cờ `stop_confirmed`; nếu không nhận được `STOPPED,QUIT` trong 3 s thì kill tiến trình SSH và báo `VELOCITY_STOP_UNCONFIRMED`. |
| **Tương thích Web UI** | Xuất stdout theo tiền tố `PHASE,...`, `VELOCITY_LOG,...`, `STREAM_PLAN,...`, `MOTION_MODE,...`, `FINISHED,...`. | Giữ nguyên các tiền tố này để thanh trạng thái và nút tải log của Web UI hiện có hoạt động bình thường. |

### 2.2 Thiết kế lớp `LightNavClient` Adapter

Lớp `LightNavClient` (trong `pc/lightnav_client.py`) tách biệt hoàn toàn giao thức mạng khỏi vòng lặp điều khiển, cung cấp một cấu trúc dữ liệu đầu ra thống nhất:

```python
@dataclass(frozen=True)
class LightNavPrediction:
    source: str                                  # "http_legacy" | "ws_lightnav"
    job_id: str
    frame_seq: int
    capture_mono: float                          # Thời điểm chụp ảnh (PC monotonic clock)
    received_mono: float                         # Thời điểm PC nhận kết quả
    stop: bool                                   # True nếu stop / decoder_stop / apos_id == 1299
    visible: bool | None                         # Từ signals.visible
    opos_id: int | None                          # 1..1296 nếu hợp lệ, 0/None nếu không thấy
    apos_id: int | None                          # 1297=rot_left, 1298=rot_right, 1299=stop
    waypoints: tuple[tuple[float, float, float], ...]  # [(fwd_m, left_m, yaw_rad), ...], len 1..10
    predict_ms: float | None = None
    pointing_px: tuple[float, float] | None = None
```

Giao diện trừu tượng `LightNavClient`:
- `start()` / `close()`: quản lý kết nối luồng nền (không block vòng lặp 12.5 Hz).
- `poll_health(now, identity) -> HealthStatus`: kiểm tra `running`, `session/generation/instruction`, `camera_age_s`, `worker.state`, `clock_mismatch`.
- `latest_prediction() -> LightNavPrediction | None`: trả về dự đoán hợp lệ mới nhất.

Hai adapter triển khai song song (chọn qua config/env `LIGHTNAV_BACKEND`, mặc định `http`):

1. **`HttpLegacyAdapter` (Chạy ngay với `127.0.0.1:8785/api/state` hiện tại):**
   - Kế thừa luồng polling nền 20 Hz (`STATE_POLL = 0.05 s`, timeout `0.25 s`) của `AIReader`.
   - Giữ nguyên bộ lọc an toàn của `model_result()`: kiểm tra `status == "ok"`, `stale is False`, `discarded_from_live is False`, khớp `(session, generation, instruction)`, `observed_frame_seqs` tăng đơn điệu và kết thúc bằng `frame_seq`, kiểm tra `0 <= state_mono - frame_received_mono <= MAX_PLAN_AGE (1.65 s)`, kiểm tra `CONVENTION` (`ego_absolute`, `counterclockwise_left`, `origin_in_rows=False`).
   - **Nâng cấp đọc full chunk `H=10`:** Thay vì cắt bỏ ở `points[0]`, duyệt toàn bộ danh sách `result["waypoints"][:10]`. Kiểm tra từng điểm có đủ 3 số hữu hạn, khoảng cách từng bước nối tiếp $\le 0.50\text{ m}$ (và điểm đầu $\le 0.50\text{ m}$), $|\text{yaw}| \le \pi$. Nếu server hiện tại chỉ trả 1 điểm (`len == 1`), tự động đóng gói `waypoints = (points[0],)` — không lỗi, tương thích 100%.

2. **`WebSocketLightNavAdapter` (Hỗ trợ chuẩn chính thức `lightnav-serve`):**
   - Triển khai đúng giao thức trong `ref/LightNav-0/docs/PROTOCOL.md`:
     - Kết nối WebSocket → gửi `login` → gửi `reset` mỗi khi bắt đầu episode mới (`session/generation/instruction` đổi).
     - Luồng nền lấy frame mới nhất từ camera Pi ở tần số `video_fps ≈ 4 Hz`, ghi dấu `capture_mono = time.monotonic()` **ngay khi nhận frame**, gửi gói `next` kèm ảnh gốc (tôn trọng `--aspect_mode keep` nếu server cấu hình) và `instruction`.
     - Nhận response 1-1: đọc top-level `stop`, `visible`, `apos_id`, `opos_id`, `pointing`, và full chunk `H=10` `waypoints`.
   - Khi chuyển từ `http` sang `ws`, **toàn bộ P0/P1/P2/P3 và log JSONL không phải sửa một dòng nào**.

---

## 3. Thiết kế Local Free-Space & Obstacle Avoidance gọn sạch

**Nguyên tắc loại bỏ nợ kỹ thuật:**
- **KHÔNG** thêm model AI ngoài (không chạy thêm YOLO, DepthAnything, SAM hay segmenter nặng trên PC).
- **KHÔNG** hardcode màu sắc vật thể/gạch sàn hay hình dạng đồ vật (xóa bỏ toàn bộ `jug_vision.py`, `chair_vision.py`, `floor_objects.py`, `obstacle_pass.py`, `goal_memory.py`, `target_history.py`).

### 3.1 (a) Ground-Plane Projection & Bản đồ Không gian Tự do 3 Trạng thái

#### Phép chiếu mặt sàn đa chế độ (`floor_projection.py`)
Hỗ trợ đồng thời 2 chế độ hiệu chuẩn, tự động ưu tiên file có độ chính xác cao hơn:

| Chế độ | File cấu hình | Mô hình toán học | Ưu điểm / Phạm vi dùng |
| :--- | :--- | :--- | :--- |
| **Chế độ 1: 2D Homography** *(Khuyến nghị mới)* | `floor_homography.json` | Ma trận $\mathbf{H} \in \mathbb{R}^{3\times 3}$ ánh xạ trực tiếp pixel chuẩn hóa $(u, v, 1)^T \mapsto (x_{\text{fwd}}, y_{\text{left}}, 1)^T$ trên mặt sàn (tâm robot làm gốc, đơn vị mét). Hiệu chuẩn từ $\ge 4$ điểm mốc đo thực trên sàn (giải DLT + kiểm tra reprojection error $\le 15\text{ mm}$). | Khử hoàn toàn sai lệch lắp đặt camera (pitch, roll, yaw, lệch tâm ngang) và loại bỏ các hằng số đoán mò `FOCAL=94, col=80, CAMERA_FORWARD=0.10`. |
| **Chế độ 2: 3-mark calibration** *(Tương thích ngược)* | `floor_camera_r21.json` | Giữ nguyên công thức `FloorCamera.configure()` từ 3 vạch khoảng cách dọc `(horizon, scale, bias)` để tính độ sâu $z(v)$, kết hợp `fx, cx` từ cấu hình (fallback `FOCAL=94, cx=80` trên ảnh 160×120 nếu chưa đo intrinsics). | Chạy tương thích ngay nếu người dùng nạp lại bộ 3 vạch kiểu R21. Khi thiếu cả hai file, ghi cờ `calibrated=False` vào log và giới hạn dải kiểm tra an toàn. |

#### Phân loại 3 trạng thái: `FREE` / `OCCUPIED` / `UNKNOWN` (`local_freespace.py`)
Thay vì ngưỡng màu gạch cố định của `floor_objects.py`, mô-đun xây dựng lưới cục bộ khung thân xe (kích thước $2.0\text{ m} \times 2.0\text{ m}$, độ phân giải ô $20\text{ mm} \times 20\text{ mm}$, tức $100 \times 100$ ô) từ ảnh live (độ phân giải làm việc $320 \times 240$ để giảm nhiễu lượng tử hóa pixel xuống một nửa so với $160 \times 120$ cũ):

1. **Mặt nạ cố định thân xe (`chassis_mask`):** Loại bỏ vùng dây điện/mũi xe xuất hiện cố định ở mép dưới ảnh (thay vì hardcode điều kiện `col > 110 and row >= 82` rải rác).
2. **Mô hình nền sàn thích nghi tại chỗ (Self-Supervised Near-Field Floor Model):**
   - Trong không gian màu ít nhạy với bóng đổ (CIE-Lab chỉ dùng kênh sắc độ $(a^*, b^*)$ kết hợp trọng số nhẹ $L^*$ và độ lớn gradient cạnh Sobel $|\nabla I|$), lấy mẫu phân bố thống kê $(\mu, \Sigma)$ của dải sàn ngay trước mũi xe trong vùng đã xác nhận không có cạnh đứng (cập nhật trượt EMA chậm qua các frame trống).
   - Không có bất kỳ hằng số màu cụ thể nào (chạy được trên gạch sáng, gạch tối, sàn gỗ, bê tông).
3. **Quét tia theo từng cột ảnh (Column-wise Bottom-Up Raycast):**
   - Quét từ hàng dưới hợp lệ lên tới đường chân trời / giới hạn chiều sâu hiệu chuẩn ($z_{\max} = 1.6\text{ m}$):
     - **`FREE` (Vùng sàn trống đã quan sát):** Các pixel liên tục thỏa khoảng cách Mahalanobis màu sàn nhỏ và $|\nabla I| < \tau_{\text{edge}}$, chiếu xuống mặt sàn qua `floor_projection` ⇒ đánh dấu ô lưới là `FREE`.
     - **`OCCUPIED` (Vật cản):** Khi tia gặp đoạn chuyển tiếp bền vững (tối thiểu 3 pixel dọc liên tiếp không phải sàn kèm biên cấu trúc), điểm đáy đầu tiên $(u, v_{\text{contact}})$ được chiếu xuống mặt sàn ⇒ đánh dấu ô lưới là `OCCUPIED`.
     - **`UNKNOWN` (Vùng chưa thấy):** Toàn bộ phần phía sau điểm `OCCUPIED` trên cùng tia (vùng khuất), vùng ngoài FOV camera, vùng ngoài dải chiều sâu hiệu chuẩn, và điểm mù sát gầm xe.
4. **Quy tắc sử dụng 3 trạng thái:**
   - **Chỉ `OCCUPIED`** mới gây va chạm (`clearance < 0`) trong swept-footprint checker.
   - **`UNKNOWN` KHÔNG bị đánh đồng với `OCCUPIED`** (chấm dứt triệt để việc sàn xa/bóng đổ/che khuất 1 góc bị `visible_tracks` kết luận là vật cản). Nếu đoạn quỹ đạo đi vào vùng `UNKNOWN` ở sát xe, chỉ áp dụng giảm hệ số tốc độ tuyến tính (ví dụ $0.6\times$) để chờ ảnh mới cập nhật rõ hơn.

### 3.2 (b) Single-Margin Swept-Footprint Checker & Chứng minh khe hở 610 mm PASS

#### Loại bỏ cộng dồn margin
Cập nhật `robot_geometry.json` để khai báo kích thước phủ bì đo thực tế (bao gồm bánh Mecanum, bumper, camera, dây) và **duy nhất 1 lớp `safety_margin_mm`**:

```json
{
  "wheel_circumference_mm": 188.496,
  "wheelbase_mm": 155,
  "track_width_mm": 215,
  "body_width_mm": 305,
  "body_length_mm": 265,
  "safety_margin_mm": 35
}
```
*(Ghi chú: `305` và `265` là giá trị tạm theo cận trên R22; trước Phase 2 cần đo thước thật ngoài cùng thân xe để điền chính xác — nếu thân xe thật nhỏ hơn 305 mm thì khe dư còn lớn hơn nữa).*

Thuật toán kiểm tra trong `passage_geometry.py` (refactor):
- Sử dụng duy nhất một cặp nửa kích thước thân đã bao gồm margin:
  $$W_{\text{half}} = \frac{\text{body\_width\_mm}}{2} + m_{\text{safe}}, \qquad L_{\text{half}} = \frac{\text{body\_length\_mm}}{2} + m_{\text{safe}}$$
- Các ô `OCCUPIED` được biểu diễn bằng điểm tâm ô với bán kính hình học thực $r_{\text{cell}} = 10\text{ mm}$ (nửa ô lưới $20\text{ mm}$). **Xóa bỏ hoàn toàn** `min_radius = 55 mm`, `face_disks` padding `20..35 mm`, `MARGIN = 50 mm`, ngưỡng corridor `35 mm` và ngưỡng sweep `25 mm`.
- Lấy mẫu thân cứng hình chữ nhật dọc theo quỹ đạo với bước mịn ($\Delta s \le 15\text{ mm}$, $\Delta \theta \le 0.04\text{ rad}$), tính khoảng hở có dấu nhỏ nhất bằng `rect_gap()` trừ sai số nội suy góc `allowance`:
  $$\text{clearance} = \min_{k \in \text{poses},\; i \in \text{occupied}} \text{rect\_gap}\!\left(x_i^{(k)}, y_i^{(k)}, r_{\text{cell}}, W_{\text{half}}, L_{\text{half}}\right) - \text{allowance}$$
- Điều kiện thông qua: **`clearance >= 0`**.

#### Chứng minh bằng phép tính: Khe hở thực 610 mm phải PASS

Xét trường hợp bảo thủ (lấy `body_width_mm = 305 mm`, `safety_margin_mm = 35 mm`, ô lưới $20\text{ mm} \Rightarrow r_{\text{cell}} = 10\text{ mm}$, bước xoay tối đa $\Delta \theta = 0.04\text{ rad} \Rightarrow \text{allowance} \le 5\text{ mm}$):

| Thành phần tính bề rộng (mỗi bên) | Kiến trúc R22 cũ (FAIL) | Kiến trúc mới Single-Margin (PASS) |
| :--- | :---: | :---: |
| Nửa bề rộng thân xe ($W_{\text{body}}/2$) | 152.5 mm *(overhang đoán 45 mm)* | **152.5 mm** *(đo phủ bì thật)* |
| Lớp margin an toàn (`safety_margin`) | +50.0 mm (`MARGIN`) | **+35.0 mm** *(duy nhất 1 lớp)* |
| Ngưỡng corridor `native_pass` | +35.0 mm | **0 mm** *(đã xóa)* |
| Phình bán kính vật (`max(55mm, ...)`) | +35.0 mm | **+10.0 mm** *(nửa ô lưới 20 mm)* |
| `face_disks` + `front_pad` | +25.0 mm | **0 mm** *(đã xóa)* |
| `allowance` + ngưỡng sweep `25mm` | +25.0 mm | **+5.0 mm** *(lấy mẫu mịn)* |
| **Tổng yêu cầu mỗi bên** | **~322.5 mm** | **202.5 mm** |
| **Tổng bề rộng khe yêu cầu ($2\times$)** | **~645 mm (640–680 mm)** | **405 mm** |
| **So với khe hở thực 610 mm** | **Thiếu 35–70 mm → LUÔN FAIL** | **Dư +205 mm (+102.5 mm mỗi bên) → PASS** |

**Kiểm tra độ bền vững với sai số thực tế tại khe 610 mm:**
- Giả sử sai số chiếu mặt sàn + lượng tử hóa ở khoảng cách $1.0\text{ m}$ là $\pm 15\text{ mm}$ mỗi bên (tổng $30\text{ mm}$), và robot tiếp cận bị lệch tâm khe $\pm 50\text{ mm}$ (làm giảm khe hữu dụng tương đương $2 \times 50 = 100\text{ mm}$):
  $$W_{\text{effective}} = 405 + 30 + 100 = 535\text{ mm} < 610\text{ mm} \quad (\text{vẫn còn dư } 75\text{ mm}) \implies \textbf{PASS}$$

### 3.3 (c) Local Trajectory Rollout (Mecanum Straight / Strafe / Arc)

1. **Điều kiện kích hoạt nghiêm ngặt:**
   - Ở mỗi chu kỳ, P2 trước tiên kiểm tra **quỹ đạo gốc của LightNav** (đoạn lookahead $L_{\text{check}} = \min(0.45\text{ m}, L_{\text{chunk}})$).
   - Nếu `clearance(lightnav_traj) >= 0` ⇒ **KHÔNG kích hoạt rollout**, chuyển thẳng xuống P3.
   - Chỉ khi `clearance(lightnav_traj) < 0` ⇒ mới kích hoạt `local_planner.py`.

2. **Tập quỹ đạo ứng viên Mecanum (19 primitives cố định, horizon $T = 0.6\text{ s}$):**
   Tận dụng động học holonomic để né vật cản hoặc tự căn tâm khe 610 mm mà **giữ nguyên hướng camera hướng về mục tiêu**:
   - **Straight (giảm tốc):** $(v_x \in \{0.06, 0.10\}, v_y = 0, \omega = 0)$ — 2 ứng viên.
   - **Strafe thuần & Dịch chéo (Lateral / Diagonal):** $(v_x \in \{0.0, 0.05, 0.09\}, v_y \in \{-0.07, -0.04, +0.04, +0.07\}, \omega = 0)$ — 12 ứng viên.
   - **Arc nhẹ:** $(v_x = 0.08, v_y = 0, \omega \in \{-0.35, -0.20, +0.20, +0.35\})$ — 4 ứng viên.
   - **Standstill fallback:** $(0, 0, 0)$ — 1 ứng viên (chỉ chọn nếu cả 18 ứng viên di chuyển đều `clearance < 0`).

3. **Lọc cứng & Chấm điểm:**
   - Mọi ứng viên di chuyển phải vượt qua cùng hàm **Single-Margin Swept-Footprint Checker** (`clearance >= 0`).
   - Trong tập hợp lệ, chọn ứng viên cực tiểu hóa hàm chi phí:
     $$J(\mathbf{u}) = w_p \| \mathbf{p}_{\text{end}}(\mathbf{u}) - \mathbf{p}_{\text{ref}} \|_2 + w_\theta |\text{wrap}(\theta_{\text{end}}(\mathbf{u}) - \theta_{\text{ref}})| + w_c \frac{1}{\max(\text{clearance}(\mathbf{u}), 0.02)} + w_s \|\mathbf{u} - \mathbf{u}_{\text{prev}}\|_2$$
     trong đó $(\mathbf{p}_{\text{ref}}, \theta_{\text{ref}})$ là điểm mục tiêu cục bộ trên chunk của LightNav.
   - Nếu không có ứng viên nào hợp lệ ⇒ xuất `(0, 0, 0)` ở trạng thái `LOCAL_BLOCKED`.

4. **Trả quyền ngay về LightNav (Immediate Handback):**
   - Không lưu trạng thái "đang vòng qua vật cản" kéo dài nhiều mét.
   - Ngay khi quỹ đạo gốc của LightNav đạt `clearance >= 0` trong **2 chu kỳ liên tiếp** ($\approx 160\text{ ms}$, chống rung ở biên vật cản), P2 tắt cờ `rollout_active` và trả quyền hoàn toàn về P3.

---

## 4. Kế hoạch code theo từng Phase

### 4.1 Bảng phân loại file trong `src/vla_web_oneclick/pc/` (và cấu hình liên quan)

| File | Trạng thái | Vai trò & Hành động cụ thể |
| :--- | :--- | :--- |
| `pc/velocity_geometry.py` | **Giữ nguyên (mở rộng nhẹ)** | Giữ `Odometry`, `rotate`, `wrap`, `world_waypoint`, `TPR`. Mở rộng `load_geometry()` đọc thêm `body_width_mm`, `body_length_mm`, `safety_margin_mm`; thêm `world_trajectory()` cho chunk `H=1..10`. |
| `pc/passage_geometry.py` | **Giữ lõi / Refactor** | Giữ `rect_gap`, `turn_gap`, `swept_poses`, `path_gap` và đơn giản hóa theo **Single-Margin**. Xóa `visible_tracks`, `front_strip`, `FOCAL/HORIZON` hardcode, `TravelTrail`, `ApproachTrail`. |
| `pc/velocity_stream.py` | **Viết lại gọn (Thay thế nội dung)** | Giữ nguyên giao thức Hub/Pi (`VLA_VELOCITY_V1`, `HUB_BUILD`, watchdog, `STOP → STOPPED,QUIT`, chữ ký `start_stream`). Thay toàn bộ nhánh `MotionPolicy` bằng bộ trọng tài cứng `P0 > P1 > P2 > P3` và schema log JSONL chuẩn. |
| `pc/calibrate_floor.py` | **Nâng cấp** | Bổ sung quy trình hiệu chuẩn **2D Homography** ($\ge 4$ điểm mốc trên sàn → xuất `floor_homography.json` + in sai số mm), giữ tùy chọn tương thích 3-mark cũ. |
| `pc/floor_camera.py` | **Thay thế** | Thay bằng `pc/floor_projection.py` (giữ wrapper tương thích nếu script ngoài còn import). |
| `pc/chair_vision.py` | **Xóa** | Bỏ hoàn toàn nhận diện ghế và `VisionReader` gắn chặt với heuristic r22 (tách luồng đọc MJPEG sạch vào `local_freespace.py`). |
| `pc/jug_vision.py` | **Xóa** | Bỏ hoàn toàn hardcode bình/vật cản. |
| `pc/floor_objects.py` | **Xóa** | Bỏ hoàn toàn ngưỡng màu gạch `>12, >23` và `GROUND_END` nội suy tay. |
| `pc/obstacle_pass.py` | **Xóa** | Bỏ hoàn toàn `face_disks`, `MARGIN=50mm`, state machine `PASS_LOOK/PASS_ALONG/PASS_EXTEND`. |
| `pc/motion_policy.py` | **Xóa** | Bỏ `stop_evidence` (bỏ phiếu 2 STOP), `native_pass`, `SEARCH_TURN/SEARCH_ROLL`. Tách riêng `CommandRamp` gọn vào `mecanum_tracker.py`. |
| `pc/goal_memory.py` | **Xóa** | Không duy trì trí nhớ mục tiêu heuristic riêng ngoài LightNav. |
| `pc/target_history.py` | **Xóa** | Không duy trì lịch sử landmark màu riêng ngoài LightNav. |
| `pc/lightnav_client.py` | **Mới tạo** | Lớp `LightNavClient`, `LightNavPrediction`, `HttpLegacyAdapter` (`127.0.0.1:8785`), `WebSocketLightNavAdapter` (`lightnav-serve`, chunk `H=10`). |
| `pc/stop_supervisor.py` | **Mới tạo** | Tầng P1 độc lập: kiểm tra & latch terminal `AI_STOP`, quản lý `STOP_UNVERIFIED`, cấm sinh lệnh bypass/look. |
| `pc/mecanum_tracker.py` | **Mới tạo** | Tầng P3: Holonomic Mecanum Trajectory Tracker (mở rộng từ LightNav MPC sang `vx, vy, wz`, hỗ trợ `H=1..10`) + `CommandRamp`. |
| `pc/floor_projection.py` | **Mới tạo** | Chiếu mặt sàn hỗ trợ cả 2D Homography (`floor_homography.json`) và 3-mark (`floor_camera_r21.json`). |
| `pc/local_freespace.py` | **Mới tạo** | Đọc camera live MJPEG, phân loại lưới `FREE / OCCUPIED / UNKNOWN` không hardcode màu/vật thể. |
| `pc/local_planner.py` | **Mới tạo** | Tầng P2: Single-Margin Swept-Footprint check + Local Trajectory Rollout (Mecanum straight/strafe/arc) + Immediate Handback. |
| `robot_geometry.json` *(ở thư mục cha)* | **Cập nhật** | Bổ sung `body_width_mm`, `body_length_mm`, `safety_margin_mm` từ số đo thật. Dọn dẹp toàn bộ `backup_r*`, `*.before_*` bằng git trước khi code. |

### 4.2 Lộ trình triển khai theo từng Phase

- **Phase 2 — Lõi điều khiển sạch & STOP Contract (Mục tiêu: Đạt Group A 5/5):**
  1. Dọn file rác (`backup_*`, `*.before_*`), khôi phục working tree `ref/LightNav-0`, cập nhật `robot_geometry.json` với số đo thật.
  2. Triển khai `lightnav_client.py` (trước mắt chạy `HttpLegacyAdapter` hỗ trợ full chunk + fallback 1 điểm), `stop_supervisor.py`, `mecanum_tracker.py`, và viết lại `velocity_stream.py` với tầng P0, P1, P3 (tạm để P2 pass-through).
  3. Viết unit test offline + chạy nghiệm thu **Group A (5/5)**.

- **Phase 3 — Ground-Plane Projection & Single-Margin Safety Checker (Mục tiêu: Đạt Group B):**
  1. Nâng cấp `calibrate_floor.py` (2D Homography), triển khai `floor_projection.py`, `local_freespace.py`, refactor `passage_geometry.py`.
  2. Tích hợp P2 ở chế độ kiểm tra an toàn (chưa rollout hoặc bật kiểm định log song song) để xác minh phép chiếu và khe hở 610 mm.
  3. Nghiệm thu **Group B**.

- **Phase 4 — Local Trajectory Rollout & Dọn sạch code R22 (Mục tiêu: Đạt Group C):**
  1. Triển khai `local_planner.py` (19 Mecanum primitives + immediate handback) và nối hoàn chỉnh `P0 > P1 > P2 > P3` trong `velocity_stream.py`.
  2. Xóa bỏ hoàn toàn 7 file heuristic R22 cũ (`chair_vision.py`, `jug_vision.py`, `floor_objects.py`, `obstacle_pass.py`, `motion_policy.py`, `goal_memory.py`, `target_history.py`).
  3. Nghiệm thu **Group C**.

- **Phase 5 — WebSocket `lightnav-serve`, Chunk H=10 & Stress Test (Mục tiêu: Đạt Group D):**
  1. Hoàn thiện & A/B test `WebSocketLightNavAdapter` kết nối `lightnav-serve` (`--horizon 10`, `--aspect_mode keep`).
  2. Tinh chỉnh trọng số $Q, R, R_\Delta$ của Mecanum Tracker theo đáp ứng thực tế của động cơ.
  3. Nghiệm thu **Group D**.

### 4.3 Schema Log JSONL chuẩn cho Debug

Mỗi phiên chạy tạo 1 file `pc/logs/velocity_YYYYMMDD_HHMMSS_ffffff.jsonl` (mỗi dòng là 1 JSON object). Mọi sự kiện đều có 3 trường gốc: `at` (PC monotonic seconds), `tick` (số thứ tự chu kỳ 12.5 Hz), `event` (tên sự kiện).

| `event` | Tần suất ghi | Các trường dữ liệu chính |
| :--- | :--- | :--- |
| `session_start` | 1 lần đầu phiên | `pc_build`, `hub_build`, `identity`, `backend` (`http_legacy`\|`ws_lightnav`), `geometry` (`body_width_mm`, `body_length_mm`, `safety_margin_mm`), `calibration` (`mode`: `homography`\|`3mark`\|`uncalibrated`, `reproj_err_mm`). |
| `lightnav_pred` | Mỗi khi có `job_id` mới | `source`, `job_id`, `frame_seq`, `capture_mono`, `predict_ms`, `stop`, `visible`, `apos_id`, `opos_id`, `num_waypoints`, `waypoints_body`. |
| `stop_decision` | Khi P1 kích hoạt hoặc đổi trạng thái | `state` (`HOLD_UNVERIFIED`\|`LATCHED_AI_STOP`\|`CLEARED`), `reason`, `job_id`, `visible`, `opos_id`. |
| `safety_eval` | Mỗi chu kỳ có đánh giá P2 (hoặc khi đổi trạng thái) | `lightnav_safe`, `min_clearance_m`, `occupied_cells`, `free_ratio`, `unknown_ratio`, `rollout_active`, `chosen_primitive`, `handback_count`. |
| `control_tick` | Mỗi chu kỳ 12.5 Hz | `active_layer` (`P0_FAULT`\|`P1_STOP`\|`P2_ROLLOUT`\|`P2_BLOCKED`\|`P3_TRACKER`), `mode`, `pose_odom` `[x,y,yaw]`, `cmd_target` `[vx,vy,wz]`, `cmd_sent` `[vx,vy,wz]`, `seq`, `ack_seq`, `odom_gap_ms`. |
| `odometry` / `ack` / `relay` | Theo gói Hub/Pi | `seq`, `ticks`, `pose`, `round_trip_ms`, `line`. |
| `decision_jpeg` | Tối đa 12 ảnh sự kiện quan trọng | `tag` (`goal_stop`, `stop_unverified`, `rollout_start`, `local_blocked`), `live_frame`, `jpeg_b64`. |
| `session_end` | 1 lần cuối phiên | `reason`, `stop_confirmed`, `duration_s`, `nonzero_cmds_after_stop` (bắt buộc `= 0`), `rollout_ratio`. |

**Ví dụ 2 dòng log chuẩn:**
```json
{"at": 1042.318, "tick": 128, "event": "safety_eval", "lightnav_safe": true, "min_clearance_m": 0.112, "occupied_cells": 42, "free_ratio": 0.68, "unknown_ratio": 0.29, "rollout_active": false, "chosen_primitive": null, "handback_count": 0}
{"at": 1042.320, "tick": 128, "event": "control_tick", "active_layer": "P3_TRACKER", "mode": "FOLLOW", "pose_odom": [0.842, -0.015, 0.031], "cmd_target": [105, -8, 40], "cmd_sent": [105, -8, 40], "seq": 129, "ack_seq": 128, "odom_gap_ms": 42}
```

### 4.4 Ma trận kiểm thử theo thứ tự: Group A (5/5 trước) → Group B → Group C → Group D

> **Cổng chất lượng (Quality Gate):** Phải đạt **5/5 bài test của Group A** trước khi bật bất kỳ logic vật cản nào của Group B và C.

| Nhóm | Mã | Kịch bản kiểm thử | Điều kiện đầu vào | Tiêu chí PASS định lượng |
| :---: | :---: | :--- | :--- | :--- |
| **A** *(5/5 trước)* | **A1** | Handshake Hub/Pi & Shutdown sạch | Chạy thật qua SSH/USB tới Pi + Hub `R17_DIRECTIONAL_EXIT`. | Nhận `BRIDGE_READY,VLA_VELOCITY_V1` + `ODOM`; gửi ≥ 20 lệnh `V`; kết thúc nhận `STOPPED,QUIT` (`stop_confirmed=True`). |
| **A** | **A2** | Bám quỹ đạo Mecanum không gian trống | Sàn trống 2 m; test cả 1 waypoint và chunk `H=10` (tiến thẳng, dịch ngang, rẽ cong). | Quỹ đạo mượt không giật, bám đúng hướng/tốc độ trong giới hạn Hub, không xuất hiện cảnh báo `PLAN_EXPIRED`. |
| **A** | **A3** | STOP hợp lệ (Terminal Latch) | LightNav trả `stop=True, visible=True, opos∈1..1296`. | Cắt vận tốc về `(0,0,0)` trong ≤ 1 chu kỳ (≤ 80 ms); kết thúc `AI_STOP`; log ghi `nonzero_cmds_after_stop == 0`. |
| **A** | **A4** | STOP mơ hồ (Safety Hold) | LightNav trả `stop=True, visible=False` (hoặc `opos=None`), sau đó trả non-STOP mới. | Giữ `(0,0,0)` ở `STOP_UNVERIFIED`; **0 lệnh bypass/look/search**; chỉ chạy tiếp khi có non-STOP có `capture_mono > held_stop_at`. |
| **A** | **A5** | P0 E-STOP / Watchdog / Link Lost | Bấm dừng Web UI, rút/tắt server 8785, hoặc giả lập trễ ODOM > 1.1 s. | P0 cắt ngay `(0,0,0)` bypass ramp, thoát phiên an toàn, Hub dừng hẳn trong ≤ 250 ms. |
| **B** | **B1** | Kiểm định phép chiếu mặt sàn | Đặt mốc đo tại 0.3 m, 0.6 m, 1.0 m, 1.5 m (test cả 2D Homography và 3-mark). | Sai số ngang tại 1.0 m ≤ 20 mm; phân biệt đúng `FREE / OCCUPIED / UNKNOWN` trên log. |
| **B** | **B2** | **Khe hở 610 mm — đi thẳng tâm khe** | Hai vật cản cố định tạo khe rộng đúng 610 mm, robot đặt chính tâm. | **PASS 5/5 lượt liên tiếp**, `min_clearance_m > 0`, 0 lần báo `PASSAGE_NOT_VERIFIED`. |
| **B** | **B3** | **Khe hở 610 mm — lệch tâm ±40 mm** | Robot đặt lệch trái/phải 40 mm trước khe 610 mm. | Đi qua an toàn không chạm mép (pass trực tiếp hoặc strafe nhẹ căn tâm). |
| **B** | **B4** | Khe hẹp không đủ thân xe (350 mm) | Đặt 2 vật cản cách nhau 350 mm (< $W_{\text{req}} = 405\text{ mm}$). | P2 chặn cứng (`clearance < 0`), xe dừng an toàn trước khe, không va chạm. |
| **B** | **B5** | Sàn bóng đổ / Vùng `UNKNOWN` xa | Bóng đổ đậm trên sàn trống hoặc góc khuất ngoài FOV. | Không báo vật cản giả (`false positive`), robot vẫn bám LightNav bình thường. |
| **C** | **C1** | Né vật cản giữa đường & Trả quyền ngay | Đặt vật cản chắn quỹ đạo LightNav, chừa lối trống bên cạnh ≥ 500 mm. | P2 kích hoạt strafe/arc rollout né gọn không chạm, và trả quyền về P3 trong ≤ 0.3 s sau khi đường gốc thông thoáng. |
| **C** | **C2** | Tiến sát mục tiêu & AI STOP (Chống xung đột) | Robot tiến sát chân ghế/mục tiêu cho tới khi LightNav phát `STOP`. | P1 thắng tuyệt đối, kết thúc `AI_STOP` với `nonzero_cmds_after_stop == 0`; P2 không bao giờ ép vòng tránh mục tiêu. |
| **C** | **C3** | Ngõ cụt hoàn toàn | Chắn kín cả phía trước và 2 bên (mọi ứng viên rollout `clearance < 0`). | Dừng yên `(0,0,0)` ở `LOCAL_BLOCKED`, không tự ý lùi mù / xoay mù; thoát sạch sau timeout. |
| **D** | **D1** | A/B Test HTTP 8785 vs WS `lightnav-serve` | Cùng kịch bản chạy trên `HttpLegacyAdapter` và `WebSocketLightNavAdapter` (`H=10`, `--aspect_mode keep`). | Cả hai adapter chạy ổn định không sửa lõi điều khiển; đánh giá độ mượt và độ trễ `predict_ms`. |
| **D** | **D2** | Đổi Instruction / Pause giữa chừng | Đổi lệnh hoặc bấm Pause trên Web UI khi robot đang chạy hoặc đang rollout. | Dừng ngay lập tức, thoát `TASK_CHANGED` / `AI_PAUSED` với `stop_confirmed=True`. |
| **D** | **D3** | Chạy liên tiếp 10 episode | Khởi chạy 10 phiên liên tục không restart Pi/Web UI. | 10/10 phiên reset sạch `STOP Supervisor` và `Odometry`, không rò rỉ tài nguyên hay kẹt cổng USB. |
| **D** | **D4** | Đa dạng môi trường ánh sáng / mặt sàn | Kiểm thử trên ≥ 2 loại mặt sàn hoặc 2 điều kiện đèn (sáng / tắt bớt đèn). | `local_freespace` thích nghi không cần sửa ngưỡng màu trong code. |
