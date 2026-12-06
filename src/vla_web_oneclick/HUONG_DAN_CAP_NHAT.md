# Cài LightNav Velocity Stream trên Windows, Pi và Hub

Bản này dùng cùng model LightNav đang cài trên Windows. PC lấy waypoint đầu tiên do model dự đoán và căn theo odometry encoder ở thời điểm gần lúc nhận ảnh. PC gửi vận tốc tiến, ngang và quay qua một phiên SSH. Pi giữ độc quyền một phiên USB tới Hub. Hub điều khiển tốc độ 4 bánh bằng encoder và cập nhật mục tiêu theo dòng lệnh.

| Tệp trong ZIP | Đích | Vai trò |
|---|---|---|
| `start.py`, `control_web.py`, `install_view.py` | Windows, thư mục `vla_web_oneclick` mới | Web và khởi động |
| `pc/velocity_stream.py`, `pc/velocity_geometry.py` | Windows, thư mục `vla_web_oneclick/pc` mới | Đọc waypoint, tích phân encoder thành odometry, gửi tốc độ |
| `robot_geometry.json` | Windows, cạnh `start.py` | Kích thước xe đã đo |
| `pi/motion_pi_velocity_v1.py` | Pi, `~/mecanum_robot/tests/` | Chuyển lệnh SSH sang USB và nhận encoder |
| `hub/motion_hub_velocity_v1.py` | Hub, thư mục gốc | PI tốc độ bánh và watchdog |

## 1. Dừng bản cũ và giải nén

Bấm **Dừng xe**, đợi xe đứng yên rồi tắt nguồn động cơ ORC. Nhấn **Ctrl+C** trong cửa sổ web cũ chạy ở cổng 8877. Có thể để Pi và LightNav 8785 hoạt động. Dùng thư mục riêng để có thể mở lại bản 6 sau khi kết thúc phiên mới.

Tải `VLA_VELOCITY_STREAM_V1.zip` về Downloads, rồi mở PowerShell.

```powershell
$download = Join-Path $env:USERPROFILE 'Downloads'
$vel = Join-Path $download 'VLA_VELOCITY_STREAM_V1'
Expand-Archive -LiteralPath (Join-Path $download 'VLA_VELOCITY_STREAM_V1.zip') -DestinationPath $vel
Set-Location (Join-Path $vel 'vla_web_oneclick')
```

## 2. Chép file lên Pi rồi nạp firmware Hub

Trong PowerShell đang ở thư mục `vla_web_oneclick`, chạy:

```powershell
scp .\pi\motion_pi_velocity_v1.py .\hub\motion_hub_velocity_v1.py admin123@192.168.1.45:/home/admin123/mecanum_robot/tests/
ssh admin123@192.168.1.45
```

Sau khi đã vào Pi, chạy lần lượt:

```bash
cd ~/mecanum_robot/tests
~/mecanum_robot/.venv/bin/python -m mpremote connect /dev/ttyACM0 resume fs cp motion_hub_velocity_v1.py :motion_hub_velocity_v1.py
~/mecanum_robot/.venv/bin/python motion_pi_velocity_v1.py --check
exit
```

Phép kiểm tra nạp đúng chương trình Hub và xác nhận STOP qua USB. Kết quả mong đợi là `PASS,USB_AND_STOP_NO_MOTION`. Cổng USB phải rảnh. Nếu hiện lỗi cổng bận, đóng cửa sổ cũ đang dùng Hub trước khi chạy lại. Script tái sử dụng `motion_pi_long_v1.py` trên Pi và `motion_forward_r040.py` trên Hub từ bản đang chạy. Giữ nguồn động cơ ở trạng thái tắt trong bước này.

## 3. Đo và điền kích thước thật

Trên Windows, mở file `robot_geometry.json` cạnh `start.py`. Thay ba giá trị `null` bằng số đo **mm**, dùng dấu chấm nếu có phần thập phân.

| Trường | Cách đo |
|---|---|
| `wheel_circumference_mm` | Chu vi lăn của bánh. Có thể lấy đường kính ngoài bánh nhân π làm giá trị đầu, rồi đối chiếu bằng quãng đường lăn. |
| `wheelbase_mm` | Khoảng cách dọc từ tâm bánh trước đến tâm bánh sau. |
| `track_width_mm` | Khoảng cách ngang từ tâm bánh trái đến tâm bánh phải. |

Bản này dùng mô hình bánh mecanum kiểu X, bốn bánh cùng kích thước và dấu encoder từ firmware đang chạy. Odometry từ bánh có thể sai khi trượt. Cần kiểm tra dấu chuyển động thực tế trước khi chạy trên sàn.

## 4. Mở web và thử có người giám sát

1. Chạy **`01_MO_WEB_DIEU_KHIEN.cmd`** trong thư mục mới. Web ở http://127.0.0.1:8877/ có tiêu đề **LightNav Velocity**. Dùng **Ctrl+F5** nếu cần. Một ô lệnh và một ô số ảnh dùng cho cả quan sát và chạy.
2. Nhập `Go to the brown wooden chair and stop.`, chọn **4 ảnh** nếu muốn đối chiếu với log cũ, rồi bấm **Bật Camera/AI (quan sát)**. Kiểm tra ảnh và đường dự đoán. Nút quan sát chưa chạy mô-tơ.
3. Kê cố định xe sao cho bánh quay tự do, camera nhìn thấy mục tiêu và công tắc ORC trong tầm tay. Bật nguồn động cơ, bấm **Bắt đầu xe**, thử một lượt ngắn rồi **Dừng xe**. Kiểm tra cả bốn bánh dừng, log có `FINISHED,USER_STOP`. Nếu có chuyển động sai chiều hoặc lệnh dừng không được xác nhận, cắt nguồn ORC trước khi xem log.
4. Khi đã kiểm tra trên giá, chạy lượt ngắn trên sàn bằng phẳng, rộng và trống. Đặt ghế lệch hướng để kiểm tra xe vừa tiến vừa quay. Dừng ngay khi xe đi sai hướng hoặc tiến vào khoảng đệm. Sau lượt, bấm **Xuất log → Tải ZIP**. Nếu cần quay lại bản 6, đóng web Velocity và chạy file .cmd của thư mục bản 6.

## Tín hiệu để đọc log

- `STREAM_PLAN` ghi frame, góc yaw và thời gian suy luận. Góc vẫn theo waypoint model trên mỗi dự đoán. Trạng thái “chưa thấy mục tiêu” chỉ được ghi nhận, không ép xe quay theo mẫu cố định.
- `pc_logs/velocity_*.jsonl` ghi waypoint, pose encoder, vận tốc và thời gian từ ghi lệnh đến nhận xác nhận. `pi_logs/` lưu mẫu encoder từ Hub.
- Nhịp đặt lệnh mục tiêu là **10 Hz**, Hub lấy mẫu encoder mỗi **50 ms**. Watchdog tại Hub cắt PWM nếu ngừng nhận lệnh hợp lệ trong **250 ms**. Xe có thể còn trôi sau khi cắt PWM. Lỗi hoặc mất kết nối cần người vận hành có thể ngắt nguồn ORC.
- Giới hạn chạy thử là 0,12 m/s tổng vận tốc tịnh tiến, 0,08 m/s ngang, 0,75 rad/s quay và 48 RPM mỗi bánh. Đây là mức khởi đầu để thử, chưa có kiểm chứng trên xe với bộ điều khiển này.
- `AI_STOP` là tín hiệu dừng của model. `PLAN_EXPIRED` báo dự đoán đã quá cũ. `VELOCITY_STOP_UNCONFIRMED` báo PC chưa nhận xác nhận USB đã đóng; kiểm tra xe và công tắc ORC.
- Phần chạy model giữ cấu hình LightNav hiện có. Vòng bám waypoint dùng phản hồi encoder và giới hạn vận tốc. Stack triển khai ROS 2 của tác giả sử dụng thêm MPC; bản này chưa chạy MPC và chưa kiểm chứng góc thực bằng IMU.

Nguồn: [Luồng client LightNav và waypoint sang vận tốc](https://github.com/lightorigins/LightNav-0/blob/3015508b70fb6e30bbd66701e94c9b916dcb8df8/docs/DEPLOYMENT.md#robot-client-loop), [Căn waypoint theo odometry tại thời điểm ảnh](https://github.com/lightorigins/LightNav-0/blob/3015508b70fb6e30bbd66701e94c9b916dcb8df8/robot_deploy/README.md#packages), [Động học mecanum](https://docs.wpilib.org/en/latest/docs/software/kinematics-and-odometry/mecanum-drive-kinematics.html).
