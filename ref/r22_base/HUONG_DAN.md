# R22 cho xe mecanum dùng LightNav

Bản PC này dùng với Control Hub báo `R17_DIRECTIONAL_EXIT`. Mỗi lần LightNav gửi waypoint mới trong lúc xe đang vòng, PC kiểm tra lại hướng ấy theo vị trí xe lúc camera chụp, bề ngang thân xe và các vật đã quan sát. Khi đường đi phù hợp, xe bám lại waypoint đầu của LightNav ngay trong đoạn né.

## Cài và chạy trên Windows

1. Bấm **Dừng xe** và đóng terminal đang mở web cổng 8877. Có thể giữ camera đang bật.
2. Tải `VLA_R22_LIGHTNAV_NE_HAI_VAT.zip`, chọn **Extract All**. Trong thư mục đã giải nén, nhấp đúp **CAI_VA_MO_R22.cmd**. Cài đặt dùng Python trong `Downloads\LightNav_Local_PC_v1\.ai_venv` và web trong `Downloads\VLA_VELOCITY_STREAM_V1\vla_web_oneclick`.
3. Khi thấy `VLA_R22_PC_INSTALLED`, cửa sổ lệnh mở web. Nhập `Go to the blue chair and stop.`, bấm **Bật Camera/AI (quan sát)**, chờ ảnh cập nhật và AI báo **READY**, rồi bấm **Bắt đầu xe**. Trong **Chi tiết**, lượt mới phải hiện `R22_LIGHTNAV_PASS,waypoint=0`. **Xuất log** gom dữ liệu của lượt đó.

Nếu đang dùng PowerShell, có thể mở thư mục vừa giải nén rồi gõ `.\CAI_VA_MO_R22.cmd`. Khi cổng 8877 đang bận, trình cài báo lỗi và chỉ rõ cửa sổ cần đóng.

## Khi có hai vật cản

Xe nhớ vị trí vật theo encoder trong khi camera xoay. Khi thân và góc sau qua vật đầu, bộ điều khiển có thể chuyển sang xử lý vật thứ hai. Khi cần nhìn lại mục tiêu, xe ghi hướng đang vòng. Nếu hướng về mục tiêu vẫn bị chắn, xe có thể trở về hướng đó và tiến tối đa khoảng 15 cm trên lối có bằng chứng sàn trống trước khi nhìn lại. Điều kiện tiến dựa trên quãng đường và ảnh mới.

Khi một vật thấp che sát phần thân xe trong ảnh, bộ điều khiển xét mép che và vệt đường vừa đi. Có vệt thẳng thì xe có thể lùi thẳng. Với vệt cong nhẹ đã đo được và đủ chỗ cho cả thân xe, xe có thể lùi theo độ cong của vệt đó. Camera hướng trước nên khả năng lùi phụ thuộc vào những vị trí xe thực sự đã đi qua. Sau báo bánh bị ghì của Hub, bộ điều khiển chỉ dùng các trục thoát mà Hub chấp nhận.

| Dòng trong Chi tiết hoặc log | Ý nghĩa |
| --- | --- |
| `PASS_LIGHTNAV` | Xe nhận lại waypoint đầu của mô hình trong lúc né. |
| `PASS_VERIFY_VIEW` | Xe đang đối chiếu một góc nhìn mới về phía mục tiêu. |
| `PASS_EXTEND` | Xe tiến thêm trên lối vòng đã kiểm tra. |
| `PASS_BACKTRACK` / `PASS_RETRACE` | Xe lùi trên vệt đã đi, tương ứng với vệt thẳng hoặc cong nhẹ. |
| `TERRAIN_EXIT` | PC đã chọn được hướng tiến thoát sau khi Hub báo ghì bánh. Hub xác nhận xe thực sự thoát bằng encoder. |
| `PASSAGE_NOT_VERIFIED` | Xe đã dừng vì thiếu bằng chứng về một đường di chuyển đủ chỗ. |
| `FINISHED,AI_STOP` / `FINISHED,TARGET_AT_STANDOFF` | Lượt đã kết thúc sau khi xác nhận mục tiêu. |

Trong JSONL, `clearance_sample` ghi phép kiểm tra waypoint, vật gần mép dưới camera, trạng thái nhìn lại và việc góc sau đã qua vật chính. `session.floor_projection.calibrated` cho biết PC có đọc hiệu chuẩn mặt sàn hay đang dùng thông số mặc định. Sai số ảnh đơn và trượt bánh vẫn ảnh hưởng khoảng cách ước tính. Các tệp hiệu chuẩn và hình học được đọc từ bản web hiện có.

## Phục hồi bản trước

Trình cài in dòng `PC_BACKUP` khi thay tệp. Giữ đường dẫn xuất hiện ngay trước `VLA_R22_PC_INSTALLED` ở lần cài đầu. Dừng xe, đóng terminal web, mở PowerShell tại thư mục R22 đã giải nén rồi chạy các dòng sau. Khi được hỏi, dán nguyên đường dẫn thư mục sau chữ `PC_BACKUP`.

```powershell
$dl = Join-Path $env:USERPROFILE 'Downloads'
$web = Join-Path $dl 'VLA_VELOCITY_STREAM_V1\vla_web_oneclick'
$py = Join-Path $dl 'LightNav_Local_PC_v1\.ai_venv\Scripts\python.exe'
$backup = Read-Host 'Duong dan PC_BACKUP cua lan cai dau'
& $py -X utf8 .\cai_r22.py $web --restore $backup
```

Kết quả phục hồi thành công là `PC_RESTORED`.
