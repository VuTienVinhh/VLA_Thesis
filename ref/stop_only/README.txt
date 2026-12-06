R22 LIGHTNAV STOP ONLY (one module patch)
1. Stop robot, isolate motor power, close old web process. Extract ZIP in Downloads.
2. Run CAI_R22_STOP.ps1 using PowerShell -NoProfile -ExecutionPolicy Bypass -File.
3. Must see PC_CHECK R22_LIGHTNAV_STOP_ONLY R17_DIRECTIONAL_EXIT and VLA_R22_STOP_ONLY_INSTALLED. If SOURCE_MISMATCH, stop and inspect printed file; never force install.
4. Reopen existing 01_MO_WEB_DIEU_KHIEN.cmd. Test stationary STOP/ACK first, then one supervised straight unobstructed trial, 5 consecutive real passes before testing one obstacle. Keep people out of robot path and manual STOP ready. Measure distance from front bumper to target. Model STOP is not independent distance verification.
5. Rollback: close web, isolate motor power, run same PowerShell with -Rollback. Expect R22_ORIGINAL_RESTORED. Backup is separate under VLA_ARCHIVE_BEFORE_R22. Original 10 other R22 modules, all configs and firmware unchanged.
See AUDIT.txt for evidence, limitations, and test scope. No claim of real robot PASS.
