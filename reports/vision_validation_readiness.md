# 视觉公开数据与安全演练准备度

| 数据源 | 用途 | 许可状态 | 本地状态 | 媒体文件 |
|---|---|---|---|---:|
| D-Fire | training_and_internal_test_baseline | verified_open | ready | 21,527 |
| Indoor Fire Smoke Dataset | external_indoor_image_validation | manual_terms_review_required | blocked_manual_terms | 0 |
| FURG Fire Dataset | external_temporal_fire_validation | verified_open | ready | 24 |
| MIVIA Smoke Detection Dataset | external_temporal_smoke_and_hard_negative_validation | manual_terms_review_required | blocked_manual_terms | 0 |
| FASDD | optional_scale_training_or_external_validation | license_review_required | quarantined_license_review | 0 |
| NIST Fire Dynamics Simulator and Smokeview | safe_synthetic_scenario_generation | verified_open | approved_not_installed | 0 |
| NIST Fire on the Web Archive | reference_and_selected_external_clips | per_item_review_required | reference_registered | 0 |

## 科学边界

Public and synthetic data can validate an engineering prototype. Only target-site, camera-disjoint data can support an equipment-room performance claim.

## 安全演练

- camera_obstruction：允许；Place a removable opaque card in front of the camera without touching the lens.
- lighting_and_reflection：允许；Record daylight, low light, backlight and reflected light without modifying energized equipment.
- water_vapor_hard_negative：允许；Use prerecorded vapor video or a humidifier only in a dry, isolated area away from powered devices and alarms.
- fds_synthetic_smoke_fire：允许；Render labelled smoke/fire scenes with NIST FDS and Smokeview; mark every sample as synthetic.
- open_flame_or_fault_injection：禁止；Never create open flame, electrical faults, overheating, water leaks or smoke near equipment for this project.
