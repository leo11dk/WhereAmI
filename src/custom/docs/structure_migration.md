# 2026-12-01 기능별 구조 정리

공식 README의 고정 진입점은 유지한다. 미션 클래스·플래너·bringup 경로는 동일하며
일반 실행에서 개발 챕터를 고르지 않는다. 기본 온라인 방식, SLAM 및 저장 지도 백엔드는 보존한다.

| 이전 경로/이름 | 현재 경로/이름 |
|---|---|
| haic_m1_sensors/ | common/haic_sensors/ (ROS·Python 이름 haic_sensors) |
| haic_m1_navigation/ | common/haic_navigation/ (ROS·Python 이름 haic_navigation) |
| common/navigation.py | common/navigation_client.py |
| m1_runtime.json | common/config/navigation.json |
| m1_tools/try_m1.py | practice/navigation/run_goal.py |
| m1_tools/try_route.py | practice/navigation/run_route.py |
| m1_tools/calibrate_world.py | practice/navigation/calibrate_map.py |
| m1_tools/check_m1.py | practice/checks/run_checks.py |
| sensor_check_node.py | practice/diagnostics/check_sensors.py |
| sensors_stage1.rviz | practice/rviz/sensors.rviz |
| chapter.launch.py | common launch/navigation.launch.py + practice/launch/development.launch.py |
| README_M1_CURRENT.md | practice/README.md (내용 재작성) |
| VALIDATION_M1.md | docs/validation/navigation.md |
| 기존 상세 README | docs/navigation.md |
| tests/test_mission_protocol.py | common/tests/test_navigation_client.py + mission_1/tests/test_mission_1_adapter.py |
| tests/test_m1_rules.py | common/tests/test_sensor_only_rules.py |
| 목표·경로 CLI 테스트 | practice/tests/ |
| HAIC_M1_SHOW_MAP | HAIC_NAV_SHOW_MAP |
| HAIC_M1_RUNTIME_FILE | HAIC_NAV_CONFIG |
| HAIC_M1_DATA_DIR | HAIC_NAV_DATA_DIR |
| HAIC_M1_CHAPTER | 일반 실행에서 제거; 연습 launch의 stage 인자 사용 |

기존 API·패키지·환경 변수 이름을 사용하는 자체 스크립트는 위 표에 맞춰 갱신한다.
이전 학습·시험 로그의 명령과 소스 해시는 당시 구조를 기록한 것이므로 바꾸지 않았다.
프로젝트 밖 log/ 아래 실험 재현 스크립트 역시 당시 기록이며 새 실행 명령은 현재 안내를 따른다.

일반 bringup은 공통 센서·선택한 지도/위치 추정·내비게이션과 선택적 RViz만 시작한다.
진단 노드와 단계별 실행은 practice에 둔다. 저장 지도 매핑·정합 기능은 삭제하지 않았다.
단일 목표·연속 경로 도구는 session.py로 연습 설정 생성과 프로세스 종료를 공유한다.
현재 디렉터리 구조는 custom/README.md, 상세 기능은 docs/navigation.md에 설명한다.

저장 지도 전용 모듈 이름도 역할이 드러나도록 변경했다:
`mapping_node.py` → `manual_mapping_node.py`, `localization_node.py` →
`saved_map_localization_node.py`, `alignment_node.py` → `map_alignment_node.py`,
`alignment_core.py` → `map_alignment.py`. ROS 실행 명령(mapping/localization/alignment)은 유지한다.
