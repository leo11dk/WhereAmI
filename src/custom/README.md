# 팀 코드 구조

공식 README 3.2~3.7의 실행 규약에 따라 미션·플래너·bringup 진입점은 원래 위치를 유지한다.
모든 제출 코드는 이 `custom/` 안에 둔다. 룰북의 Mapping·Localization·Navigation 제출 항목을
공통 기능으로 관리하고, 시나리오 생성·심판 평가·진단 실행은 연습 코드에만 둔다.

```text
custom/
├── bringup.launch.py             # 공식 실행기가 한 번 호출하는 공통 노드 시작점
├── robot.yaml                    # 센서 배치·보행 정책 설정
├── planner/planner.py            # 명령 해석과 미션 순서
├── mission_1/                    # 미션 1 목표 처리 + 전용 tests/
├── mission_2/ … mission_6/       # 각 미션의 동작
├── common/
│   ├── navigation_client.py      # go_to/get_position/get_room 등 미션 공용 API
│   ├── landmarks.py, regions.py  # 공개 좌표 인터페이스·구역·관측한 방 용도
│   ├── landmark_routes.py        # 같은 구역 직행·다른 구역 출입 경유점
│   ├── config/navigation.json    # 공통 주행 설정
│   ├── haic_sensors/             # ROS 패키지: LiDAR/IMU 전처리
│   ├── haic_navigation/          # ROS 패키지: 위치 추정·지도·SLAM·경로·주행
│   └── tests/                   # 미션 공용 API·센서 사용 규칙 검사
├── practice/
│   ├── navigation/              # 단일 목표·연속 경로·수동 지도 보정
│   ├── diagnostics/             # 센서 상태 진단과 설정
│   ├── launch/                  # 단계별 개발 실행
│   ├── rviz/                    # 센서 전용 디버그 화면
│   ├── checks/                  # 전체 CPU 테스트 실행기
│   └── tests/                   # 연습 CLI·개발 모드 검사
├── docs/                        # 상세 안내·구조 변경표·검증 기록
└── requirements.txt, ros_packages.txt
```

## 파일을 추가하는 기준

- 여러 미션이 사용하는 기능은 `common/`, 특정 미션의 절차는 해당 `mission_N/`에 둔다.
- ROS 입출력과 계산은 각 공통 패키지 안에서 구분한다. `*_node.py`는 ROS 노드,
  `*_core.py`와 `geometry.py`, `planning.py` 등은 계산 모듈이다.
- 각 ROS 패키지는 모듈·설정·launch·테스트를 함께 관리한다. 바깥/안쪽 패키지 이름이
  같은 것은 ROS Python 패키지 설치 구조다.
- 새 미션은 `custom.common.navigation_client.NavigationClient`로 주행을 요청한다.
  공통 노드가 미션 모듈이나 연습 도구를 import하지 않도록 한다.
- 시나리오 파일 생성·공식 referee 비교·수동 보정·디버그 실행은 `practice/`에 둔다.
  저장 지도 기반 위치 추정은 실제 실행 백엔드이므로 `common/`에 보존한다.
- 공통 ROS 노드의 tests는 패키지 내부, 공통 API tests는 `common/tests`,
  특정 미션 tests는 `mission_N/tests`, 연습 도구 tests는 `practice/tests`에 둔다.

## 빌드와 실행

저장소 루트의 ROS 빌드 터미널에서:

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --base-paths src/custom --packages-up-to haic_navigation
```

프로젝트 실행 환경을 활성화한 터미널에서 `source install/setup.bash`를 실행한다.
공식 실행은 기존 `src/main.py`를 사용한다. 공통 bringup은 모든 미션 동안 유지된다.
기존 패키지 이름으로 source했던 터미널은 새 터미널에서 환경과 overlay를 다시 불러온다.

```bash
python src/custom/practice/navigation/run_goal.py --goal 16 12 --headless
python src/custom/practice/navigation/run_route.py --slam --goal 16 18 --goal 16 11 --headless
python src/custom/practice/checks/run_checks.py
```

실행 환경 변수는 `HAIC_NAV_CONFIG`, `HAIC_NAV_DATA_DIR`, `HAIC_NAV_SHOW_MAP`이다.
기본 설정 파일은 `common/config/navigation.json`, 지도 저장 위치는 `common/data/navigation`이다.
파일 이동과 함께 바뀐 이름은 [변경표](docs/structure_migration.md)에 정리했다.

- [다른 작업자용 공통 API 참고](docs/common_api.md)
- [공통 내비게이션 상세 안내](docs/navigation.md)
- [연습·진단 도구 안내](practice/README.md)
- [공통 내비게이션 검증 기록](docs/validation/navigation.md)

최초 시작 위치 가정, 리스폰과 SLAM 세션 제한, 문 관측 보정 및 TF 지연 처리 조건은
상세 안내를 따른다. 구조 정리는 해당 알고리즘이나 대회 정책 학습 요구를 변경하지 않는다.

## Planner

Write one English paragraph in the order you want the robot to act. Use the announced waypoint and cone color. Do not write mission numbers.

> Walk to the point (15.5, 18.0). Stop in front of the blue cone. Cross the cliff course. Identify the rooms and deliver the pencil to the classroom. Use the Panda arm to place the wooden pencil into its holder. Kick the soccer ball into the goal.

Edit the example with [the offline prompt form](../../docs/prompt.html). The planner returns an ordered list. Mission 1 takes world coordinates, Mission 2 takes one color, and Mission 4 can take a room visit order. Room identification and delivery run together.

From `src/`, run `python main.py --llm-web`. The planner uses the team's `gpu-team14` SSH profile and the pinned server host key to reach Ollama on port 11446. The default model is `qwen3.5:4b`. The service and local model must already be available. Set `HAIC_PLANNER_URL` only for an existing loopback forward.
