# 연습과 진단

모든 명령은 저장소 루트에서 프로젝트 실행 환경을 활성화하고 `source install/setup.bash` 후 실행한다.
`--headless`는 창과 카메라 렌더링을 끄지만, 실제 시뮬레이션 주행은 GPU를 사용할 수 있다.

## 목표 주행

```bash
python src/custom/practice/navigation/run_goal.py --goal 16 12 --headless
python src/custom/practice/navigation/run_route.py --goal 16 18 --goal 16 11 --headless
python src/custom/practice/navigation/run_route.py --slam --landmark north_room_entrance --headless
```

`run_goal.py`는 공식 Mission1을 실행한다. `run_route.py`는 공통 이동 API로 여러 목표를
연속 실행하며 최종 목표를 공식 referee로 평가한다. 중간 지점은 센서 추정치만 기록한다.
`--no-door-correction`으로 문 관측 보정을 끌 수 있다. 단일 목표 도구의 `--no-map`은
시뮬레이터 창을 유지하면서 지도 창만 끈다. `--timeout`은 단일 목표 도구에서는 전체 실행,
연속 도구에서는 각 구간의 제한이다. 임시 시나리오·화면 설정·종료 처리는 `navigation/session.py`를 공유한다.

## CPU 검사

```bash
python src/custom/practice/checks/run_checks.py
```

ROS 노드·시뮬레이터·모터를 시작하지 않는다. 패키지와 공통 API, 미션별·연습용 테스트를 모두 실행한다.

## 센서 진단과 단계별 개발

상태 확인 도구는 시뮬레이터/센서가 별도로 실행 중일 때 사용한다.
개발 launch는 시뮬레이터만 실행된 환경에서 공통 센서·개발 노드를 직접 시작한다:

```bash
python src/custom/practice/diagnostics/check_sensors.py --ros-args --params-file src/custom/practice/diagnostics/sensors.yaml
ros2 launch src/custom/practice/launch/development.launch.py stage:=2 show_map:=false
```

개발 launch는 센서 노드도 시작하므로 이미 일반 bringup이 실행 중일 때 함께 띄우지 않는다.
단계 1은 센서, 2는 odometry, 3은 수동 지도 작성, 4는 위치 추정·지도,
5~6은 주행까지 실행한다. 숫자 단계는 이전 개발 작업 재현을 위해 연습용으로만 보존했다.
기본 `diagnostics:=true`이며 끌 수 있다. 일반 bringup에서는 진단 노드를 시작하지 않는다.
저장 지도 모드는 `online_mapping=false`인 runtime 파일과 검증한 지도·정합 파일을 준비한다.
공식 main.py가 띄우는 bringup과 개발 launch를 동시에 사용하지 않는다.

## 저장 지도 수동 보정

```bash
python src/custom/practice/navigation/calibrate_map.py --data-dir src/custom/common/data/navigation --landmarks identified_landmarks.json --confirm-landmarks
```

실제 식별한 고정 기준점 입력만 사용한다. 저장 지도 모드와 초기 위치 가정 등 세부 조건은
[공통 내비게이션 안내](../docs/navigation.md)를 따른다. 이 도구는 실시간 문 관측 보정과 별개다.


## 이전 미션 종료 후 이동 연습

```bash
python src/custom/practice/navigation/run_route.py --headless --timeout 360 --landmark middle_room_center --landmark north_room_center --landmark spawn
python src/custom/practice/navigation/run_route.py --headless --timeout 360 --landmark left_cone_center --landmark right_cone_center
python src/custom/practice/navigation/run_route.py --headless --slam --timeout 360 --landmark left_cone_center --landmark right_cone_center
```

같은 시뮬레이터의 위치·지도·odometry를 유지한다. 앞 landmark에 도착한 상태를 이전 미션의
종료 지점으로 삼아 다음 이동을 요청한다. 방별 미션 행동 자체는 실행하지 않는 이동 검증이다.
landmark마다 출입 경유점을 자동 구성하고 결과의 navigation.route에 기록한다.
고깔 중심은 물체 기준 좌표이므로 실제 목표는 방 안쪽 접근점 navigation_xy를 사용한다.
공식 Mission1 referee는 마지막 접근점을 목표로 평가한다. 중간 지점은 센서 추정 기반이다.
