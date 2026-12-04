# 공통 내비게이션 상세 안내

LLM 없이 매 시도마다 월드 좌표 `(x, y)`를 입력하여 미션 1을 실행한다. 도구가 새 시뮬레이터, 센서 지도, 내비게이션, 공식 미션 실행기와 referee를 함께 실행한다.

## 실행

저장소 최상위 폴더에서 conda를 비활성화한 빌드 터미널:

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --base-paths src/custom --packages-up-to haic_navigation
```

실행 터미널:

```bash
conda activate haic_WhereAmI
cd /home/aril/Desktop/WhereAmI
source install/setup.bash
export ROS_LOCALHOST_ONLY=1
python src/custom/practice/navigation/run_goal.py --goal 16 12
```

기본 실행에서는 MuJoCo와 **RViz 지도 화면**이 함께 열린다. 지도 화면은 센서로 만든 점유 지도, 빨간 LiDAR 스캔, 초록 계획 경로, 골반 위치의 좌표축을 표시하고 로봇 위치를 따라간다. 지도가 생성되는 초기 몇 초는 TF/지도 대기 표시가 나올 수 있다. 재계획한 경로도 화면에 갱신되며, 종료 시 지도 창도 함께 닫힌다.

시뮬레이터 창만 띄우려면 `--no-map`을 추가한다.

다음 시도에서는 좌표만 바꾼다:

```bash
python src/custom/practice/navigation/run_goal.py --goal 15 18
```

화면 없이 검사하려면 `--headless`를 추가한다. 이 옵션은 RViz와 시뮬레이터 창, RGB/Panda 렌더링을 끄고 LiDAR/IMU와 보행을 실행한다. GUI 모드에는 이를 생략한다.

```bash
python src/custom/practice/navigation/run_goal.py --goal 16 12 --headless
```

- 목표는 유한한 월드 좌표 `(x,y)`를 받으며 입력 영역 제한은 없다. 단위는 m이고 최종 yaw는 성공 조건에 포함하지 않는다. 공개된 대회 목표 선정 영역은 `14 ≤ x ≤ 17`, `1 ≤ y ≤ 20`이지만 연습 도구와 미션 코드가 이 범위로 입력을 제한하지 않는다. 지도 안에서 관측된 통행 가능한 경로가 있어야 이동할 수 있다.
- 각 명령은 새 시뮬레이터를 실행하므로 이전 시도를 종료한 뒤 실행한다. 종료는 Ctrl+C다. 기본 전체 제한은 360초이며 `--timeout 400`처럼 바꿀 수 있다.
- 도구는 입력 좌표로 임시 **연습용** 시나리오를 생성하고 공식 실행기에 전달한다. 기존 `scenarios/`나 `main_config.yaml`을 수정하지 않는다. 미션 코드는 시나리오 파일을 읽지 않고 연습용 공개 API로 목표를 받는다.
- 화면의 초록 영역을 활성화하려면 시뮬레이터 창에서 J를 누른다. 성공 여부는 종료 로그의 공식 `mission 1 PASS/FAIL`과 `src/results/run_*.json`에서 확인한다.
- 현재 연습은 제공 보행 정책을 사용한다. 룰북 최종 제출에는 팀이 학습한 정책과 학습 자료가 필요하며, 준비한 ONNX를 `custom/robot.yaml`의 `walking.policy`에 연결한다.

## 자동 지도와 초기화

기본 `custom/common/config/navigation.json`은 `online_mapping: true`, `allow_motion: true`다. 미션 1 수행에 필요한 노드가 기본 bringup에서 실행되며, 처음에 별도 지도 파일을 준비할 필요가 없다.

1. 정지 상태의 LiDAR/IMU로 센서 기울기와 상대 odometry를 초기화한다.
2. 룰북과 배포 README에 공개된 최초 골반 위치 `(16,11)`, yaw 0°에 센서 odometry의 첫 골반 TF를 정렬한다. 초기 센서 오프셋을 보존한다.
3. 센서로 점유 지도를 계속 작성한다. 관측되지 않은 셀과 장애물은 통과하지 않는다. 목표가 아직 관측되지 않았다면 목표 방향의 관측된 자유 공간까지 단계적으로 계획한다.
4. 레벨링한 실제 LiDAR 점군에서 바닥 높이를 추정하고 낮은 장애물을 검사한다. 반경·여유는 runtime의 `robot_radius_m`, `safety_margin_m` 설정을 쓴다. 이 값은 사용 모델에 맞게 조정한다.
5. 준비된 epoch와 map_id를 확인한 Mission1이 목표를 요청한다. 경로 추종 중 지도를 갱신하고 장애물·센서 소실·정체·시간 초과 시 정지한다.
6. 자체 목표 반경 0.20m 안에서 정지 상태를 확인한 뒤 결과를 반환한다. 공식 referee는 실제 골반 원점과 목표의 거리 0.5m 이내 여부를 판정한다.

**시작점 가정은 전체 시뮬레이터의 최초 시작과 공개 리스폰에만 적용한다.** 다른 위치에서 bringup만 재시작하면 올바른 초기 위치를 알 수 없으므로 이 모드를 사용하지 않는다. 공식 main.py는 시뮬레이터 시작 직후 bringup을 한 번 실행한다. 앞 미션이 끝난 위치를 미션 1 시작점으로 덮어쓰지 않는다.

공개 `/g1/respawned`는 정지와 새 odometry epoch를 유발한다. 새 epoch에서 공개된 리스폰 위치로 다시 정렬하고 같은 목표를 새 UUID로 재계획한다. 일반 추적 소실에는 시작점 재정렬을 적용하지 않는다. 미션의 재시도는 최대 2회이며 전체 누적 리스폰 판정·30초 페널티는 공식 실행기가 관리한다.

이 방식은 scan-to-scan LiDAR odometry 기반이며 loop closure나 전역 재위치 추정은 포함하지 않는다. 긴 이동과 대칭 복도에서는 드리프트나 추적 소실이 가능하다. 단일 목표의 PASS를 모든 목표의 보증으로 해석하지 않는다.

## 룰북과 대회 연동

미션·센서·주행 코드는 센서와 자체 생성한 TF/토픽만 사용한다. GT odometry, 시뮬레이터 내부 pose, 비공개 심판 상태, 시나리오 파일 읽기와 직접 리스폰 명령은 사용하지 않는다. 공식 referee가 결과를 판정할 때 실제 상태를 사용하는 것은 제공 실행기의 역할이다.

`Mission1`은 플래너가 넘긴 `self.params['goal']`을 우선 사용한다. 연습 모드에서만 `self.m1_goal`로 대체한다. 추후 팀 플래너의 반환 형식은 다음과 같다:

```python
(1, {"goal": [world_x, world_y]})
```

현재 요청 범위는 LLM 없는 좌표 입력 연습이다. `planner/planner.py`는 기존 템플릿을 유지한다. 룰북의 최종 대회 방식에는 팀 서버의 로컬 LLM과 팀이 학습한 humanoid action policy가 추가로 필요하다. 제공 ONNX로 하는 연습 결과를 팀 정책 학습 요구 충족으로 표시하지 않는다.

## 저장 지도 모드와 개발 단계

일반 실행에는 챕터 구분이 없다. 센서 전처리와 선택한 지도 백엔드, 내비게이션을 시작한다.
단계별 개발 실행은 [연습 안내](../practice/README.md)에만 둔다.

저장 지도를 이용하려면 runtime의 `online_mapping`을 false로 하고, 해당 지도와 검증한 `world_alignment.json`을 `custom/common/data/navigation/`에 준비한다. 이 모드에서는 종전 `footprint_verified`, `route_verified`, `ground_verified`, `allow_motion` 검증 설정을 적용한다. `auto_seed_on_start`도 이 모드의 시작 옵션이다.

지도는 연습 개발 단계 3에서 `/haic/save_map` (std_srvs/srv/Trigger)으로 저장한다. 보정 도구는 `custom/practice/navigation/calibrate_map.py`이며, `--data-dir`, `--landmarks`, `--confirm-landmarks`를 받는다. 랜드마크 JSON의 `map_points`, `world_points`는 같은 순서의 실제 고정 지점 `[x,y]` 목록이다. 최소 2쌍을 사용하고 서로 2m 이상 떨어진 지점을 식별한다. 보정은 해당 map_id에 묶이며 새 지도에는 다시 해야 한다. RViz `/initialpose`로 map 안의 현재 골반 위치를 수동 지정할 수 있다.

공통 실행 환경 변수는 `HAIC_NAV_DATA_DIR`, `HAIC_NAV_CONFIG`, `HAIC_NAV_SHOW_MAP`이며
launch 인자는 각각 `data_dir`, `runtime_file`, `show_map`이다. 공식 main.py를 직접 실행할 때도
지도 창이 기본으로 열리며 `HAIC_NAV_SHOW_MAP=false`로 끌 수 있다.

## 검사

```bash
# 저장소 최상위 폴더에서, ROS 없이 계산·프로토콜 검사
python3 src/custom/practice/checks/run_checks.py
```

실제 검증 범위와 결과는 [VALIDATION_M1.md](validation/navigation.md)를 참고한다. `custom/.gitignore`는 Python 캐시와 생성 지도·백업을 제외한다. 저장 지도 모드로 제출할 때 필요한 지도와 보정은 별도로 포함한다.


## 다른 미션에서 사용하는 공통 호출부

인자·반환값·상태·예외의 전체 계약은 [공통 API 참고](common_api.md)를 따른다.

미션 노드의 생성자에서 공통 클라이언트를 한 번 만든다. ROS 초기화와 콜백
실행은 기존 MissionRunner가 관리한다.

~~~python
from custom.common.navigation_client import NavigationClient

# __init__()
self.navigation = NavigationClient(self)

# run()
position = self.navigation.get_position()
room = self.navigation.get_room()
result = self.navigation.go_to(16.0, 12.0, timeout=180.0)
# 방향도 맞추려면 yaw=<world 기준 rad>를 추가한다.
state = self.navigation.get_navigation_state()
~~~

- 입력 좌표는 world 기준 m, 각도는 rad다. go_to는 run()에서 완료까지 기다린다.
  콜백 안에서 호출하면 센서·상태 수신을 막을 수 있으므로 run()에서 호출한다.
- 위치 결과는 x, y, yaw, frame, stamp_sim_sec, valid, reason, epoch, map_id를 담는다.
  유효하지 않은 좌표는 None이다. 정합 잔차를 실제 위치 오차로 해석하지 않는다.
- 이동 결과는 state, reason, goal_id, goal_world, goal_map, epoch, map_id와
  succeeded 속성을 제공한다. 실패·취소·시간 초과 후에도 다음 요청을 할 수 있다.
  cancel_navigation()은 다른 스레드나 콜백에서 현재 클라이언트의 요청을 취소한다.
- get_room()은 공개된 건물 구역과 추정 위치를 사용한다. 경계에서 기본 0.15m
  이내인 점은 unknown이며 이 여유는 추정기의 통계적 신뢰 구간을 뜻하지 않는다.
- 교실·보건실·식당의 의미는 인식 전 unknown이다. VLM의 관측 결과를
  set_room_semantics({'north_room': 'classroom', ...})로 등록한다.
  같은 runner 프로세스의 클라이언트들이 map_id와 odometry epoch에 묶인 관측을 공유한다.
  공개 리스폰 이벤트를 받으면 방 이름을 자동 초기화한다. 이벤트를 놓쳐도 새 epoch에서는
  이전 관측을 사용하지 않으며, 다시 관측한 방 이름을 등록해야 한다.
  같은 지도 세션에서 연습 배치를 바꿨다면 clear_room_semantics()로 초기화한다.
- 미션 사이에 bringup과 위치 추정 노드를 계속 유지한다. 주행 클라이언트가
  목적지를 바꿀 때 지도·odometry를 다시 초기화하지 않는다.

## 공개 좌표와 이름으로 목적지 지정

공개 기준점은 ROS에 의존하지 않는 단일 카탈로그에 정의한다.
미션 코드는 common.landmarks에서 읽으며, 기존 온라인 모드·저장 지도 모드·SLAM
모드는 같은 공개 시작 위치를 참조한다. source URL과 README blob SHA도 함께 기록했다.

~~~python
from custom.common.landmarks import LandmarkId, Region, RoomType, get_entrance, get_landmark

door = get_entrance(Region.NORTH_ROOM)
print(door.xy, door.frame)  # (18.0, 17.5), world

# Mission.run()에서 호출
result = self.navigation.go_to_entrance(Region.NORTH_ROOM, timeout=120.0)
result = self.navigation.go_to_landmark(LandmarkId.MIDDLE_ROOM_ENTRANCE, timeout=120.0)
~~~

| Region | 입구 world 좌표 (m) |
|---|---|
| NORTH_ROOM | (18, 17.5) |
| MIDDLE_ROOM | (18, 10.5) |
| SOUTH_ROOM | (18, 3.59) |
| CONE_ROOM | (15.5, 21.0) |
| CLIFF_COURSE | (13, 20.125) |
| SOCCER_FIELD | (13, 9.1) |

LandmarkId에는 시작 위치, 세 방의 중심·문, 콘 방 문과 세 콘 중심, 절벽 입구·출구,
축구장 문을 정의했다. 좌표와 딕셔너리는 불변이며 모두 world 기준이다.
문 좌표는 문 앞 접근 지점이나 연습용 미션 시작 지점과 다르다.
특히 남쪽 방 중심 y=3.5와 문 y=3.59를 구분한다.

Region은 고정된 공간 위치, RoomType은 CLASSROOM/MEDICAL/CAFETERIA라는 방 용도다.
방 용도와 위치의 연결은 VLM 관측으로 별도 관리한다. 따라서 classroom 같은 이름을
고정 입구로 조회하지 않는다. go_to_entrance는 go_to_landmark의 구역 간 경유 계획을 사용해
지정한 문 중앙까지 이동한다. 방 내부 목표를 지정하면 문 안쪽 접근점도 자동 경유한다.
정밀 문 중앙 정렬 제어는 이 상위 경유 계획과 별개다.
좌표가 존재한다는 이유만으로 미관측 공간을 통과시키지 않는다.

실행 시에도 좌표 숫자 대신 이름을 지정할 수 있다. --goal과 --landmark는 혼용하지 않는다.

~~~bash
python src/custom/practice/navigation/run_route.py --headless --landmark north_room_entrance
python src/custom/practice/navigation/run_route.py --headless --slam --landmark middle_room_entrance
~~~

practice/navigation/calibrate_map.py의 관측 파일은 world_points 대신 landmark_ids를 받을 수 있다.
map_points는 같은 순서로 실제 관측한 기준점의 지도 좌표여야 한다.

~~~python
pairs = {
    "landmark_ids": ["north_room_entrance", "middle_room_entrance"],
    "map_points": observed_door_centers_in_map,
}
~~~

둘 이상의 서로 다른 기준점, 간격·정합 오차 검사와 --confirm-landmarks 절차를 유지한다.
저장 지도 보정 결과에는 사용한 landmark_ids와 공개 README blob SHA가 남는다.
이 파일 입력은 저장 지도 보정용이다. 온라인 주행의 자동 문 관측 보정은 아래 기능을 사용한다.

공개 좌표 출처: [공식 GitHub README 좌표표](https://github.com/goodhsm2000/HAIC-Humanoid-AI-Challenge/blob/main/README.md).

## 문 관측을 이용한 실시간 위치 보정

기존 온라인 지도 모드와 slam_toolbox 모드 모두 door_landmark_correction=true가 기본이다.
실제로 관측한 문 개구부와 공개 기준점을 대응시켜 world 좌표의 위치·방향 오차를
점진적으로 보정한다. 문을 향해 새로 이동하거나 문 통과 동작을 수행하지는 않는다.

- 공개 layout의 문 폭·벽 방향·두께를 사용한다. 동쪽 세 방, 콘 방, 절벽 입구·출구,
  축구장 문을 지원하며 방 용도와 색 배치는 사용하지 않는다.
- LiDAR에 양쪽 벽이 충분히 관측되고 개구부 폭이 맞으며, 문 뒤의 유효 거리 관측도
  존재해야 한다. 센서 미관측 영역이나 지도상의 빈 공간만으로 문이라고 판단하지 않는다.
- 현재 추정으로부터 0.65m 안의 기준점에만 대응한다. 3개 연속 관측의 보정값이
  위치 0.06m·각도 0.03rad 안에서 일치해야 한다.
- 한 번의 보정은 위치 0.03m·각도 0.005rad 이하이고 0.5초 이상 간격으로 적용한다.
  문이 보이지 않거나 품질 검사를 통과하지 못하면 기존 위치 추정을 그대로 사용한다.
- 기본 모드는 odometry 앵커를, SLAM 모드는 map→slam_map 정합을 갱신한다.
  위치 TF와 점유 지도 원점을 함께 이동시켜 지도와 로봇 위치가 서로 어긋나지 않게 한다.
  SLAM 내부 포즈 그래프에 landmark factor를 추가하는 구현은 아니다.
- 리스폰/epoch 변경 때 관측 이력을 폐기한다. SLAM 새 세션 재시작 요구는 유지한다.

다음 명령은 동일 경로에서 보정만 켜고 끈다. --slam 유무로 지도 백엔드를 선택한다.

~~~bash
python src/custom/practice/navigation/run_route.py --headless --no-door-correction --goal 16 18 --goal 16 11
python src/custom/practice/navigation/run_route.py --headless --door-correction --goal 16 18 --goal 16 11
python src/custom/practice/navigation/run_route.py --headless --slam --no-door-correction --goal 16 18 --goal 16 11
python src/custom/practice/navigation/run_route.py --headless --slam --door-correction --goal 16 18 --goal 16 11
~~~

/haic/localization_status와 /haic/alignment_status의 door_landmarks 필드에
관측 수, 보정 수, 마지막 기준점 ID, 벽 정합 잔차와 마지막 적용량이 나온다.
원시 odometry는 덮어쓰지 않으며 관측이 없는 곳의 장거리 오차를 완전히 제거하지는 않는다.

## 온라인 SLAM 비교 실행

기존 온라인 지도 생성은 기본값으로 유지한다. `slam_toolbox`를 사용하려면 ROS Humble의
`ros-humble-slam-toolbox` 패키지를 설치하고 navigation 패키지를 다시 빌드한다.
저장 지도 파일은 필요하지 않다.

~~~bash
python src/custom/practice/navigation/run_route.py --headless --slam --goal 16 18 --goal 16 4 --goal 16 11
~~~

`--slam`은 해당 실행에만 임시 runtime을 만든다. 일반 main.py 실행에서도 적용하려면
`common/config/navigation.json`의 `online_mapping`과 `use_slam_toolbox`를 모두 true로 설정한다.
기존 `NavigationClient`와 world 좌표 목표는 동일하게 사용한다.

SLAM은 기존 LiDAR odometry를 이동 예측으로 사용하고, 별도 `slam_map`에서 스캔 정합과
지도 생성을 수행한다. 연결부는 공개된 시작 위치 (16, 11, 0)로 최초 좌표를 맞추고 문 관측으로 정합을 갱신하며,
`world → map → slam_map → odom → pelvis` 변환과 world 기준 /map을 제공한다.
SLAM과 기존 online_mapping은 동시에 실행하지 않는다. 레벨링된 LiDAR 프레임을 SLAM
기준으로 사용하므로, 골반과 LiDAR 사이 자세 변화는 기존 timestamped TF가 담당한다.
미관측 거리값은 NaN으로 전달해 정합과 지도에서 제외한다.

리셋된 odometry나 공개 리스폰을 감지하면 준비 상태를 해제한다. 이전 SLAM 그래프를
새 위치에 재사용하지 않으며, 현재 버전에서는 bringup을 재시작해 새 세션을 만들어야 한다.
보정량 자체가 실제 위치 정확도를 보장하지 않으므로 동일 경로의 실제 오차로 평가한다.

## 일시적인 TF·위치 추정 지연

주행 중 센서 시각의 TF나 위치 추정 준비 상태가 잠시 사라지면, 목표를 취소하지 않고
속도 0으로 대기한다. 같은 epoch와 map_id에서 신선한 odometry·localization·alignment·
navigation 상태가 돌아오면 같은 목표 UUID로 주행을 재개한다. 대기 시간은 도착 후
정지 확인 시간으로 계산하지 않으며 전체 목표 시간 제한에도 포함된다.

공통 NavigationClient의 `localization_recovery_timeout_sec` 기본값은 실제 경과 시간
2초다. 미션 노드의 ROS 파라미터이며 `common/config/navigation.json` 설정은 아니다. 연속으로 이
시간을 넘기면 목표를 취소하고 `TIMED_OUT`을 반환한다. 제어기는 별도로
`max_wall_age_sec`(기본 3초) 한도를 적용해 클라이언트가 사라져도 대기 상태를 끝낸다.

`/haic/navigation_hold`의 `{"id": 목표UUID, "hold": true/false}`로 해당 목표의
정지·재개를 전달한다. 상태의 `client_hold`는 이 대기를 표시하고 `ready`는 센서 준비
상태를 나타낸다. 다른 UUID의 대기 요청은 무시한다. 취소와 제어기 실패는 즉시 처리하며,
epoch·지도 변경은 단순 지연으로 취급하지 않는다. 공개 리스폰의 새 목표 재요청과
SLAM 새 세션 요구도 유지한다. 제어기 자체의 일시적인 pose TF 조회 실패 역시 정지 후
재시도하고 `max_wall_age_sec`를 넘기면 실패한다.

## 경로가 막혔을 때의 복구

이동 중 다음 경유점까지의 경로가 막히면 정지한 뒤 현재 위치에서 다시 계획한다.
직접 계획이 안 되거나 5초 안에 경로가 3번 무효가 되면, 지도에 관측된 벽 방향을
추정해 벽과 평행한 0.4~0.8m 임시 경로를 선택한다. 회전 정렬을 먼저 하고 이동하며,
지도 갱신 중에도 같은 임시 목표와 진행 방향을 유지한다. 원래 목적지까지의
안전한 전체 경로가 확보되면 정지 중에도 일반 주행으로 돌아간다. 관측이 부족해
경로나 벽을 확인하지 못한 경우에는 벽 회피 모드를 새로 시작하지 않고 지도 갱신을 기다린다.

실시간 장애물이 1초 이상 진행을 막으면 scan/cloud 관측을 임시 계획 지도에도
반영한다. 원본 지도는 변경하지 않는다. 미관측 공간, 기존 안전 반경과 실시간
충돌 검사는 그대로 적용한다. 벽 방향이나 안전한 이동 공간을 확인할 수 없으면
정지해 재시도하고, 무진행 제한에 도달하면 실패한다. 벽 평행 복구는 한 번에
45초 또는 누적 5m까지이며, 기존 전체 목표 시간 제한도 적용한다.

상태 reason은 재계획 중 REPLANNING, 벽 평행 이동 중 WALL_RECOVERY,
안전한 경로를 기다릴 때 WAIT_RECOVERY_PATH, 관측이 부족해 지도를 기다릴 때
WAIT_OBSERVED_PATH로 표시된다.
복구는 방 이름이나 문 좌표를 사용하지 않는다. 문 중앙 보정과 방 진입 절차는
이를 호출하는 상위 모듈에서 별도로 수행한다.

## 연속 목적지 연습

빌드와 환경 설정은 위와 같다. 다음 명령은 한 시뮬레이터와 같은 지도·odometry를
사용해 세 목적지를 차례로 요청한다.

~~~bash
python src/custom/practice/navigation/run_route.py --headless --goal 16 12 --goal 16 8 --goal 15 18
~~~

마지막 도착 방향까지 확인하려면 --final-yaw 0을 추가한다.
각 구간은 센서 기반 주행 결과와 위치·구역을 기록하며 공식 referee는 마지막
목적지를 판정한다. 중간 지점의 실제 위치를 공식 채점한 결과로 해석하지 않는다.
결과는 src/results/run_*.json의 route 데이터에 저장된다.


## 모듈별 탐색

공통 ROS 패키지의 `haic_navigation/` 내부 기준:

| 파일 | 담당 기능 |
|---|---|
| odometry_node.py, icp.py | 센서 스캔 사이 상대 이동 추정과 정합 계산 |
| online_mapping_node.py | 기본 온라인 지도 생성과 공개 시작점 기준 정렬 |
| mapping_base.py, mapping_core.py | 매핑 노드 공통 처리와 점유 지도·저장 형식 |
| manual_mapping_node.py | 수동 주행으로 저장할 지도 생성 |
| saved_map_localization_node.py | 저장 지도와 현재 스캔을 정합해 위치 추정 |
| map_alignment_node.py, map_alignment.py | 저장 지도와 world 사이의 보정·검증 |
| slam_bridge_node.py, slam_core.py | slam_toolbox 연결·좌표 변환·세션 검사 |
| door_localization.py, public_map.py | 문 관측 보정과 공개 기준점 원본 |
| navigation_node.py, planning.py | 목표 프로토콜·주행 제어와 경로·충돌 계산 |
| path_recovery.py, recovery.py | 벽 회피 복구와 공개 리스폰 처리 |
| configuration.py, bringup.py | 설정 검증·백엔드 선택과 공통 ROS 노드 연결 |
| geometry.py, ros_helpers.py, ground.py | 좌표 계산·메시지 변환·바닥 추정 |

공통 센서 패키지의 `haic_sensors/` 내부에서 `core.py`는 센서 계산,
`preprocess_node.py`는 실제 입출력, `runtime.py`는 ROS 노드 실행·안전 종료를 담당한다.


## Landmark 이동과 구역 간 경유

`NavigationClient.go_to_landmark()`는 공개 기준점의 소속 구역을 보고 경유점을 만든다.
`go_to(x, y)`는 기존처럼 좌표 하나로 직접 이동한다. `go_to_entrance()`도 landmark 경로를 사용한다.

- 같은 구역의 내부 landmark끼리는 바로 이동한다. 예를 들어 고깔 방의 왼쪽 고깔 앞에서
  오른쪽 고깔 앞으로 이동할 때 방 입구나 복도를 경유하지 않는다.
- 다른 구역이면 현재 방의 문 안쪽 → 문 바깥 → 복도 중앙선 → 목적지 문 바깥 →
  목적지 문 안쪽 → landmark 순서로 이동한다. 시작/목적지가 복도이면 해당 방 출입 단계를 생략한다. 이미 복도 중앙 부근이면
  작은 역방향 이동 없이 목적지 쪽 경유점으로 향하고, 벽 가까이 있으면 먼저 중앙으로 나온다.
- 문 안팎 접근점은 공개 문 좌표와 법선으로부터 0.85m 떨어진 보조점이다.
  복도 중앙선 x=15.5는 공개 복도 경계의 중간값이다. 모든 구간은 기존 지도·센서 기반
  경로 계획과 충돌 검사를 사용하므로 알려진 좌표가 있다고 벽을 뚫고 이동하지 않는다.
- 목적지가 입구 landmark이면 문 중앙까지 이동하고 종료하며 방 안으로 자동 진입하지 않는다.
  같은 방에서 자기 입구로 가면 방 안쪽에서 접근한다.
- 현재 방은 신선한 위치 추정으로 판단한다. 엄격한 방 경계에서는 알려진 문 개구부 밴드만
  보조 판정하며, 나머지 unknown 위치는 실패한다. 방 용도 이름은 무작위 배치이므로
  교실/의무실 이름으로 고정 방을 가정하지 않는다.
- 고깔 landmark의 `xy`는 공개된 물체 중심을 유지한다. `navigation_xy`는 로봇이 설 수 있도록
  방 입구 방향으로 0.85m 이동한 접근점이다. 나머지 기준점은 두 좌표가 같다.
  고깔 색은 이 고정 위치의 의미와 별도로 관측해야 한다.
- timeout은 구간마다 새로 주어지지 않고 전체 landmark 요청에서 공유한다. 실패한 구간 뒤에는
  다음 구간을 실행하지 않는다. 취소는 구간 사이에도 유지되고 전체 요청 동안 이동 소유권을 유지한다.
- 공개 리스폰이나 epoch/map 변경으로 경로의 출발 조건이 바뀌면 landmark 경로는 중단한다.
  이후 새 위치에서 다시 `go_to_landmark()`를 호출해야 한다. 좌표 `go_to()`의 기존 리스폰 복구는 유지한다.
- `NavigationResult.route`에 구간별 목표·UUID·결과·관측 위치·구역을 기록한다.
  `goal_world`는 실제 최종 이동 목표이며 고깔의 경우 `navigation_xy`다.

문 관측 보정과 경유 계획은 별개다. 문 정렬의 정밀 조작이나 절벽 코스 내부의 미션 행동을
대신하지 않으며, 관측된 안전 경로가 없으면 실패할 수 있다.
