# 공통 모듈 API 참고

미션 코드에서 사용하는 인터페이스다. 구현 기준은 `common/navigation_client.py`,
`common/landmarks.py`, `common/regions.py`다. 기본 방식과 SLAM에서 같은 API를 사용한다.

## 1. 생성과 호출 조건

```python
from custom.common.navigation_client import NavigationClient
from custom.common.landmarks import LandmarkId, Region, get_landmark, get_entrance

# 기존 Mission 클래스의 __init__에서 super().__init__() 이후 한 번 생성
self.navigation = NavigationClient(self)
```

`node`는 기존 MissionRunner가 실행하는 Mission 인스턴스여야 한다. 일반 rclpy.Node만으로는
필요한 콜백 그룹·TF·stop 인터페이스가 충분하지 않다. ROS 초기화·spin·shutdown은 실행기가 관리한다.
빌드 후 프로젝트 환경과 `install/setup.bash`를 불러온다. 공통 bringup은 미션 사이에도 유지한다.

이동 함수는 **완료까지 기다리는 동기 호출**이므로 `Mission.run()`에서 사용한다.
센서 구독 콜백에서 이동 함수를 호출하지 않는다. 상태 조회와 취소는 다른 콜백/스레드에서 가능하다.
동일 클라이언트의 이동 요청은 한 번에 하나만 허용하며, 전체 로봇에서도 주행 명령 주체를 하나로 관리한다.

입력·반환 위치는 **world 좌표, m**, yaw는 **world 기준 rad**다. map 좌표 변환은 내부에서 처리한다.

## 2. 이동 함수

```text
go_to(x, y, yaw=None, timeout=None) -> NavigationResult
go_to_landmark(landmark: LandmarkId | str, *, yaw=None, timeout=None) -> NavigationResult
go_to_entrance(region: Region | str, *, yaw=None, timeout=None) -> NavigationResult
```

| 함수 | 인자와 동작 |
|---|---|
| go_to | 유한한 숫자 x, y. 목적지 좌표로 지도 기반 이동. 방 입구 경유점을 자동 추가하지 않는다. |
| go_to_landmark | LandmarkId 또는 해당 문자열. 같은 구역 내부 목표는 직행하고 다른 구역은 문 안팎·복도 중앙을 자동 경유한다. |
| go_to_entrance | Region 또는 해당 문자열. 해당 구역의 공개 입구를 landmark 이동으로 요청한다. 도착점은 문 중앙이며 자동으로 방 안까지 들어가지 않는다. |

`yaw=None`이면 go_to는 최종 방향을 지정하지 않는다. landmark 이동은 카탈로그 yaw가 있으면
사용한다(예: spawn은 0), 없으면 방향을 지정하지 않는다. yaw를 주면 최종 목표에서만 적용한다.
`timeout`은 양의 유한한 초 단위 숫자이며 클라이언트의 실제 경과 시간 기준이다. None이면
Mission 노드 파라미터 mission_timeout_sec(기본 300초)를 사용한다. 준비 대기를 포함하고,
landmark의 모든 구간이 같은 마감 시간을 공유한다. 센서·정체·제어기 제한으로 먼저 실패할 수도 있다.

```python
result = self.navigation.go_to(16.0, 12.0, timeout=180.0)
result = self.navigation.go_to_landmark(LandmarkId.NORTH_ROOM_CENTER, timeout=360.0)
result = self.navigation.go_to_landmark('right_cone_center', timeout=180.0)
result = self.navigation.go_to_entrance(Region.SOUTH_ROOM, timeout=180.0)
```

위 호출은 독립적인 사용 예다. 실제 미션에서는 필요한 호출을 선택하고 매번 succeeded를 확인한다.
입구에 도착한 상태는 방 내부 도착과 다르다. 방 내부까지 가려면 방 중심 등 내부 landmark를 지정한다.
고깔 center landmark는 물체 중심이므로 로봇의 최종 이동점은 navigation_xy 접근점이다(아래 참조).

### NavigationResult

| 필드 | 의미 |
|---|---|
| succeeded: bool | state == 'SUCCEEDED'인지 확인하는 속성 |
| state: str | SUCCEEDED / FAILED / TIMED_OUT / CANCELED |
| reason: str | 성공·실패 설명. 구간 실패는 구간명이 포함될 수 있음 |
| goal_world: tuple[float, float] | 요청의 최종 실제 이동 목표. 고깔은 중심이 아닌 접근점 |
| goal_map: tuple 또는 None | 변환된 최종 목표. 준비 실패·중간 경유점 실패 등에는 None일 수 있음 |
| goal_id: str 또는 None | 마지막으로 실행한 하위 목표 UUID. 전체 landmark 경로의 별도 ID는 아님 |
| epoch, map_id: str 또는 None | 위치 추정 세션·지도 식별자 |
| route: tuple[dict, ...] | landmark 요청에서 완료/실패한 하위 구간 기록. 좌표 go_to는 빈 tuple |

route 항목의 필드는 stage, goal_world, goal_id, state, reason, region, position,
expected_region이다. region/position은 해당 구간 후 센서 추정값이며 실제 정답 위치가 아니다.

```python
if not result.succeeded:
    self.log(f'{result.state}: {result.reason}')
    # 이 미션에서 실패를 반환하거나 호출 측 복구 정책 적용
```

입력 오류는 ValueError, 같은 클라이언트의 동시 이동 요청은 RuntimeError를 발생시킨다.
실행 중의 정상적인 주행 실패·시간 초과·취소는 NavigationResult로 반환한다.
landmark 이동은 리스폰·epoch/map 변경 시 기존 경로를 중단하므로 새 상태에서 다시 요청해야 한다.
좌표 go_to는 기존 공개 리스폰 재시도 절차를 유지한다. SLAM 세션 재시작 제한은 별도로 적용된다.

## 3. 위치와 방 조회

```text
get_position() -> PositionEstimate
get_room(boundary_margin_m=0.15) -> RoomEstimate
```

두 함수는 현재 수신 상태를 조회하며 주행을 시작하지 않는다. 초기화·TF 대기 중에는 무효 결과가
반환될 수 있다. get_position은 준비 완료까지 기다리는 함수가 아니다.

| PositionEstimate 필드 | 의미 |
|---|---|
| valid: bool | 위치·TF의 최신성과 지도/세션 일관성 검사 통과 여부. 실제 오차 보증은 아님 |
| x, y, yaw | world 기준 추정값. valid=False이면 None |
| frame | 'world' |
| stamp_sim_sec | 위치 TF의 시뮬레이션 시각. 무효이면 None |
| reason | LOCALIZED 또는 사용할 수 없는 이유 |
| epoch, map_id | 세션·지도 식별자. 무효일 때도 남아 있을 수 있음 |

```python
position = self.navigation.get_position()
if position.valid:
    self.log(f'world position: {position.x}, {position.y}, {position.yaw}')
```

| RoomEstimate 필드 | 의미 |
|---|---|
| region: str | 고정된 공간 구역. 예: north_room, corridor, cone_room |
| semantic: str | 등록된 방 용도. classroom / medical / cafeteria / unknown |
| valid: bool | 유효한 위치로 구역을 판별했는지. semantic이 알려졌다는 뜻은 아님 |
| reason: str | 위치 무효 또는 경계/영역 밖 등의 사유 |

region 문자열 목록: north_room, middle_room, south_room, corridor, cone_room,
cliff_course, soccer_field, unknown. 방 경계에서 기본 0.15m 이내이면 unknown으로 남긴다.
이 여유는 기하학적인 경계 처리이며 추정 오차의 통계적 신뢰 범위가 아니다.
`get_room()`의 strict 경계 판정과 landmark 이동의 문 개구부 보조 판정은 구분된다.

```python
room = self.navigation.get_room()
if room.valid and room.region == Region.CONE_ROOM.value:
    self.log('고깔 방 안으로 추정됨')
# room.valid=True여도 room.semantic은 unknown일 수 있음
```

## 4. 상태 조회와 취소

```text
get_navigation_state() -> dict
cancel_navigation() -> None
```

get_navigation_state는 상태 스냅샷을 반환한다. 주요 키는 state, reason, ready, health,
id, epoch, map_id, client_hold, fresh, requested_id다. 수신 전에는 일부 키가 없을 수 있으므로 get을 쓴다.

- state: 하위 제어기의 IDLE / ACTIVE / SUCCEEDED / FAILED / CANCELED 등.
- fresh: 상태 메시지를 최근 3초 안에 수신했는지. 센서 준비 완료나 위치 정확도를 뜻하지 않는다.
- ready, health: 현재 센서·지도 등의 준비 상태와 사유. client_hold: 일시 정지 대기 여부.
- requested_id: 현재 실행 중인 하위 목표 UUID. 구간 사이에는 None일 수 있다.
- client_state, client_reason: 완료된 최근 클라이언트 결과가 있을 때 추가된다.
- goal_xy, pose_xy, distance_m 등이 있으면 하위 제어기의 map 좌표 기준 값이다.

```python
state = self.navigation.get_navigation_state()
if state.get('fresh'):
    self.log(str(state.get('reason')))
# 다른 콜백/스레드에서 현재 클라이언트의 전체 이동 요청 취소
self.navigation.cancel_navigation()
```

취소는 landmark 구간 사이에도 유지된다. 호출 후 이동 함수가 CANCELED 결과로 돌아오도록 한다.
취소 요청 전송에 짧은 대기(기본 최대 약 0.15초)가 있을 수 있다. Mission.stop()만 호출하는 것은
현재 주행 요청의 취소를 대체하지 않는다. 상태의 과거 SUCCEEDED만 보고 새 요청 성공으로 판단하지 말고
해당 이동 함수가 반환한 result.succeeded를 사용한다.

## 5. 공개 기준점 조회

```python
from custom.common.landmarks import LandmarkId, Region, get_landmark, get_entrance
```

```text
get_landmark(landmark: LandmarkId | str) -> WorldLandmark
get_entrance(region: Region | str) -> WorldLandmark
```

조회만 수행하며 로봇을 움직이지 않는다. 잘못된 ID·입구가 없는 구역은 ValueError다.
WorldLandmark는 id, x, y, region, yaw, approach_offset 및 xy, navigation_xy, frame 속성을 제공한다.
region은 Region enum, frame은 world다. enum이나 해당 문자열 값을 사용할 수 있다.

```python
point = get_landmark(LandmarkId.LEFT_CONE_CENTER)
assert point.xy == (14.0, 24.8)              # 공개된 물체 중심, 보존된 원본 좌표
assert point.navigation_xy == (14.0, 23.95)  # 로봇이 실제로 설 접근점
assert point.region == Region.CONE_ROOM

door = get_entrance('north_room')
assert door.xy == (18.0, 17.5)               # 문 중앙
```

| 구역 | LandmarkId 이름 |
|---|---|
| 복도 | SPAWN |
| 북쪽 방 | NORTH_ROOM_CENTER, NORTH_ROOM_ENTRANCE |
| 중간 방 | MIDDLE_ROOM_CENTER, MIDDLE_ROOM_ENTRANCE |
| 남쪽 방 | SOUTH_ROOM_CENTER, SOUTH_ROOM_ENTRANCE |
| 고깔 방 | CONE_ROOM_ENTRANCE, LEFT_CONE_CENTER, MIDDLE_CONE_CENTER, RIGHT_CONE_CENTER |
| 절벽 코스 | CLIFF_ENTRANCE, CLIFF_EXIT |
| 축구장 | SOCCER_FIELD_ENTRANCE |

문자열 ID는 enum 값인 소문자를 사용한다. 예: 'north_room_center', 'left_cone_center'.
Region은 고정 구역이며 RoomType은 방 용도다. 'classroom'을 get_entrance에 전달해서
고정된 입구로 해석하지 않는다. 전체 공개 좌표와 출처는 공통 카탈로그에 있다.

## 6. 외부에서 관측한 방 용도 등록

```text
set_room_semantics(labels: dict[str, str]) -> None
clear_room_semantics() -> None
```

기존 관측 결과를 공통 모듈에 전달하는 연결 인터페이스다. 이 함수가 인식을 수행하지는 않는다.

```python
self.navigation.set_room_semantics({'north_room': 'classroom', 'middle_room': 'medical'})
self.navigation.clear_room_semantics()
```

키는 north_room / middle_room / south_room, 값은 classroom / medical / cafeteria다.
부분 등록이 가능하지만 같은 용도를 둘 이상의 방에 중복 배정할 수 없다. 빈 dict·잘못된 값은
ValueError, 현재 위치가 유효하지 않으면 RuntimeError다. 같은 프로세스의 기본 클라이언트끼리
현재 map_id·epoch 범위에서 공유한다. 다른 프로세스 사이의 자동 공유 기능은 아니다.
리스폰 또는 새 epoch에서 이전 용도를 사용하지 않는다. 같은 세션의 배치를 바꿨다면 명시적으로 초기화한다.

## 7. 경유 계획만 조회하기

```python
from custom.common.landmark_routes import plan_landmark_route
waypoints = plan_landmark_route((20.5, 10.5), LandmarkId.NORTH_ROOM_CENTER)
```

RouteWaypoint(stage, xy, expected_region)의 tuple을 반환하며 로봇을 움직이지 않는다.
공개 구조로 상위 경유점만 계산하고 지도·충돌·도착 가능성은 검사하지 않는다. 현재 구역을
판정하지 못하면 ValueError다. 실제 주행은 go_to_landmark를 사용한다. clearance 기본값은
0.85m이며 이 조회 함수에 다른 값을 주더라도 NavigationClient의 기본 실행값을 바꾸지는 않는다.

## 소스와 상세 설명

- [공통 클라이언트](../common/navigation_client.py)
- [공개 좌표 인터페이스](../common/landmarks.py)
- [구역·방 용도](../common/regions.py)
- [경유점 계획](../common/landmark_routes.py)
- [공통 내비게이션 상세 안내](navigation.md)
