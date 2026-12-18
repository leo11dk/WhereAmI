# Mission 6 킥·탭 학습 자료

배포 모델은 [kick_stable_v2](../models/kick_stable_v2)와 [sync60](../models/sync60)이다. 각 학습 기록에 원본 모션, 학습용 모션, 학습 체크포인트, 배포 ONNX의 SHA-256을 담았다. 체크포인트 해시는 보관된 파일과 대조했다.

## 킥 kick_stable_v2

- OpenDriveLab RoboNaldo의 오른발 킥 [right_kick.npz](https://github.com/OpenDriveLab/RoboNaldo/blob/9377c4f2bd55f11728e0c06df679796ee7bf4a4c/motions/right_kick.npz)를 원본으로 썼다. [원본 라이선스](kick_stable_v2/original/LICENCE)
- [학습 모션](kick_stable_v2/training_sequence_50hz.npz)은 원본을 대회 G1에 맞춰 0.8배속으로 보정하고, 정지 전환과 5초 서 있기를 포함한 동작을 3회 연결한 67.44초 시퀀스다.
- [학습 코드](kick_stable_v2/code)는 해당 실행 당시의 스냅샷이다. 모든 파일을 실행 기록의 해시와 대조했다. 128개 환경에서 PPO 60,000회로 학습했다. [학습 기록](kick_stable_v2/training_record.json)

## 탭 sync60

- Jipeng Kong, Xinzhe Liu, Yuhang Lin, Jinrui Han, Sören Schwertfeger, Chenjia Bai, Xuelong Li의 TeleHuman/HumanoidSoccer PAiD 모션 [soccer-standard-005_right.npz](https://github.com/TeleHuman/HumanoidSoccer/tree/main/motions/soccer-standard)를 원본으로 썼다. 이 폴더의 원본 NPZ는 바이트 변경 없이 복사했다. [출처 및 라이선스](https://github.com/TeleHuman/HumanoidSoccer#license) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
- 원본 오른발 동작, 회수 구간, 상체 기울기를 보정했다. [배포용 reference_50hz.npz](../models/sync60/reference_50hz.npz)는 선택된 PPO 학습에 사용된 50Hz 모션과 바이트 단위로 일치한다.
- 체크포인트 3,000회차에서 직접 읽은 학습 설정과 초기 자세 샘플 128개를 [학습 기록](sync60/training_record.json)에 담았다. 공을 60cm 전진시키는 학습 설정이다.
- [학습 코드](sync60/code)는 현재 로컬 사본이며 체크포인트 생성 이후 변경을 포함한다. 해당 회차의 코드 스냅샷은 확인하지 못했다. 공통 안정성 학습 모듈은 [킥의 코드 스냅샷](kick_stable_v2/code/stable_task.py)에 있다.
