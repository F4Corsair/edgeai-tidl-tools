# edgeai-tidl-tools 포크: TDA4VM 모델 양자화 작업

TI의 [edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools)를 포크해, 사용자가 전달하는 모델을 TIDL로 양자화·컴파일하는 저장소다. 기준 버전은 태그 `11_02_04_00`, 대상 SoC는 **J721E(TDA4VM)**. 보드는 BeagleBone AI-64이며 RTOS SDK 11.02.00.06을 쓴다.

사용자와의 대화와 보고서는 한국어로, 커밋 메시지는 영어로 쓴다.

## Git 규칙

- **push는 `origin`(F4Corsair 포크)에만 한다.** `upstream`(TexasInstruments)은 fetch 전용이며 push URL을 막아 두었다. 되돌리지 않는다.
- **TI 원본 저장소에 PR을 만들지 않는다.** GitHub은 포크에서 PR을 만들 때 기본 대상을 TI 원본으로 잡는다. PR이 필요하면 사용자에게 먼저 확인하고, base 저장소를 `F4Corsair/edgeai-tidl-tools`로 명시한다.
- `archive/*` 브랜치는 보존용이다. 커밋, 강제 push, 삭제를 하지 않는다.
- `git add -A` 대신 파일을 지정해 스테이징한다. 모델(GitHub 100MB 제한 초과), 데이터셋, 산출물은 커밋하지 않는다.

| 브랜치 | 용도 |
|---|---|
| `dev/11_02_04_00` | 현재 작업 브랜치. 태그 `11_02_04_00`에서 새로 시작 |
| `archive/dev/11_02_04_00` | 이전 작업 보존 (`adfe58e`) |
| `dev/11_02_13_00`, `dev/11_01_07_00` | 다른 TIDL 버전 작업 |

## 구성

| 경로 | git | 내용 |
|---|---|---|
| `runtimes/examples/python/basic_example/` | O | 컴파일·추론 진입점 `basic_example.py` |
| `.../basic_example/custom_config.yaml` | O | **이 포크의 모델 설정.** TI 원본 `config.yaml`은 수정하지 않는다 |
| `runtimes/examples/python/utils/` | O | 전처리·후처리 (BGR 변환, `yolo`·`yolox_raw` 후처리, NCHW 분할 출력은 포크에서 추가) |
| `osrt-model-tools/` | O | ONNX 최적화·수정 도구 |
| `docs/` | O | TI 문서. `quantization.md`, `model_compilation.md`, `od_meta_arch.md`, `operators.md`, `debugging.md` |
| `reports/` | O | 작업 보고서. 작성 규칙은 `reports/README.md` (`docs/reports/`는 TI의 연산자 시험표로 별개) |
| `models/<모델>/` | X | 입력 모델(ONNX, prototxt, labels) |
| `dataset/calibration/` | X | 보정용 COCO 이미지 148장 |
| `dataset/validation/` | X | `stopline`, `traffic_light` 검증 표본. `evaluate_dilemma_zone.py`로 평가한다. 보정에 쓰지 않는다 |
| `runtimes/examples/model-artifacts/<모델>/artifacts/` | X | 컴파일 결과 |
| `tools/` | X | TIDL tools (J721E) |
| `archive/11_02_04_00/` | X | 이전 작업의 모델·산출물·출력 스냅샷. 수정 금지 |

## 실행 환경

컨테이너 `tidl-tools`에서 실행한다. 저장소가 `/home/root`에 마운트되어 있다. Python 3.10, onnxruntime 1.15.0.

```bash
docker exec -it tidl-tools bash
source /home/root/scripts/setup/setup_env.sh J721E
cd /home/root/runtimes/examples/python/basic_example
python3 basic_example.py --config custom_config.yaml --infer --disable_tidl_offload --models <모델>  # float 기준
python3 basic_example.py --config custom_config.yaml --compile --models <모델> --verbose            # 양자화
python3 basic_example.py --config custom_config.yaml --infer --models <모델> --verbose              # x86 에뮬레이션
```

- `labels` 경로는 설정 파일이 아니라 현재 디렉터리 기준이므로 위 디렉터리에서 실행한다.
- 컨테이너가 만든 파일은 호스트에서 root 소유가 된다.
- x86 에뮬레이션의 처리 시간은 보드 성능이 아니다.

## 컴파일 실행 주체

**3분 이상 걸리는 모델 컴파일은 사용자가 직접 실행한다.** Claude는 실행하지 않고 명령어 안내만 제공한다. 토큰 낭비를 막기 위한 규칙이다.

- 예상 시간을 모르면 3분 이상으로 본다. 참고: yolo_s를 보정 이미지 3장, 반복 5회로 컴파일하는 데 약 2분 10초가 걸렸다. 보정 이미지 수, 반복 횟수, 모델 크기가 늘면 더 오래 걸리며, 이전 작업에서는 수십 분이 걸렸다.
- Claude가 직접 실행한 컴파일이 3분을 넘기면 중지하고 사용자에게 넘긴다.
- 사용자가 실행하는 동안 로그를 반복 확인하거나 대기하지 않는다. 완료했다는 말을 들은 뒤 로그의 필요한 부분만 읽는다.

안내에는 다음을 포함한다.

1. 실행 전 준비: 바뀐 설정과 이유, 덮어써질 ONNX와 산출물의 백업 명령
2. 복사해 바로 실행할 수 있는 명령어. 로그를 파일로 남긴다.
3. 성공 판단 기준: 로그의 `Subgraph Compiled Successfully`, `artifacts/`의 `subgraph_*_tidl_net.bin`과 `subgraph_*_tidl_io_1.bin`
4. 완료 후 Claude에게 알려줄 내용과 다음 단계

호스트에서 실행하는 기본 형식:

```bash
docker exec tidl-tools bash -c 'source /home/root/scripts/setup/setup_env.sh J721E && cd /home/root/runtimes/examples/python/basic_example && mkdir -p outputs && set -o pipefail && time python3 basic_example.py --config custom_config.yaml --compile --models <모델> --verbose 2>&1 | tee outputs/compile_<모델>.log'
```

## 주의할 동작

- **`--compile`은 원본 ONNX를 덮어쓴다.** shape inference 결과를 같은 경로에 저장한다.
- **`--compile`은 `model-artifacts/<모델>/artifacts/`를 모두 지우고 시작한다.** 비교가 필요한 결과는 먼저 복사하거나 설정을 다른 모델 키로 나눈다.
- 전처리는 이미지를 RGB로 읽는다. BGR 모델은 `pre_process_info`에 `reverse_channels: true`를 넣는다. 빠뜨려도 오류가 나지 않고 잘못된 입력으로 양자화된다.
- `stopline` 출력의 아래 8줄(408~415행)은 패딩이며 값이 무의미하다. 정지선으로 잘못 나오므로 반드시 버린다. `basic_example.py`의 결과 이미지에는 남아 있다.
- 박스 계산 전의 출력을 내는 YOLOX는 `framework: "yolox_raw"`를 쓰고, `meta_arch_type`과 prototxt를 넣지 않는다.
- `11_02_04_00`에서는 보정 이미지가 많으면 정확도가 무너질 수 있다(TIDL-12412). `stopline`, `traffic_light`는 32장을 유지한다.

## 새 모델 양자화 절차

1. `models/<모델>/`에 파일을 두고 원본 ONNX의 `sha256sum`을 보고서에 기록한다.
2. 입출력 shape, 전처리(크기, 색상 순서, mean/scale), 후처리, 검출 모델이면 meta architecture를 확인한다. 알 수 없는 값은 추측하지 말고 사용자에게 묻는다.
3. ONNX를 `models/<모델>/work/`에 복사하고, 이 사본을 쓰도록 `custom_config.yaml`에 항목을 추가한다. 보정 이미지는 모델의 실제 입력 도메인과 맞아야 한다. COCO 이미지가 모든 모델에 맞지는 않는다.
4. float 추론으로 전처리·후처리를 먼저 검증한다.
5. 8-bit로 컴파일하고(위의 실행 주체 규칙 적용) float 결과와 비교한다. 미지원 연산자와 subgraph 수도 확인한다.
6. 정확도가 부족하면 보정 이미지 50장 이상 (위의 TIDL-12412 주의) → 일부 레이어 16-bit(`output_feature_16bit_names_list`) → 전체 16-bit 순으로 시도한다.
7. 설정, 결과, 한계를 `reports/`에 남긴다.

J721E는 비대칭 양자화를 지원하지 않는다(`quantization_scale_type: 4` 사용 불가).
