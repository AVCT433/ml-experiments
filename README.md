# ml-experiments

논문을 읽고 재현해 본 실험 기록. 코드는 AI(Claude)의 도움을 받아 썼고, 질문과 예상, 실행, 결과 확인과 해석은 내가 했다. 실험 하나에 폴더 하나, 폴더마다 보고서(README), 코드, 그래프가 있다.

| # | 실험 | 질문 | 결과 한 줄 |
|---|---|---|---|
| 01 | [LoRA 논문 재현](01-lora-reproduction/) | 파라미터 0.24%만 학습해도 전체 학습과 비슷한가? (RoBERTa-base, SST-2) | LoRA 20에폭 94.50%, 전체 학습 2에폭 94.61% |
| 02 | [LoRA 붙이는 위치 비교](02-lora-placement/) | query·value 말고 다른 선형층에도 붙이면 정확도가 달라지나? (RoBERTa-base, SST-2) | 20에폭 마지막 정확도 평균 94.04~94.57% (5설정, 시드 3개씩) |
| 03 | [학습 사진 줄이기](03-pcb-detection/) | 학습 사진을 900장에서 270장, 90장으로 줄이면 처음 보는 기판에서 불량을 얼마나 더 놓칠까? (YOLOv8s, DeepPCB) | recall 96.8% → 95.6% → 90.4%, 둘 다 기준상 나빠짐 (시드 3개씩). short를 가장 많이 놓침 |
| 04 | [정상 기판 사진 함께 넣기](04-pcb-template/) | 정상 기판 사진을 입력에 함께 넣으면 recall과 precision이 높아질까? (YOLOv8s, DeepPCB) | recall 900장 94.2% → 98.4%, 90장 90.2% → 96.3% (시드 3개씩, 기준상 높아짐). precision 900장 96.1% → 97.9%, 90장 91.3% → 96.5%. 판정에 쓴 배경 FP(불량이 없는 곳을 짚은 것) 수는 90장만 기준상 크게 줄어듦 (116.7개 → 31.7개) |
| 05 | [색 변형 켜기, 한 채널 비우기](05-pcb-color-blank/) | 색 변형을 모두 켜도 정상 사진이 도움이 될까? 검사할 사진이 두 번 들어가는 대신 한 채널을 0으로 비워도 될까? (YOLOv8s, DeepPCB) | 색 변형을 켜고 정상 사진을 넣으면 recall 96.8% → 99.0%, precision 94.3% → 98.4% (시드 3개씩, 기준상 도움이 됨). 04와 견주면 색 변형을 켠 것(recall 98.4% → 99.0%)도, 한 채널을 비운 것(98.7%)도 기준상 차이를 가릴 수 없음. 보충 실험: 정상 사진 없이 색 변형을 끄면 상자가 작아지던 까닭은 밝기 변형 (밝기만 켜자 정답의 77.8% → 92.8%) |
| 06 | [정상 사진만으로 불량 찾기](06-visa-anomaly/) | 불량 사진 없이 정상 사진만으로 기판 불량을 찾을 수 있나? PatchCore와 PaDiM 중 어느 쪽이 나을까? (WideResNet50-2, VisA 기판 4종) | recall 99%에서 FPR(낮을수록 좋다) PatchCore 39.7%, PaDiM 60.7%. AUPRO 84.8, 79.6 (시드 3개씩, 둘 다 기준상 PatchCore가 나음). 잘못 부른 정상의 절반 이상은 기판 밖 바닥을 짚음 |
| 07 | [실제 공장 기판에 공개 모델 돌려 보기](07-dspcbsd/) | 실제 공장 데이터에 좋은 공개 모델을 그대로 돌리면 얼마나 잘 찾고, 무엇을 놓칠까? (RF-DETR Large와 YOLOv8s, DsPCBSD+) | mAP50 87.1과 81.0으로 RF-DETR이 높음 (시드 2개씩 같은 방향, 판정 기준은 미리 정하지 않음). 구리 위의 이물과 긁힘을 가장 많이 놓침 (RF-DETR의 recall 68.3%, 71.1%). 라벨이 빠지거나 기준이 일정하지 않아 보이는 곳도 찾음 |

새 실험의 보고서는 [보고서 템플릿](REPORT_TEMPLATE.md)을 복사해서 쓴다.

## 폴더 구조

```
01-lora-reproduction/
  README.md          실험 보고서
  lora_sst2.py       Colab 코드
  plot_accuracy.py   그래프 그리는 코드
  accuracy.png       에폭별 검증 정확도
02-lora-placement/
  README.md          실험 보고서
  lora_placement_colab.py   Colab 코드 (학습 + 기록, 구글 드라이브에 저장)
  lora_placement_kaggle.py  Kaggle 코드 (학습 부분은 Colab과 같음, /kaggle/working 에 저장)
  plot_results.py           기록으로 그래프 그리는 코드 (Colab, Kaggle 둘 다)
  figures/                  그래프 5장과 에폭별 정확도 표(epoch_table.csv)
03-pcb-detection/
  README.md               실험 보고서
  pcb_yolo_kaggle.ipynb   Kaggle에 올려 돌리는 노트북
  pcb_yolo_kaggle.py      노트북과 같은 코드
  analyze_types.py        종류별 recall과 혼동표를 만드는 코드
  plot_results.py         표의 숫자를 찍고 그림 1을 그리는 코드
  analyze_errors.py       틀린 것을 원인별로 세고 그림 2~4를 그리는 코드
  draw_examples.py        기판 사진이 들어간 그림 0, 5~10을 만드는 코드
  logs/                   실행 9번의 결과, 사진별 예측 상자, 사진을 나눈 목록, 분석 표
  figures/                그림 12장
04-pcb-template/
  README.md                   실험 보고서
  pcb_template_kaggle.ipynb   Kaggle에 올려 돌리는 노트북
  pcb_template_kaggle.py      노트북과 같은 코드
  analyze_template.py         틀린 것을 다시 세고 그림 0-3과 1~11을 그리는 코드
  logs/                       실행 12번의 결과, 사진별 예측 상자, 사진을 나눈 목록, 분석 표
  figures/                    그림 19장
05-pcb-color-blank/
  README.md                      실험 보고서
  pcb_color_blank_kaggle.ipynb   Kaggle에 올려 돌리는 노트북
  pcb_color_blank_kaggle.py      노트북과 같은 코드
  analyze_color_blank.py         틀린 것을 다시 세고 그림 1~4, 6을 그리는 코드
  draw_input.py                  그림 0을 그리는 코드
  logs/                          실행 6번의 결과, 사진별 예측 상자, 사진을 나눈 목록, 분석 표
  figures/                       그림 7장
  brightness-only/               보충 실험(밝기만 켜기)의 노트북, 코드, 결과, 그림 1장
06-visa-anomaly/
  README.md                   실험 보고서
  visa_anomaly_kaggle.ipynb   Kaggle에 올려 돌리는 노트북
  visa_anomaly_kaggle.py      노트북과 같은 코드
  analyze_anomaly.py          점수를 다시 세고 바닥의 영향을 재고 그림 1~3을 그리는 코드
  logs/                       실행 24번의 결과, 사진별 점수, 추론 속도, 분석 표
  figures/                    그림 3장
07-dspcbsd/
  README.md                실험 보고서
  dspcbsd_kaggle.ipynb     Kaggle에 올려 돌리는 노트북
  dspcbsd_kaggle.py        노트북과 같은 코드
  analyze_dspcbsd.py       틀린 것을 까닭별로 다시 세고 그림 1, 3, 4를 그리는 코드
  logs/                    실행 4번의 결과, 사진별 예측 상자, 사진을 나눈 목록, 노트북이 그린 그림 7장
  label-check/             네 실행이 모두 짚은 FP 55곳의 사진과 목록, 구멍을 잰 코드와 비교 그림, 빠진 라벨을 확인한 목록과 예시 그림
  figures/                 그림 3장
tools/
  tide.py                     저장한 예측으로 TIDE와 confusion matrix를 재는 코드 (03, 04, 05에서 쓴다)
  README.md                   실험마다 돌리는 명령
```
