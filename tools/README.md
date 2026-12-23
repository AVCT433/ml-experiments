# TIDE 오류 분석과 confusion matrix

저장해 둔 `preds_*.csv.gz`만으로 계산한다. GPU도 학습도 필요 없고 몇 초면 끝난다. 필요한 것은 numpy, pandas, matplotlib와 DeepPCB 원본이다.

- `tide.py`: 계산과 그림. 레포에는 `tools/tide.py`로 들어간다 (03, 04, 05 브랜치에 **똑같은 파일**을 넣어야 합칠 때 부딪히지 않는다).
- 손으로 푼 작은 예 10가지를 돌릴 때마다 먼저 확인하고, 틀리면 멈춘다. `python tide.py --selftest`로 그것만 볼 수 있다.
- 만드는 것: `logs/tide.csv`(시드별 AP와 dAP, IoU 0.5와 0.33), `logs/confusion.csv`(시드를 더한 수), `figures/<이름>.png`.
- `n_` 칸은 확신도가 아주 낮은 예측까지 센 수라, 보고서의 배경 FP나 놓침 수와 다르다. 표에는 dAP만 쓴다.

실험 폴더 안에서 돌린다. `--run`은 "표에 쓸 이름,그림에 쓸 영어 이름,시드,preds 파일,기준선,막대 색". 이름에 쉼표를 쓰지 않는다.

## 03

```bash
python ../tools/tide.py --data DeepPCB --splits logs/splits.csv --out . --fig 11_tide.png --no-confusion \
  --run "900장,900 training images,42,logs/preds_f100_s42.csv.gz,0.6,#0b4a94" \
  --run "900장,900 training images,43,logs/preds_f100_s43.csv.gz,0.51,#0b4a94" \
  --run "900장,900 training images,44,logs/preds_f100_s44.csv.gz,0.51,#0b4a94" \
  --run "270장,270 training images,42,logs/preds_f30_s42.csv.gz,0.36,#257de0" \
  --run "270장,270 training images,43,logs/preds_f30_s43.csv.gz,0.64,#257de0" \
  --run "270장,270 training images,44,logs/preds_f30_s44.csv.gz,0.4,#257de0" \
  --run "90장,90 training images,42,logs/preds_f10_s42.csv.gz,0.52,#a3c8f3" \
  --run "90장,90 training images,43,logs/preds_f10_s43.csv.gz,0.5,#a3c8f3" \
  --run "90장,90 training images,44,logs/preds_f10_s44.csv.gz,0.43,#a3c8f3"
```

## 04

```bash
python ../tools/tide.py --data DeepPCB --splits logs/splits.csv --out . --fig 14_tide.png \
  --run "900장 03 (참고),03: 900 images / no normal photo / color ON,42,../03-pcb-detection/logs/preds_f100_s42.csv.gz,0.6,#9a9a9a" \
  --run "900장 03 (참고),03: 900 images / no normal photo / color ON,43,../03-pcb-detection/logs/preds_f100_s43.csv.gz,0.51,#9a9a9a" \
  --run "900장 03 (참고),03: 900 images / no normal photo / color ON,44,../03-pcb-detection/logs/preds_f100_s44.csv.gz,0.51,#9a9a9a" \
  --run "900장 뺌,900 images / no normal photo,42,logs/preds_without_f100_s42.csv.gz,0.62,#f47230" \
  --run "900장 뺌,900 images / no normal photo,43,logs/preds_without_f100_s43.csv.gz,0.65,#f47230" \
  --run "900장 뺌,900 images / no normal photo,44,logs/preds_without_f100_s44.csv.gz,0.48,#f47230" \
  --run "900장 넣음,900 images / WITH normal photo,42,logs/preds_with_f100_s42.csv.gz,0.71,#257de0" \
  --run "900장 넣음,900 images / WITH normal photo,43,logs/preds_with_f100_s43.csv.gz,0.69,#257de0" \
  --run "900장 넣음,900 images / WITH normal photo,44,logs/preds_with_f100_s44.csv.gz,0.42,#257de0" \
  --run "90장 뺌,90 images / no normal photo,42,logs/preds_without_f10_s42.csv.gz,0.33,#fac2a4" \
  --run "90장 뺌,90 images / no normal photo,43,logs/preds_without_f10_s43.csv.gz,0.49,#fac2a4" \
  --run "90장 뺌,90 images / no normal photo,44,logs/preds_without_f10_s44.csv.gz,0.21,#fac2a4" \
  --run "90장 넣음,90 images / WITH normal photo,42,logs/preds_with_f10_s42.csv.gz,0.58,#a3c8f3" \
  --run "90장 넣음,90 images / WITH normal photo,43,logs/preds_with_f10_s43.csv.gz,0.63,#a3c8f3" \
  --run "90장 넣음,90 images / WITH normal photo,44,logs/preds_with_f10_s44.csv.gz,0.55,#a3c8f3"
```

## 05

```bash
python ../tools/tide.py --data DeepPCB --splits logs/splits.csv --out . --fig 5_tide.png \
  --run "03 (정상 뺌 / 색 켬),03: no normal photo / color ON,42,../03-pcb-detection/logs/preds_f100_s42.csv.gz,0.6,#9a9a9a" \
  --run "03 (정상 뺌 / 색 켬),03: no normal photo / color ON,43,../03-pcb-detection/logs/preds_f100_s43.csv.gz,0.51,#9a9a9a" \
  --run "03 (정상 뺌 / 색 켬),03: no normal photo / color ON,44,../03-pcb-detection/logs/preds_f100_s44.csv.gz,0.51,#9a9a9a" \
  --run "04 뺌 (색 끔),04: no normal photo / color off,42,../04-pcb-template/logs/preds_without_f100_s42.csv.gz,0.62,#f47230" \
  --run "04 뺌 (색 끔),04: no normal photo / color off,43,../04-pcb-template/logs/preds_without_f100_s43.csv.gz,0.65,#f47230" \
  --run "04 뺌 (색 끔),04: no normal photo / color off,44,../04-pcb-template/logs/preds_without_f100_s44.csv.gz,0.48,#f47230" \
  --run "04 넣음 (색 끔),04: WITH normal photo / color off,42,../04-pcb-template/logs/preds_with_f100_s42.csv.gz,0.71,#257de0" \
  --run "04 넣음 (색 끔),04: WITH normal photo / color off,43,../04-pcb-template/logs/preds_with_f100_s43.csv.gz,0.69,#257de0" \
  --run "04 넣음 (색 끔),04: WITH normal photo / color off,44,../04-pcb-template/logs/preds_with_f100_s44.csv.gz,0.42,#257de0" \
  --run "05 색 켬,05: WITH normal photo / color ON,42,logs/preds_color_f100_s42.csv.gz,0.53,#0c8f7b" \
  --run "05 색 켬,05: WITH normal photo / color ON,43,logs/preds_color_f100_s43.csv.gz,0.58,#0c8f7b" \
  --run "05 색 켬,05: WITH normal photo / color ON,44,logs/preds_color_f100_s44.csv.gz,0.51,#0c8f7b" \
  --run "05 빈 채널,05: WITH normal photo / last channel = 0,42,logs/preds_blank_f100_s42.csv.gz,0.54,#8450d4" \
  --run "05 빈 채널,05: WITH normal photo / last channel = 0,43,logs/preds_blank_f100_s43.csv.gz,0.58,#8450d4" \
  --run "05 빈 채널,05: WITH normal photo / last channel = 0,44,logs/preds_blank_f100_s44.csv.gz,0.5,#8450d4"
```
