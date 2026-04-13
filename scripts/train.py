"""
4_train.py
==========
위치: coco_practice/scripts/train.py

data/dataset/ 의 adult/child 세그멘테이션 데이터로
YOLOv8-seg 모델을 학습합니다.

실행:
    python scripts/4_train.py
    python scripts/4_train.py --model yolov8s-seg.pt --epochs 100
    python scripts/4_train.py --device 0
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

# ──────────────────────────────────────────────────────
# 경로 설정
# ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_YAML = PROJECT_ROOT / "data" / "dataset" / "data.yaml"
RUNS_DIR     = PROJECT_ROOT / "runs" / "segment"

# ──────────────────────────────────────────────────────
# 학습 기본값
# ──────────────────────────────────────────────────────
DEFAULT_MODEL  = "yolov8n-seg.pt"
DEFAULT_EPOCHS = 50
DEFAULT_IMGSZ  = 640
DEFAULT_BATCH  = 8
DEFAULT_LR0    = 1e-3
DEFAULT_NAME   = "adult_child_seg"


# ──────────────────────────────────────────────────────
# 학습
# ──────────────────────────────────────────────────────
def train(args):
    print(f"\n{'='*55}")
    print(f"  YOLOv8-seg  adult/child 학습 시작")
    print(f"  모델          : {args.model}")
    print(f"  에폭          : {args.epochs}")
    print(f"  배치          : {args.batch}")
    print(f"  이미지 크기   : {args.imgsz}")
    print(f"  데이터        : {DATASET_YAML}")
    print(f"  결과 폴더     : {RUNS_DIR / args.name}")
    print(f"{'='*55}\n")

    if not DATASET_YAML.exists():
        raise FileNotFoundError(
            f"data.yaml 이 없습니다: {DATASET_YAML}\n"
            "먼저 scripts/3_make_dataset.py 를 실행하세요."
        )

    model = YOLO(args.model)

    results = model.train(
        data=str(DATASET_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        lrf=0.01,
        momentum=0.937,
        weight_decay=5e-4,
        warmup_epochs=3,
        # 증강
        augment=True,
        mixup=0.1,
        copy_paste=0.3,
        degrees=10.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        # 세그먼트 전용
        overlap_mask=True,
        mask_ratio=4,
        retina_masks=False,
        # 저장/로깅
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        patience=20,
        save=True,
        save_period=10,
        val=True,
        plots=True,
        verbose=True,
        device=args.device,
    )

    save_dir = Path(results.save_dir)
    print(f"\n✅ 학습 완료!")
    print(f"   결과 저장 위치 : {save_dir}")
    print(f"   최상 모델      : {save_dir / 'weights' / 'best.pt'}")
    print(f"   최종 모델      : {save_dir / 'weights' / 'last.pt'}")
    return model, save_dir


# ──────────────────────────────────────────────────────
# 검증
# ──────────────────────────────────────────────────────
def validate(save_dir: Path):
    print("\n[검증] best.pt 로 val 세트 평가 중...")
    best_pt   = save_dir / "weights" / "best.pt"
    val_model = YOLO(str(best_pt))
    metrics   = val_model.val(data=str(DATASET_YAML), verbose=True)

    print("\n── 검증 결과 (Segmentation) ────────────")
    print(f"  [Box] mAP50     : {metrics.box.map50:.4f}")
    print(f"  [Box] mAP50-95  : {metrics.box.map:.4f}")
    print(f"  [Box] Precision : {metrics.box.mp:.4f}")
    print(f"  [Box] Recall    : {metrics.box.mr:.4f}")
    print(f"  [Seg] mAP50     : {metrics.seg.map50:.4f}")
    print(f"  [Seg] mAP50-95  : {metrics.seg.map:.4f}")
    print(f"  [Seg] Precision : {metrics.seg.mp:.4f}")
    print(f"  [Seg] Recall    : {metrics.seg.mr:.4f}")
    print("────────────────────────────────────────")


# ──────────────────────────────────────────────────────
# 추론 미리보기
# ──────────────────────────────────────────────────────
def preview_inference(model_path: Path, source: str):
    print(f"\n[추론 미리보기] source={source}")
    m = YOLO(str(model_path))
    results = m.predict(
        source=source,
        save=True,
        conf=0.25,
        retina_masks=True,
    )
    for r in results:
        if r.masks is None:
            print("  마스크 없음")
            continue
        for mask_xy, cls in zip(r.masks.xy, r.boxes.cls):
            label = "adult" if int(cls) == 0 else "child"
            print(f"  {label}: mask_pts={len(mask_xy)}")


# ──────────────────────────────────────────────────────
# 메인
# ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="YOLOv8-seg adult/child 학습")
    parser.add_argument("--model",   default=DEFAULT_MODEL,
                        help="seg 모델 (yolov8n-seg.pt / yolov8s-seg.pt / yolov8m-seg.pt)")
    parser.add_argument("--epochs",  type=int,   default=DEFAULT_EPOCHS)
    parser.add_argument("--imgsz",   type=int,   default=DEFAULT_IMGSZ)
    parser.add_argument("--batch",   type=int,   default=DEFAULT_BATCH)
    parser.add_argument("--lr0",     type=float, default=DEFAULT_LR0)
    parser.add_argument("--name",    default=DEFAULT_NAME)
    parser.add_argument("--device",  default="",
                        help="'' = 자동 / '0' = GPU0 / 'cpu'")
    parser.add_argument("--no-val",  action="store_true")
    parser.add_argument("--preview", default="")
    args = parser.parse_args()

    model, save_dir = train(args)

    if not args.no_val:
        validate(save_dir)

    if args.preview:
        preview_inference(save_dir / "weights" / "best.pt", args.preview)


if __name__ == "__main__":
    main()
