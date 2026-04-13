"""
2_convert.py
============
위치: coco_practice/scripts/convert.py

CVAT에서 'Ultralytics YOLO Segmentation 1.0' 포맷으로 export한 결과물을
YOLOv8-seg 학습용 data/dataset/ 구조로 변환합니다.
train/val분할, 복사, yaml생성까지 !

CVAT export 구조:
    labels/train/*.txt   ← 라벨 파일 (YOLO segment 포맷)
    data.yaml            ← 클래스 정보
    train.txt            ← 이미지 경로 목록

이미지 출처:
    data/filtered/val/images/  ← preprocess.py 결과물

생성 결과:
    data/dataset/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── val/
    │   ├── images/
    │   └── labels/
    └── data.yaml

실행:
    python scripts/convert.py --export-dir "경로/export폴더" --val-ratio 0.2
"""

import argparse
import random
import shutil
from pathlib import Path

import yaml

# ──────────────────────────────────────────────────────
# 0. 경로 설정
# ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 최종 YOLO 학습용 데이터셋 위치
DATASET_DIR = PROJECT_ROOT / "data" / "dataset"

RANDOM_SEED = 42


# ──────────────────────────────────────────────────────
# 1. CVAT export 파싱
# ──────────────────────────────────────────────────────
def parse_export(export_dir: Path) -> tuple[list[Path], dict]:
    """
    CVAT export 폴더에서 라벨 파일 목록과 클래스 정보를 읽어옵니다.

    반환:
        label_files : labels/train/ 아래 .txt 파일 목록
        class_names : {0: "adult", 1: "child"} 형태의 딕셔너리
    """
    # 라벨 파일 수집
    label_dir  = export_dir / "labels" / "train" # CVAT export 구조에서의 라벨 위치
    if not label_dir.exists():
        raise FileNotFoundError(f"라벨 폴더를 찾을 수 없습니다: {label_dir}")

    # 모든 txt 라벨 파일 수집
    label_files = sorted(label_dir.glob("*.txt"))
    if not label_files:
        raise FileNotFoundError(f"라벨 파일이 없습니다: {label_dir}")
    print(f"  라벨 파일 수: {len(label_files)}")

    # 클래스 정보 들어있는 yaml
    yaml_path = export_dir / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"data.yaml 을 찾을 수 없습니다: {yaml_path}")

    # yaml 읽기
    with open(yaml_path, encoding="utf-8") as f:
        meta = yaml.safe_load(f)

    # 클래스 이름 정보
    class_names = meta.get("names", {})
    print(f"  클래스 정보: {class_names}")

    return label_files, class_names


# ──────────────────────────────────────────────────────
# 2. train / val 분할
# ──────────────────────────────────────────────────────
def split_files(label_files: list[Path], val_ratio: float) -> tuple[list, list]:
    """
    라벨 파일 목록을 train / val 로 랜덤 분할합니다.

    val_ratio: val 비율 (기본 0.2 = 20%)
    """
    files = list(label_files)
    random.seed(RANDOM_SEED)
    random.shuffle(files)

    # val 개수 계산
    n_val     = max(1, int(len(files) * val_ratio))
    # 앞쪽 일부를 val, 나머지를 train으로
    val_files = files[:n_val]
    trn_files = files[n_val:]

    print(f"  train: {len(trn_files)}개  val: {len(val_files)}개")
    return trn_files, val_files


# ──────────────────────────────────────────────────────
# 3. 데이터셋 저장
# ──────────────────────────────────────────────────────
def save_split(label_files: list[Path], split: str, export_dir: Path):
    """
    라벨 파일과 대응하는 이미지를 data/dataset/{split}/ 에 복사합니다.

    이미지는 data/filtered/val/images/ 에서 찾습니다.
    라벨 파일명과 이미지 파일명(확장자 제외)이 같아야 합니다.
    """
    out_img_dir = DATASET_DIR / split / "images"
    out_lbl_dir = DATASET_DIR / split / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    skipped = 0
    for lbl_file in label_files:
        stem = lbl_file.stem  # 확장자 제외 파일명

        # 이미지 탐색
        # img_path = export_dir = / "images" / (stem + ".jpg")
        img_path = next(
            (export_dir / "images" / (stem + ext)
             for ext in (".jpg",".jpeg",".png")
             if (export_dir / "images" / (stem + ext)).exists()),
            None
        )

        if img_path is None:
            print(f"  [skip] 이미지 없음: {stem}")
            skipped += 1
            continue

        # 이미지 복사
        dst_img = out_img_dir / img_path.name
        if not dst_img.exists():
            shutil.copy2(img_path, dst_img)

        # 라벨 복사
        dst_lbl = out_lbl_dir / lbl_file.name
        if not dst_lbl.exists():
            shutil.copy2(lbl_file, dst_lbl)

    print(f"  {split} 저장 완료 (스킵: {skipped})")


# ──────────────────────────────────────────────────────
# 4. data.yaml 생성
# ──────────────────────────────────────────────────────
def create_data_yaml(class_names: dict):
    """
    YOLOv8-seg 학습용 data.yaml 을 생성합니다.
    CVAT export 의 클래스 정보를 그대로 사용합니다.
    """
    # 클래스 이름을 인덱스 순서대로 정렬
    names = [class_names[i] for i in sorted(class_names.keys())]

    content = {
        "path":  str(DATASET_DIR.resolve()),
        "train": "train/images",
        "val":   "val/images",
        "nc":    len(names),
        "names": names,
    }

    yaml_path = DATASET_DIR / "data.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(content, f, allow_unicode=True, sort_keys=False)
    print(f"  data.yaml 저장: {yaml_path}")


# ──────────────────────────────────────────────────────
# 메인
# ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="CVAT export → YOLO 데이터셋 변환")
    parser.add_argument(
        "--export-dir", required=True,
        help="CVAT export 폴더 경로"
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.2,
        help="validation 비율 (기본 0.2)"
    )
    args = parser.parse_args()

    # export_dir 경로
    export_dir = Path(args.export_dir)
    if not export_dir.exists():
        raise FileNotFoundError(f"export 폴더가 없습니다: {export_dir}")

    print(f"\n[1단계] CVAT export 파싱: {export_dir}")
    label_files, class_names = parse_export(export_dir)

    print(f"\n[2단계] train/val 분할 (val_ratio={args.val_ratio})")
    trn_files, val_files = split_files(label_files, args.val_ratio)

    print(f"\n[3단계] 데이터셋 저장")
    save_split(trn_files, "train", export_dir)
    save_split(val_files, "val", export_dir)

    print(f"\n[4단계] data.yaml 생성")
    create_data_yaml(class_names)

    print(f"\n✅ 변환 완료!")
    print(f"   저장 위치: {DATASET_DIR}")
    print(f"   다음 단계: python scripts/train.py")


if __name__ == "__main__":
    main()