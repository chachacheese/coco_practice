"""
1_preprocess.py
===============
위치: coco_practice/scripts/1_preprocess.py

Sama-COCO 에서 'person' 카테고리 segmentation 만 추출해
data/filtered/ 에 이미지 + 중간 JSON 저장.


실행:
    python scripts/preprocess.py
"""

import json
import shutil
from pathlib import Path
from tqdm import tqdm

# ──────────────────────────────────────────────────────
# 0. 경로 설정
# ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR      = PROJECT_ROOT / "data" / "raw"    # 원본 COCO 데이터
FILTERED_DIR = PROJECT_ROOT / "data" / "filtered"   # person 필터 결과


# val 데이터만 있음 (데이터 작게 먼저 해보는중) 둘 다 넣으면 ["train", "val"]
SPLITS = ["train", "val"]

# 최소 폴리곤 포인트 수 (이 이하면 노이즈로 스킵)
MIN_POLYGON_POINTS = 6


# ──────────────────────────────────────────────────────
# person segmentation 필터링
# ──────────────────────────────────────────────────────
# instances_val2017.json 같은 파일 찾기, JSON 읽어서 반환
def load_coco_json(split: str) -> dict:
    candidates = [
        RAW_DIR / "annotations" / f"instances_{split}2017.json",
        RAW_DIR / f"instances_{split}2017.json",
    ]
    for p in candidates:
        if p.exists():
            print(f"  어노테이션 로드: {p}")
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(
        f"어노테이션 JSON 을 찾을 수 없습니다 (split={split}).\n"
        f"탐색 경로: {[str(c) for c in candidates]}"
    )

# COCO 이미지 폴더 위치 찾기
def find_image_src_dir(split: str) -> Path:
    candidates = [
        RAW_DIR / f"{split}2017",
        RAW_DIR / "images" / f"{split}2017",
    ]
    for d in candidates:
        if d.exists():
            print(f"  이미지 폴더: {d}")
            return d
    raise FileNotFoundError(
        f"이미지 폴더를 찾을 수 없습니다 (split={split}).\n"
        f"탐색 경로: {[str(c) for c in candidates]}"
    )

# COCO segmentation (픽셀 좌표) → YOLO polygon 정규화 좌표 (0~1) 변환
def coco_seg_to_norm(segmentation: list, img_w: int, img_h: int) -> list[list[float]]:
    polygons = [
        s for s in segmentation
        if isinstance(s, list) and len(s) >= MIN_POLYGON_POINTS * 2
    ]
    if not polygons:
        return []
    poly = max(polygons, key=len) # 여러 polygon 중 가장 큰 것만 사용
    points = []
    for i in range(0, len(poly) - 1, 2):
        # 좌표를 0~1로 변환
        x = max(0.0, min(1.0, poly[i]     / img_w))
        y = max(0.0, min(1.0, poly[i + 1] / img_h))
        points.append([x, y])
    return points


def filter_person_segments(split: str):
    """
    COCO JSON → person segmentation 추출 →
    이미지 복사 + 중간 JSON 저장.

    저장 구조:
        data/filtered/{split}/images/      ← person 있는 이미지
        data/filtered/{split}/annotations/ ← 이미지별 JSON (segments 포함)
    """
    print(f"\n[2단계] '{split}' person segmentation 필터링")
    coco        = load_coco_json(split)
    img_src_dir = find_image_src_dir(split)

    # person 카테고리 id 수집 - COCO에서 person id 찾음
    person_cat_ids = {c["id"] for c in coco["categories"] if c["name"] == "person"}
    if not person_cat_ids:
        raise ValueError("COCO JSON 에 'person' 카테고리가 없습니다.")

    # person annotation 필터링 - crowd 제외 + segmentation 있는 것만
    person_anns = [
        a for a in coco["annotations"]
        if a["category_id"] in person_cat_ids
        and not a.get("iscrowd", 0)
        and a.get("segmentation")
    ]
    print(f"  person 어노테이션 수: {len(person_anns)}")

    # 이미지 id → 어노테이션 묶기 (같은 이미지에 있는 person들을 하나로 묶음)
    img_id_to_anns: dict[int, list] = {}
    for ann in person_anns:
        img_id_to_anns.setdefault(ann["image_id"], []).append(ann)

    img_id_to_meta = {img["id"]: img for img in coco["images"]}

    # 출력 폴더
    out_img_dir = FILTERED_DIR / split / "images"
    out_ann_dir = FILTERED_DIR / split / "annotations"
    out_img_dir.mkdir(parents=True)
    out_ann_dir.mkdir(parents=True)

    saved = 0
    # 이미지 id를 키로 해당 이미지의 모든 person 어노테이션을 리스트로 묶기
    # 이미지 + JSON 저장
    for img_id, anns in tqdm(img_id_to_anns.items(), desc=f"  {split} 복사"):
        meta    = img_id_to_meta[img_id]
        src_img = img_src_dir / meta["file_name"]
        if not src_img.exists():
            continue

        img_w, img_h = meta["width"], meta["height"]

        segments = []
        for ann in anns:
            pts = coco_seg_to_norm(ann["segmentation"], img_w, img_h)
            # COCO 픽셀 좌표 → YOLO 정규화 좌표(0~1)로 변환 => polygon 변환
            if len(pts) >= MIN_POLYGON_POINTS: # 너무 작은 polygon 제거
                segments.append({
                    "ann_id":  ann["id"],
                    "points":  pts,          # [[x_norm, y_norm], ...]
                    "bbox":    ann["bbox"],  # [x, y, w, h] 픽셀
                })

        if not segments:
            continue

        # 이미지 복사
        dst_img = out_img_dir / meta["file_name"]
        if not dst_img.exists():
            shutil.copy2(src_img, dst_img)

        # 중간 JSON 저장 여기서 만든 JSON이 나중에 YOLO txt 로 변환됨
        ann_data = {
            "file_name": meta["file_name"],
            "width":     img_w,
            "height":    img_h,
            "segments":  segments,
        }
        ann_path = out_ann_dir / (Path(meta["file_name"]).stem + ".json")
        with open(ann_path, "w", encoding="utf-8") as f:
            json.dump(ann_data, f)
        saved += 1

    print(f"  저장된 이미지 수: {saved}")
    print(f"  저장 위치: {out_img_dir}")


# ──────────────────────────────────────────────────────
# 메인
# ──────────────────────────────────────────────────────
def main():
    print(f"  프로젝트 루트 : {PROJECT_ROOT}")
    print(f"  RAW_DIR       : {RAW_DIR}")
    print(f"  FILTERED_DIR  : {FILTERED_DIR}")

    # val 데이터 전체 처리
    for split in SPLITS:
        filter_person_segments(split)

    print("\n✅ 전처리 완료!")
    print("   다음 단계: python scripts/label.py 실행")
    print("   → data/crops/ 에 person crop 이미지 생성")
    print("   → adult/ child/ 폴더로 수동 분류 후 make_dataset.py 실행")


if __name__ == "__main__":
    main()