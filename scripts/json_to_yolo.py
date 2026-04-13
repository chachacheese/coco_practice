import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 입력 preprocess에서 만ㄷ는 JSON
ANN_DIR = ROOT / "data" / "cvat_subset" / "annotations"
# 출력 YOLO txt 라벨
LBL_DIR = ROOT / "data" / "cvat_subset" / "labels" / "train"
# 라벨 폴더 없으면 생성
LBL_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val"]

# 이미지 1장(JSON 1개) → 사람 polygon 여러 개 → txt 1개로 저장
def convert_split(split: str):
    json_files = sorted(ANN_DIR.glob("*.json"))
    if not json_files:
        print(f"[{split}] JSON 없음")
        return

    converted = 0
    skipped = 0

    # JSON 파일 하나씩 처리
    for jf in json_files:
        with open(jf, encoding="utf-8") as f:   # JSON → Python dict로 변환
            data = json.load(f)

        segments = data.get("segments", []) # person segmentation 가져오기
        if not segments:
            skipped += 1
            continue

        lines = []  # txt 내용 저장용 리스트 # 0 x y x y ...
                                         # 0 x y x y ...
        for seg in segments:
            pts = seg.get("points", []) # polygon 좌표 가져오기 (이미 preprocess에서 정규화된 좌표 (0~1))
            if len(pts) < 3:    # polygon 최소 조건 3 점 이상
                continue

            # YOLO 포맷 변환 YOLO segmentation 형식:class x1 y1 x2 y2 x3 y3 ...
            coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts) # 변환 전 [[0.1, 0.2], [0.3, 0.4]] 변환 후 0.1 0.2 0.3 0.4
            lines.append(f"0 {coords}")  # class 0 = person class + 좌표 추가 -> 0 0.1 0.2 0.3 0.4 ...

        if not lines:   # polygon 없으면 skip
            skipped += 1
            continue

        # txt 파일 저장
        out_file = LBL_DIR / f"{jf.stem}.txt" # 이미지 이름 = 라벨 이름 (000000000139.json → 000000000139.txt)
        with open(out_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        converted += 1

    print(f"[{split}] 변환 완료: {converted}개, 스킵: {skipped}개")


def main():
    for split in SPLITS:
        convert_split(split)

if __name__ == "__main__":
    main()