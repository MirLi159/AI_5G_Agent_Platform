from pathlib import Path

from src.furg_external_validation import _match_boxes, parse_furg_annotation


def test_furg_xml_parser_and_iou_matching(tmp_path: Path) -> None:
    xml = tmp_path / "sample.xml"
    xml.write_text(
        """<?xml version="1.0"?>
<opencv_storage>
  <fileName>sample.mp4</fileName><frameRate>30</frameRate>
  <frameWidth>100</frameWidth><frameHeight>80</frameHeight>
  <frames>
    <_><frameNumber>0</frameNumber><annotations><_>10 20 30 40</_></annotations></_>
    <_><frameNumber>1</frameNumber><annotations></annotations></_>
  </frames>
</opencv_storage>""",
        encoding="utf-8",
    )

    parsed = parse_furg_annotation(xml)
    assert parsed["file_name"] == "sample.mp4"
    assert parsed["frames"][0] == [[10.0, 20.0, 40.0, 60.0]]
    assert parsed["frames"][1] == []

    tp, fp, fn, records = _match_boxes(
        parsed["frames"][0],
        [
            {"confidence": 0.9, "bbox_xyxy": [10, 20, 40, 60]},
            {"confidence": 0.4, "bbox_xyxy": [70, 10, 90, 30]},
        ],
        0.5,
    )
    assert (tp, fp, fn) == (1, 1, 0)
    assert [item["is_true_positive"] for item in records] == [1, 0]
