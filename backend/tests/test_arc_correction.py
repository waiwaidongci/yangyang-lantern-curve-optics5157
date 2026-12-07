"""同尺零差修正弧长与获批分群认族的单元测试。"""
import pytest

from src.domain.arc_correction import (
    CorrectionError,
    FamilyBand,
    Sample,
    classify_family,
    correct_and_classify,
    correct_arc,
)


BANDS = (
    FamilyBand("F1", 235.0, 245.0),
    FamilyBand("F2", 340.0, 370.0),
    FamilyBand("F3", 570.0, 640.0),
)


def test_correct_arc_subtracts_zero_offset():
    # 读数比真值大一个零差：真值 = 读数 - 零差。
    assert correct_arc(240.0, 2) == 238.0
    assert correct_arc(240.0, -2) == 242.0


def test_family_band_rejects_inverted_interval():
    with pytest.raises(CorrectionError):
        FamilyBand("Fx", 10.0, 5.0)


def test_classify_single_match_overlap_and_none():
    arc, matched = classify_family(240.0, BANDS)
    assert (arc, matched) == ("F1", ("F1",))
    arc, matched = classify_family(300.0, BANDS)
    assert (arc, matched) == ("unassigned", ())


def test_classify_overlapping_bands_is_conflict_not_assignment():
    bands = (FamilyBand("F1", 100.0, 200.0), FamilyBand("F2", 150.0, 250.0))
    family, matched = classify_family(180.0, bands)
    assert family == "unassigned"
    assert matched == ("F1", "F2")  # 命中两族 → 归属冲突


def test_samples_on_same_ruler_share_one_offset():
    samples = [
        Sample("s1", "RA", 242.0),
        Sample("s2", "RA", 244.0),
        Sample("s3", "RB", 356.0),
    ]
    corrected = correct_and_classify(samples, {"RA": 2, "RB": 3}, BANDS)
    by_id = {row.sample_id: row for row in corrected}
    # 同尺 RA 用同一个零差 2：242-2=240、244-2=242，都落 F1。
    assert by_id["s1"].zero_offset == by_id["s2"].zero_offset == 2
    assert by_id["s1"].corrected_arc == 240.0 and by_id["s1"].family == "F1"
    assert by_id["s2"].corrected_arc == 242.0 and by_id["s2"].family == "F1"
    # RB 用零差 3：356-3=353 落 F2。
    assert by_id["s3"].zero_offset == 3 and by_id["s3"].family == "F2"


def test_missing_ruler_offset_raises():
    samples = [Sample("s1", "RA", 240.0)]
    with pytest.raises(CorrectionError):
        correct_and_classify(samples, {"RB": 0}, BANDS)


def test_duplicate_sample_id_rejected():
    samples = [Sample("s1", "RA", 240.0), Sample("s1", "RA", 250.0)]
    with pytest.raises(CorrectionError):
        correct_and_classify(samples, {"RA": 0}, BANDS)


def test_arc_shorter_than_span_is_hard_failure():
    # 修正后弧长不得短于跨度（沿用 algorithm.py 的几何失败口径）。
    samples = [Sample("s1", "RA", 230.0, span=240.0)]
    with pytest.raises(CorrectionError):
        correct_and_classify(samples, {"RA": -5}, BANDS)  # 230-(-5)=235 < 240
    # 同一读数换一个可行零差即可通过。
    corrected = correct_and_classify([Sample("s1", "RA", 230.0, span=220.0)], {"RA": 0}, BANDS)
    assert corrected[0].corrected_arc == 230.0


def test_outlier_sample_is_unassigned():
    samples = [Sample("o1", "RC", 999.0)]
    corrected = correct_and_classify(samples, {"RC": 0}, BANDS)
    assert corrected[0].family == "unassigned"
    assert corrected[0].assigned is False
