"""同尺零差修正弹回弧长，并用已获批的分群把新样认入几何家族。

一把弧尺在一个班次内服务多张新样，这些样片共享该尺当时选定的同一个零差，
因此弧长修正必须"同尺同差"：先为每把尺确定一个零差，再一次性修正它名下的
全部样片，绝不允许同一把尺对不同样片用不同零差。

修正后的弧长交给已审批的家族区间认族。家族区间来自评审通过的聚类结果
（对应 ``decision.handoff`` 门槛放行后的家族），每个家族给出修正弧长的
闭区间 ``[lower, upper]``。落在区间内即认入该族；同时落入多个家族区间的
样片视为归属冲突，不能认族；都不落入则为游离样（``unassigned``）。
"""
from __future__ import annotations

from dataclasses import dataclass

from src.domain.numeric import number


class CorrectionError(ValueError):
    """样片、尺或零差映射无法支撑弧长修正。"""


@dataclass(frozen=True)
class FamilyBand:
    """一个已获批家族在修正弧长轴上的闭区间。"""

    family: str
    lower: float
    upper: float

    def __post_init__(self):
        if not self.family:
            raise CorrectionError("家族编号不能为空。")
        lower, upper = number(self.lower), number(self.upper)
        if lower > upper:
            raise CorrectionError(f"家族 {self.family} 的弧长区间下界不能大于上界。")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    def contains(self, arc: float) -> bool:
        return self.lower <= arc <= self.upper


@dataclass(frozen=True)
class Sample:
    """一张新样：编号、量它的弧尺、读数弧长（未修正）与几何上的最短约束。"""

    sample_id: str
    ruler_id: str
    measured_arc: float
    span: float | None = None

    def __post_init__(self):
        if not self.sample_id:
            raise CorrectionError("sample_id 不能为空。")
        if not self.ruler_id:
            raise CorrectionError("样片必须记录量取它的弧尺。")
        object.__setattr__(self, "measured_arc", number(self.measured_arc))
        if self.span is not None:
            object.__setattr__(self, "span", number(self.span))


@dataclass(frozen=True)
class CorrectedSample:
    sample_id: str
    ruler_id: str
    measured_arc: float
    zero_offset: int
    corrected_arc: float
    family: str  # 家族编号或 "unassigned"
    matched_families: tuple[str, ...]

    @property
    def assigned(self) -> bool:
        return self.family != "unassigned"


def correct_arc(measured_arc: float, zero_offset: int) -> float:
    """零差是读数相对真值的偏差：真值 = 读数 - 零差。"""
    return number(number(measured_arc) - zero_offset)


def classify_family(corrected_arc: float, bands: tuple[FamilyBand, ...]) -> tuple[str, tuple[str, ...]]:
    """按获批家族区间认族，返回 (家族或 unassigned, 命中的全部家族)。"""
    matched = tuple(band.family for band in sorted(bands, key=lambda b: b.family) if band.contains(corrected_arc))
    if len(matched) == 1:
        return matched[0], matched
    return "unassigned", matched


def correct_and_classify(
    samples,
    ruler_offsets: dict[str, int],
    bands: tuple[FamilyBand, ...],
) -> list[CorrectedSample]:
    """用每把尺的同一个零差修正其名下全部样片，再认族。

    ``ruler_offsets`` 必须为每把被样片引用的尺提供零差；同一把尺的零差在此
    一次性固定，保证"同尺量的新样按同一零差修正"。
    """
    bands = tuple(bands)
    used_rulers = {sample.ruler_id for sample in samples}
    missing = sorted(used_rulers - set(ruler_offsets))
    if missing:
        raise CorrectionError(f"以下弧尺缺少零差，无法修正其样片：{', '.join(missing)}")

    seen: set[str] = set()
    corrected: list[CorrectedSample] = []
    for sample in samples:
        if not isinstance(sample, Sample):
            raise CorrectionError("只接受 Sample 实例。")
        if sample.sample_id in seen:
            raise CorrectionError(f"样片编号重复：{sample.sample_id}")
        seen.add(sample.sample_id)
        offset = int(ruler_offsets[sample.ruler_id])
        arc = correct_arc(sample.measured_arc, offset)
        if sample.span is not None and arc < sample.span:
            # 几何硬约束：弹回弧长不可能短于展开跨度，沿用 algorithm.py 的失败口径。
            raise CorrectionError(
                f"样片 {sample.sample_id} 修正后弧长 {arc} 短于跨度 {sample.span}，零差取值不成立。"
            )
        family, matched = classify_family(arc, bands)
        corrected.append(
            CorrectedSample(
                sample_id=sample.sample_id, ruler_id=sample.ruler_id,
                measured_arc=sample.measured_arc, zero_offset=offset,
                corrected_arc=arc, family=family, matched_families=matched,
            )
        )
    return corrected
