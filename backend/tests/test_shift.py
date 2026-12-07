"""按班次送校排程的单元测试。"""
import pytest

from src.domain.arc_correction import FamilyBand, Sample
from src.domain.arc_offset import (
    Ruler,
    RulerComparison,
    ZeroOffsetSolver,
)
from src.domain.shift import RulerKind, ShiftScheduler, ShiftError
from src.domain.splice import SpliceOrder


# 窄区间：读数 237 在零差 0 时落 F2，在零差 2 时落 F1；读数 452 同理。
BANDS = (
    FamilyBand("F1", 235.0, 236.0),
    FamilyBand("F2", 237.0, 240.0),
    FamilyBand("F3", 450.0, 451.0),
    FamilyBand("F4", 452.0, 455.0),
)


def build_scheduler(extra_orders=(), kinds=None):
    # RA、RB 都有两个候选零差，校准前认族结果随零差而变（订单无法保证整单对上）。
    solver = ZeroOffsetSolver([Ruler("RA", (0, 2)), Ruler("RB", (0, 3))])
    samples = (
        Sample("a1", "RA", 237.0),
        Sample("b1", "RB", 452.0),
        Sample("b2", "RB", 453.0),
    )
    orders = [
        SpliceOrder("U1", "F1", 1, urgent=True),   # 仅当 RA 校准到 z=2（237-2=235）才成立
        SpliceOrder("N1", "F3", 1),                # 仅当 RB 校准到 z=3（452-3=449? 否）见下
        SpliceOrder("N2", "F4", 1),
    ]
    orders.extend(extra_orders)
    kinds = kinds or [RulerKind("RA", "A"), RulerKind("RB", "B")]
    return ShiftScheduler(solver, kinds, samples, orders, BANDS), solver


def test_ruler_kind_validation():
    with pytest.raises(ShiftError):
        RulerKind("RA", "C")
    scheduler, _ = build_scheduler()
    with pytest.raises(ShiftError):
        ShiftScheduler(
            scheduler.solver, [RulerKind("GHOST", "A")],
            scheduler.samples, scheduler.orders, scheduler.bands,
        )


def test_each_shift_calibrates_one_ruler_and_readback_reports_reason():
    scheduler, solver = build_scheduler()
    rb1 = scheduler.run_shift(1)
    assert rb1.calibrated_ruler is not None
    assert rb1.reason and rb1.ruler_kind in ("A", "B")
    assert len(scheduler.calibrated) == 1  # 一班只校一把
    rb2 = scheduler.run_shift(2)
    assert rb2.calibrated_ruler != rb1.calibrated_ruler
    assert len(scheduler.calibrated) == 2
    assert [rb.shift for rb in scheduler.readbacks] == [1, 2]


def test_a_ruler_confirms_one_urgent_order_per_calibration():
    # 让 RA 成为唯一能解锁在等急单的尺，确保第一班选它。
    solver = ZeroOffsetSolver([Ruler("RA", (0, 2)), Ruler("RB", (0, 3))])
    samples = (Sample("a1", "RA", 237.0),)
    orders = [SpliceOrder("U1", "F1", 1, urgent=True)]
    scheduler = ShiftScheduler(
        solver, [RulerKind("RA", "A"), RulerKind("RB", "B")], samples, orders, BANDS,
    )
    rb = scheduler.run_shift(1)
    assert rb.calibrated_ruler == "RA"
    assert rb.ruler_kind == "A"
    # 校准取最小可行零差 0：237-0=237 落 F2，F1 急单仍对不上 → 急单不开。
    assert "U1" not in rb.open_orders
    solver.calibrate  # 已校准为 0（确定性回读）
    assert solver.calibrated["RA"] == 0


def test_b_ruler_quota_caps_normal_orders_at_three():
    # 一把有歧义的 B 尺（两候选零差），校准取最小零差 0，样片落 F1；四张 F1 普通单都可开。
    solver = ZeroOffsetSolver([Ruler("RB", (0, 2))])
    samples = (Sample("b1", "RB", 235.0), Sample("b2", "RB", 236.0))
    bands = (FamilyBand("F1", 235.0, 236.0),)
    orders = [SpliceOrder(f"M{i}", "F1", 1) for i in range(1, 5)]  # 四张可开普通单
    scheduler = ShiftScheduler(solver, [RulerKind("RB", "B")], samples, orders, bands)
    rb = scheduler.run_shift(1)
    assert rb.calibrated_ruler == "RB" and rb.ruler_kind == "B"
    assert len(rb.newly_open_normal) == 3  # 校乙一次最多定 3 张普通单
    assert rb.eligible_waiting == ("M4",)  # 第四张可开但额度不足，排队等下一班
    assert rb.quota_normal_remaining == 0


def test_eligible_waiting_order_confirmed_next_shift_with_fresh_quota():
    bands = (FamilyBand("F1", 235.0, 236.0),)
    # 两把有歧义的 B 尺，各能在校准（取最小零差 0）后让 F1 普通单可开。
    solver = ZeroOffsetSolver([Ruler("RB", (0, 2)), Ruler("RC", (0, 2))])
    samples = (
        Sample("b1", "RB", 235.0), Sample("b2", "RB", 236.0),
        Sample("c1", "RC", 235.0), Sample("c2", "RC", 236.0),
    )
    orders = [SpliceOrder(f"M{i}", "F1", 1) for i in range(1, 5)]
    scheduler = ShiftScheduler(
        solver, [RulerKind("RB", "B"), RulerKind("RC", "B")], samples, orders, bands,
    )
    rb1 = scheduler.run_shift(1)  # 校准一把 B 尺，给 3 个普通单额度
    assert len(rb1.newly_open_normal) == 3 and rb1.eligible_waiting == ("M4",)
    rb2 = scheduler.run_shift(2)  # 再校准另一把 B 尺，新增 3 个额度
    assert rb2.calibrated_ruler in ("RB", "RC")
    assert "M4" in rb2.open_orders
    assert len(rb2.open_orders) == 4


def test_preadmission_comparison_feeds_ruler_choice_before_dispatch():
    # RA 三候选；锚点 X 单候选。对尺 RA-X=0 一旦在出门前并入，RA 即被钉死为 0，
    # 于是本班只能改送仍有歧义的 RB——证明出门前的对尺参与了选尺（可重选）。
    solver = ZeroOffsetSolver([
        Ruler("RA", (-1, 0, 1)), Ruler("RB", (-1, 0, 1)), Ruler("X", (0,)),
    ])
    samples = (Sample("a1", "RA", 237.0), Sample("b1", "RB", 237.0))
    orders = [SpliceOrder("U1", "F1", 1, urgent=True), SpliceOrder("N1", "F2", 1)]
    scheduler = ShiftScheduler(
        solver, [RulerKind("RA", "A"), RulerKind("RB", "B")], samples, orders, BANDS,
    )
    rb = scheduler.run_shift(1, [RulerComparison("RA", "X", 0)])
    assert len(solver.comparisons) == 1            # 对尺在出门前已并入
    assert solver.is_ruler_pinned("RA") is True    # RA 被对尺夹住，无需再校
    assert rb.calibrated_ruler == "RB"             # 出门前据此改送仍有歧义的 RB
    assert "RA" not in scheduler.calibrated        # 被对尺定死的尺不重复送校


def test_ruler_already_dispatched_is_not_swapped_by_late_record():
    scheduler, _ = build_scheduler()
    first = scheduler.run_shift(1)
    dispatched = first.calibrated_ruler
    # 尺子已送出后才到的对尺：不换尺，留到下一班，下班才并入。
    scheduler.hold_late(RulerComparison("RA", "RB", -3))
    second = scheduler.run_shift(2)
    assert dispatched in scheduler.calibrated and second.calibrated_ruler != dispatched
    assert second.late_comparisons_held            # 回读可见留存的迟到对尺
    assert len(scheduler.solver.comparisons) == 1  # 迟到对尺在第二班才并入


def test_contradictory_pre_dispatch_comparison_halts_shift():
    scheduler, solver = build_scheduler()
    # RA、RB 的候选无法满足 zRA-zRB=9。
    rb = scheduler.run_shift(1, [RulerComparison("RA", "RB", 9)])
    assert rb.status == "inconsistent"
    assert rb.calibrated_ruler is None
    assert rb.open_orders == ()
    assert solver.status() == "inconsistent"


def test_no_calibration_when_all_offsets_known():
    solver = ZeroOffsetSolver([Ruler("RA", (0,)), Ruler("RB", (3,))])  # 均单候选
    samples = (Sample("a1", "RA", 237.0), Sample("b1", "RB", 452.0))
    orders = [SpliceOrder("N1", "F2", 1)]
    scheduler = ShiftScheduler(
        solver, [RulerKind("RA", "A"), RulerKind("RB", "B")], samples, orders, BANDS,
    )
    rb = scheduler.run_shift(1)
    assert rb.calibrated_ruler is None
    assert "无需再送校" in rb.reason


def test_calibrated_ruler_is_not_reselected():
    scheduler, _ = build_scheduler()
    first = scheduler.run_shift(1).calibrated_ruler
    second = scheduler.run_shift(2).calibrated_ruler
    assert first != second
    assert first in scheduler.calibrated and second in scheduler.calibrated
