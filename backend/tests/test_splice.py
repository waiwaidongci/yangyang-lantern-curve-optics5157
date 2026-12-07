"""拼接单放行门控的单元测试：写明族别、无解停拼、整单对上才开拼。"""
import pytest

from src.domain.arc_correction import FamilyBand, Sample
from src.domain.arc_offset import ConstraintError, Ruler, RulerComparison, ZeroOffsetSolver
from src.domain.splice import SpliceError, SpliceOrder, evaluate_orders, openable_orders


BANDS = (
    FamilyBand("F1", 235.0, 245.0),
    FamilyBand("F2", 340.0, 370.0),
)


def make_samples():
    # RA 候选零差 (0,2)：
    #   z=0 → 240,242 落 F1；z=2 → 238,240 落 F1（两种取值都稳定在 F1）。
    # RB 候选零差 (0,3)：
    #   z=0 → 355 落 F2；z=3 → 352 落 F2（同样稳定）。
    return [
        Sample("a1", "RA", 240.0, span=200.0),
        Sample("a2", "RA", 242.0, span=200.0),
        Sample("b1", "RB", 355.0, span=300.0),
    ]


def make_solver():
    return ZeroOffsetSolver([Ruler("RA", (0, 2)), Ruler("RB", (0, 3))])


def test_order_requires_positive_quantity_and_family():
    with pytest.raises(SpliceError):
        SpliceOrder("o1", "F1", 0)
    with pytest.raises(SpliceError):
        SpliceOrder("o2", "", 1)


def test_unresolved_zero_offsets_block_orders_that_depend_on_ambiguous_rulers():
    solver = make_solver()  # 无对尺：两尺都有歧义
    orders = [SpliceOrder("J1", "F1", 2)]
    result = evaluate_orders(solver, make_samples(), orders, BANDS)
    assert result["status"] == "unresolved"
    verdict = result["verdicts"][0]
    # 本例两种零差取值下样片都在 F1，故整单稳健可开（不依赖具体零差）。
    assert verdict.openable is True
    assert verdict.robust_under_all_solutions is True


def test_ambiguous_offset_can_block_when_assignment_changes():
    # 构造一个随零差改变认族结果的样片：读数 237，z=0→237 落 F1；z=2→235 仍 F1，
    # 改用更窄区间让两种零差把样片推到不同族。
    bands = (FamilyBand("F1", 235.0, 236.0), FamilyBand("F2", 237.0, 240.0))
    solver = ZeroOffsetSolver([Ruler("RA", (0, 2))])
    samples = [Sample("a1", "RA", 237.0)]
    orders = [SpliceOrder("J1", "F1", 1)]
    result = evaluate_orders(solver, samples, orders, bands)
    verdict = result["verdicts"][0]
    # z=0 → 237 落 F2（F1 缺件）；z=2 → 235 落 F1。无法保证整单对上 → 不开。
    assert result["status"] == "unresolved"
    assert verdict.openable is False
    assert verdict.robust_under_all_solutions is False


def test_inconsistent_zero_offsets_halt_everything():
    solver = make_solver()
    with pytest.raises(ConstraintError):
        # RA、RB 候选都不含能满足 zRA-zRB=9 的组合。
        solver.add_comparison(RulerComparison("RA", "RB", 9))
    orders = [SpliceOrder("J1", "F1", 1), SpliceOrder("J2", "F2", 1, urgent=True)]
    result = evaluate_orders(solver, make_samples(), orders, BANDS)
    assert result["halted"] is True
    assert result["status"] == "inconsistent"
    assert all(v.openable is False for v in result["verdicts"])
    assert all("零差无解" in b for v in result["verdicts"] for b in v.blockers)
    assert openable_orders(result["verdicts"]) == []


def test_whole_order_needs_every_piece_matched():
    solver = make_solver()
    # F1 只有两张样片，要 3 件 → 整单对不上，不开。
    orders = [SpliceOrder("J1", "F1", 3)]
    result = evaluate_orders(solver, make_samples(), orders, BANDS)
    verdict = result["verdicts"][0]
    assert verdict.openable is False
    assert verdict.matched == 2
    assert verdict.blockers


def test_orders_are_independent_and_urgent_flag_preserved():
    solver = make_solver()
    orders = [
        SpliceOrder("J1", "F1", 2),                    # 两件 F1，对得上
        SpliceOrder("J2", "F2", 2),                    # F2 只有一件，对不上
        SpliceOrder("J3", "F2", 1, urgent=True),       # 一件 F2，对得上
    ]
    result = evaluate_orders(solver, make_samples(), orders, BANDS)
    by_id = {v.order_id: v for v in result["verdicts"]}
    assert by_id["J1"].openable is True
    assert by_id["J3"].openable is True and by_id["J3"].urgent is True
    assert by_id["J2"].openable is False


def test_duplicate_order_ids_rejected():
    solver = make_solver()
    orders = [SpliceOrder("J1", "F1", 1), SpliceOrder("J1", "F2", 1)]
    with pytest.raises(SpliceError):
        evaluate_orders(solver, make_samples(), orders, BANDS)


def test_sample_referencing_unknown_ruler_rejected():
    solver = ZeroOffsetSolver([Ruler("RA", (0, 2))])
    samples = [Sample("x", "GHOST", 240.0)]
    with pytest.raises(SpliceError):
        evaluate_orders(solver, samples, [SpliceOrder("J1", "F1", 1)], BANDS)


def test_unique_solution_opens_matching_orders():
    solver = make_solver()
    solver.add_comparison(RulerComparison("RA", "RB", 0))
    # zRA=zRB；可行组合里仍多解，但样片在所有可行解下都稳定认族。
    orders = [SpliceOrder("J1", "F1", 2), SpliceOrder("J2", "F2", 1)]
    result = evaluate_orders(solver, make_samples(), orders, BANDS)
    assert {v.order_id for v in openable_orders(result["verdicts"])} == {"J1", "J2"}
