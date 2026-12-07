"""零差候选与对尺差分约束求解的单元测试。"""
import pytest

from src.domain.arc_offset import (
    Assignment,
    ConstraintError,
    OffsetError,
    Ruler,
    RulerComparison,
    ZeroOffsetSolver,
)


def test_ruler_dedupes_and_sorts_candidates():
    ruler = Ruler("A", (1, -1, 1, 0))
    assert ruler.zero_offsets == (-1, 0, 1)


def test_ruler_requires_candidate():
    with pytest.raises(OffsetError):
        Ruler("A", ())


def test_comparison_rejects_same_ruler():
    with pytest.raises(OffsetError):
        RulerComparison("A", "A", 0)


def test_integer_only_offsets():
    with pytest.raises(OffsetError):
        Ruler("A", (0.5,))
    with pytest.raises(OffsetError):
        RulerComparison("A", "B", 1.2)


def test_status_starts_unresolved():
    solver = ZeroOffsetSolver([Ruler("A", (-1, 0, 1)), Ruler("B", (-1, 0, 1))])
    assert solver.status() == "unresolved"
    assert solver.unique_solution() is None


def test_single_comparison_leaves_ambiguity():
    solver = ZeroOffsetSolver([Ruler("A", (-1, 0, 1)), Ruler("B", (-1, 0, 1))])
    status = solver.add_comparison(RulerComparison("A", "B", 1))
    assert status == "ambiguous"
    # zA - zB = 1，且都在 {-1,0,1}：(0,-1) 与 (1,0) 两组解。
    solutions = solver.feasible_solutions()
    assert len(solutions) == 2
    assert all(sol["A"] - sol["B"] == 1 for sol in solutions)
    assert solver.unique_solution() is None


def test_chain_of_comparisons_pins_unique_solution():
    solver = ZeroOffsetSolver([
        Ruler("A", (-1, 0, 1)),
        Ruler("B", (-1, 0, 1)),
        Ruler("C", (-1, 0, 1)),
    ])
    solver.add_comparison(RulerComparison("A", "B", 1))
    solver.add_comparison(RulerComparison("B", "C", 1))
    # zA=zB+1, zB=zC+1，候选内唯一可行：zC=-1,zB=0,zA=1
    assert solver.status() == "unique"
    solution = solver.unique_solution()
    assert solution == Assignment({"C": -1, "B": 0, "A": 1})


def test_late_comparison_narrows_then_pins():
    solver = ZeroOffsetSolver([
        Ruler("A", (-1, 0, 1)),
        Ruler("B", (-1, 0, 1)),
        Ruler("C", (-1, 0, 1)),
    ])
    solver.add_comparison(RulerComparison("A", "B", 1))
    assert solver.status() == "ambiguous"
    # 自洽的等价表述不会改变可行解数量。
    solver.add_comparison(RulerComparison("B", "A", -1))
    assert solver.status() == "ambiguous"
    # 迟到的对尺把 C 接入并补足约束，整盘收到唯一解。
    solver.add_comparison(RulerComparison("B", "C", 1))
    assert solver.status() == "unique"
    assert solver.unique_solution() == Assignment({"C": -1, "B": 0, "A": 1})


def test_contradictory_comparison_is_inconsistent_and_halted():
    solver = ZeroOffsetSolver([Ruler("A", (-1, 0, 1)), Ruler("B", (-1, 0, 1))])
    solver.add_comparison(RulerComparison("A", "B", 1))
    with pytest.raises(ConstraintError):
        solver.add_comparison(RulerComparison("A", "B", 0))
    assert solver.status() == "inconsistent"
    assert solver.feasible_solutions() == []
    # 进入无解后不能再并入约束。
    with pytest.raises(ConstraintError):
        solver.add_comparison(RulerComparison("A", "B", 1))


def test_candidate_incompatible_relation_is_inconsistent():
    # 两尺都只有候选 0，但对尺要求差值为 1，候选集合无法满足。
    solver = ZeroOffsetSolver([Ruler("A", (0,)), Ruler("B", (0,))])
    with pytest.raises(ConstraintError):
        solver.add_comparison(RulerComparison("A", "B", 1))
    assert solver.status() == "inconsistent"


def test_unknown_ruler_in_comparison_rejected():
    solver = ZeroOffsetSolver([Ruler("A", (0, 1))])
    with pytest.raises(ConstraintError):
        solver.add_comparison(RulerComparison("A", "Z", 0))


def test_duplicate_ruler_id_rejected():
    with pytest.raises(OffsetError):
        ZeroOffsetSolver([Ruler("A", (0,)), Ruler("A", (1,))])


def test_pinned_offsets_reports_partial_resolution():
    solver = ZeroOffsetSolver([
        Ruler("A", (-1, 0, 1)),
        Ruler("B", (-1, 0, 1)),
        Ruler("C", (0, 1)),
    ])
    solver.add_comparison(RulerComparison("A", "B", 1))
    pinned = solver.pinned_offsets()
    # A、B 仍有歧义；C 无约束但有两个候选，同样未夹住。
    assert pinned == {}
    solver.calibrate("C", 1)
    assert solver.pinned_offsets()["C"] == 1
    assert solver.is_ruler_pinned("C") is True
    assert solver.is_ruler_pinned("A") is False


def test_calibrate_narrows_component_and_pins_connected_rulers():
    solver = ZeroOffsetSolver([Ruler("A", (-1, 0, 1)), Ruler("B", (-1, 0, 1))])
    solver.add_comparison(RulerComparison("A", "B", 1))
    assert solver.status() == "ambiguous"
    value = solver.calibrate("A", 1)  # 量具室回读 zA=1 → zB=0
    assert value == 1
    assert solver.status() == "unique"
    assert solver.unique_solution() == Assignment({"A": 1, "B": 0})
    assert solver.calibrated == {"A": 1}


def test_calibrate_rejects_value_conflicting_with_constraints():
    solver = ZeroOffsetSolver([Ruler("A", (-1, 0, 1)), Ruler("B", (-1, 0, 1))])
    solver.add_comparison(RulerComparison("A", "B", 1))
    # zA=-1 会推出 zB=-2，不在 B 的候选内，与对尺约束矛盾。
    with pytest.raises(ConstraintError):
        solver.calibrate("A", -1)
    assert solver.status() == "ambiguous"  # 失败不破坏既有可行状态


def test_calibrate_is_idempotent_and_immutable():
    solver = ZeroOffsetSolver([Ruler("A", (0, 1))])
    assert solver.calibrate("A", 1) == 1
    assert solver.calibrate("A") == 1  # 幂等
    with pytest.raises(ConstraintError):
        solver.calibrate("A", 0)  # 送出不换


def test_separate_components_combine_independently():
    solver = ZeroOffsetSolver([
        Ruler("A", (0, 1)), Ruler("B", (0, 1)),
        Ruler("C", (0, 1)), Ruler("D", (0, 1)),
    ])
    solver.add_comparison(RulerComparison("A", "B", 1))  # 唯一：A=1,B=0
    # C/D 无约束：各 2 候选 → 4 组解，与 A/B 分量做笛卡尔积共 4 组。
    solutions = solver.feasible_solutions()
    assert len(solutions) == 4
    assert all(sol["A"] == 1 and sol["B"] == 0 for sol in solutions)
    assert solver.status() == "ambiguous"
