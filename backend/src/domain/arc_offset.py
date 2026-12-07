"""弧尺零差的候选集合与对尺差分约束求解。

每把弧尺出厂时只能读出若干个可能的零差（:class:`Ruler` 的 ``zero_offsets``）。
一次"对尺"把两把尺靠在同一段标准弧上，读出的差值就是两把尺零差之差，
形成一条形如 ``z[a] - z[b] == delta`` 的差分约束。对尺记录可能晚到，
因此求解器必须支持增量加入约束，并在每次加入后区分三种状态：

* ``unresolved`` 还没有任何约束，每把尺仍保留全部候选；
* ``ambiguous``  约束自洽，但存在不止一组同时满足所有约束的零差取值；
* ``unique``     恰好只剩一组取值，零差被唯一确定；
* ``inconsistent`` 约束互相矛盾（或与某把尺的候选集合矛盾），零差无解。

零差与对尺差值都是整数（零位刻度的整格数），全程用整数运算，避免浮点误差。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.domain.numeric import integer


class OffsetError(ValueError):
    """零差候选或对尺差值不合法。"""


class ConstraintError(ValueError):
    """对尺约束与候选零差或既有约束矛盾，零差无解。"""


def _as_offset(value, label: str) -> int:
    try:
        return integer(value)
    except (TypeError, ValueError) as error:
        raise OffsetError(f"{label} 必须是整数零位格数。") from error


@dataclass(frozen=True)
class Ruler:
    """一把弧尺：编号与其可能的零差候选（去重后按升序保存）。"""

    ruler_id: str
    zero_offsets: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.ruler_id, str) or not self.ruler_id.strip():
            raise OffsetError("ruler_id 不能为空。")
        candidates = sorted({_as_offset(value, "零差候选") for value in self.zero_offsets})
        if not candidates:
            raise OffsetError(f"弧尺 {self.ruler_id} 至少需要一个零差候选。")
        object.__setattr__(self, "zero_offsets", tuple(candidates))


@dataclass(frozen=True)
class RulerComparison:
    """一次对尺记录：``z[left] - z[right] == delta``（可迟到）。"""

    left: str
    right: str
    delta: int

    def __post_init__(self):
        if not self.left or not self.right:
            raise OffsetError("对尺记录必须给出两把尺的编号。")
        if self.left == self.right:
            raise OffsetError("对尺记录必须针对两把不同的尺。")
        object.__setattr__(self, "delta", _as_offset(self.delta, "对尺差值"))


@dataclass(frozen=True)
class Assignment:
    """一组零差解：``ruler_id -> 零差``。"""

    values: dict[str, int]

    def __getitem__(self, ruler_id: str) -> int:
        return self.values[ruler_id]


@dataclass
class _Component:
    """并查集中的一个连通分量及其可行的相对坐标组合。"""

    members: list[str] = field(default_factory=list)
    # 每个成员相对分量根的偏移：z[member] = z[root] + relative[member]
    relative: dict[str, int] = field(default_factory=dict)
    # 可行的 (根零差, 各成员零差) 组合，每个元素是完整的成员->零差映射
    solutions: list[dict[str, int]] = field(default_factory=list)


class ZeroOffsetSolver:
    """增量维护弧尺零差候选与对尺差分约束的求解器。

    用法::

        solver = ZeroOffsetSolver([Ruler("A", (-1, 0, 1)), Ruler("B", (-1, 0, 1))])
        solver.add_comparison(RulerComparison("A", "B", 1))
        assert solver.status() == "ambiguous"
        solution = solver.unique_solution()  # 未唯一确定时返回 None
    """

    def __init__(self, rulers):
        indexed = {}
        for ruler in rulers:
            if not isinstance(ruler, Ruler):
                raise OffsetError("ZeroOffsetSolver 只接受 Ruler 实例。")
            if ruler.ruler_id in indexed:
                raise OffsetError(f"弧尺编号重复：{ruler.ruler_id}")
            indexed[ruler.ruler_id] = ruler
        self._rulers = indexed
        self._parent = {ruler_id: ruler_id for ruler_id in indexed}
        self._weight = {ruler_id: 0 for ruler_id in indexed}  # z[x] = z[root] + weight[x]
        self._comparisons: list[RulerComparison] = []
        self._calibrated: dict[str, int] = {}
        self._inconsistent = False

    @property
    def rulers(self) -> dict[str, Ruler]:
        return dict(self._rulers)

    @property
    def comparisons(self) -> tuple[RulerComparison, ...]:
        return tuple(self._comparisons)

    def _root(self, ruler_id: str) -> tuple[str, int]:
        """返回 (根, z[ruler_id] - z[root])，带路径压缩。"""
        if ruler_id not in self._parent:
            raise ConstraintError(f"未知弧尺：{ruler_id}")
        if self._parent[ruler_id] != ruler_id:
            parent = self._parent[ruler_id]
            root, root_weight = self._root(parent)
            self._parent[ruler_id] = root
            self._weight[ruler_id] += root_weight
        return self._parent[ruler_id], self._weight[ruler_id]

    def add_comparison(self, comparison: RulerComparison) -> str:
        """并入一条（可能迟到的）对尺记录，返回加入后的求解状态。"""
        if self._inconsistent:
            raise ConstraintError("零差已处于无解状态，不能再并入对尺记录。")
        if not isinstance(comparison, RulerComparison):
            raise OffsetError("只接受 RulerComparison 实例。")
        if comparison.left not in self._rulers or comparison.right not in self._rulers:
            raise ConstraintError("对尺记录引用了不存在的弧尺。")
        self._comparisons.append(comparison)

        left_root, left_weight = self._root(comparison.left)
        right_root, right_weight = self._root(comparison.right)
        # z[left] - z[right] = (z[lr]+lw) - (z[rr]+rw) = delta
        # 合并时令 lr 的父为 rr，则 z[lr] - z[rr] = delta - lw + rw
        if left_root == right_root:
            if left_weight - right_weight != comparison.delta:
                self._inconsistent = True
                raise ConstraintError(
                    f"对尺约束矛盾：{comparison.left} 与 {comparison.right} 的相对零差已确定为 "
                    f"{left_weight - right_weight}，新记录要求 {comparison.delta}。"
                )
        else:
            self._parent[left_root] = right_root
            self._weight[left_root] = comparison.delta - left_weight + right_weight
        # 合并后若该连通分量没有任何可行取值，同样判无解。
        self._refresh_components()
        return self.status()

    def _components(self) -> dict[str, _Component]:
        groups: dict[str, _Component] = {}
        for ruler_id in self._rulers:
            root, relative = self._root(ruler_id)
            component = groups.setdefault(root, _Component())
            component.members.append(ruler_id)
            component.relative[ruler_id] = relative
        for component in groups.values():
            component.members.sort()
        return groups

    def _component_solutions(self, component: _Component) -> list[dict[str, int]]:
        """枚举一个连通分量内同时满足候选集合与相对关系的完整取值。"""
        solutions: list[dict[str, int]] = []
        # 以排序后的第一个成员为锚点，枚举它的候选，再反推其余成员。
        anchor = component.members[0]
        anchor_offsets = set(self._rulers[anchor].zero_offsets)
        for anchor_value in anchor_offsets:
            assignment: dict[str, int] = {}
            for member in component.members:
                value = anchor_value + (component.relative[member] - component.relative[anchor])
                if value not in set(self._rulers[member].zero_offsets):
                    break
                assignment[member] = value
            else:
                solutions.append(assignment)
        return solutions

    def _refresh_components(self) -> None:
        for component in self._components().values():
            if not self._component_solutions(component):
                self._inconsistent = True
                names = ", ".join(component.members)
                raise ConstraintError(f"弧尺 {names} 的候选零差无法同时满足对尺约束，零差无解。")

    def feasible_solutions(self) -> list[Assignment]:
        """枚举全部满足候选集合与所有对尺约束的零差组合（各连通分量做笛卡尔积）。"""
        if self._inconsistent:
            return []
        combinations: list[Assignment] = []
        for component in self._components().values():
            solutions = self._component_solutions(component)
            if not solutions:
                return []
            if not combinations:
                combinations = [Assignment(dict(solution)) for solution in solutions]
            else:
                merged = []
                for base in combinations:
                    for solution in solutions:
                        merged.append(Assignment({**base.values, **solution}))
                combinations = merged
        return combinations

    def status(self) -> str:
        """返回 ``unresolved`` / ``ambiguous`` / ``unique`` / ``inconsistent``。"""
        if self._inconsistent:
            return "inconsistent"
        if not self._comparisons:
            return "unresolved"
        solutions = self.feasible_solutions()
        if not solutions:
            return "inconsistent"
        if len(solutions) == 1:
            return "unique"
        return "ambiguous"

    def unique_solution(self) -> Assignment | None:
        """零差被唯一确定时返回该组解，否则返回 ``None``（含无解）。"""
        if self.status() != "unique":
            return None
        return self.feasible_solutions()[0]

    def is_ruler_pinned(self, ruler_id: str) -> bool:
        """该尺的零差是否在所有可行解中都取同一个值（即使整盘仍有歧义）。"""
        solutions = self.feasible_solutions()
        if not solutions:
            return False
        values = {solution[ruler_id] for solution in solutions}
        return len(values) == 1

    def pinned_offsets(self) -> dict[str, int]:
        """返回已被约束唯一夹住的尺及其零差（其余仍有歧义的尺不在其中）。"""
        solutions = self.feasible_solutions()
        if not solutions:
            return {}
        result = {}
        for ruler_id in sorted(self._rulers):
            values = {solution[ruler_id] for solution in solutions}
            if len(values) == 1:
                result[ruler_id] = values.pop()
        return result

    @property
    def calibrated(self) -> dict[str, int]:
        """已送校并由量具室回读钉死的尺及其零差。"""
        return dict(self._calibrated)

    def calibrate(self, ruler_id: str, value: int | None = None) -> int:
        """送校回读：把一把尺的零差钉死为唯一真值。

        ``value`` 给定时必须是该尺的候选零差，且与已有对尺约束相容；不给定则在
        仍可行的候选中取最小值（演示用确定性回读）。已校准过的尺重复调用幂等返回。
        返回钉死后的零差。校准会通过收窄候选集合，把同一连通分量上的其它尺一并夹住。
        """
        if ruler_id not in self._rulers:
            raise ConstraintError(f"未知弧尺：{ruler_id}")
        if ruler_id in self._calibrated:
            if value is not None and self._calibrated[ruler_id] != value:
                raise ConstraintError(
                    f"弧尺 {ruler_id} 已校准为 {self._calibrated[ruler_id]}，不能改为 {value}（送出不换）。"
                )
            return self._calibrated[ruler_id]

        solutions = self.feasible_solutions()
        if not solutions:
            raise ConstraintError(f"零差已无解，无法校准弧尺 {ruler_id}。")
        feasible_values = sorted({solution[ruler_id] for solution in solutions})
        if value is None:
            value = feasible_values[0]
        value = _as_offset(value, "校准零差")
        if value not in set(self._rulers[ruler_id].zero_offsets):
            raise ConstraintError(f"校准值 {value} 不在弧尺 {ruler_id} 的候选零差内。")
        if value not in feasible_values:
            raise ConstraintError(
                f"校准值 {value} 与既有对尺约束矛盾（可行零差只剩 {feasible_values}），零差无解。"
            )
        # 收窄候选集合即等价于注入一条硬约束，连通分量上的相对关系会自动收窄。
        self._rulers[ruler_id] = Ruler(ruler_id, (value,))
        self._calibrated[ruler_id] = value
        self._refresh_components()
        return value
