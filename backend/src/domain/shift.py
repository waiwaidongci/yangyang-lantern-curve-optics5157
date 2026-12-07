"""按班次送校弧尺的排程：一班一校、甲乙配额、出门前重选、送出不换。

规则口径（与交接说明逐条对应）：

* 一班只送校一把尺。校甲（A 尺）一次校准能"定"一张急单，校乙（B 尺）一次
  校准能"定"三张占台的普通单；选尺必须给出缘由。
* 对尺记录可能与"送校"并发到达。在该班"出门"之前到达的对尺，允许据此重新
  挑选一把更能消歧的尺；一旦尺子已经送出（出门），本班不再更换，迟到的对尺
  只能留给下一班（:meth:`ShiftScheduler.hold_late`）。
* 校准一把尺会把它的零差从候选集合钉死为唯一真值（模拟量具室回读结果），
  随后重新评估全部拼接单。
* "定"受配额约束：校准让单变为可开（eligible）后，A 校准每班最多兑现 1 张
  急单、B 校准每班最多兑现 3 张普通单；本校准额度内放不下的可开单顺延到后续
  班次，累计额度可继续兑现。
* 每个班次结束回读：校准了哪把尺、为什么选它、当前零差求解状态、本班新开了
  哪些急单/普通单、可开但排队等额度的单，以及仍因零差/认族受阻的单。
"""
from __future__ import annotations

from dataclasses import dataclass

from src.domain.arc_correction import FamilyBand, Sample, correct_and_classify
from src.domain.arc_offset import RulerComparison, ZeroOffsetSolver
from src.domain.splice import SpliceOrder, evaluate_orders


class ShiftError(ValueError):
    """班次排程的输入或状态不合法。"""


@dataclass(frozen=True)
class RulerKind:
    ruler_id: str
    kind: str  # "A" 校甲：定急单；"B" 校乙：定占台普通单

    def __post_init__(self):
        if self.kind not in ("A", "B"):
            raise ShiftError(f"未知尺种 {self.kind}，只能是 A（校甲）或 B（校乙）。")
        if not self.ruler_id:
            raise ShiftError("ruler_id 不能为空。")


@dataclass(frozen=True)
class ShiftEvent:
    """一个班次内、出门时刻之前到达的事件（对尺记录）。"""

    shift: int
    comparisons: tuple[RulerComparison, ...] = ()


@dataclass
class ShiftReadback:
    shift: int
    calibrated_ruler: str | None
    ruler_kind: str | None
    reason: str
    late_comparisons_held: tuple[RulerComparison, ...]
    status: str
    # 本班在配额内实际"定"下（放行）的单
    newly_open_urgent: tuple[str, ...]
    newly_open_normal: tuple[str, ...]
    # 已经整单对得上、但本校准额度不够而排队等后续班次的单
    eligible_waiting: tuple[str, ...]
    # 仍因零差歧义/无解或认族不足而开不了的单
    blocked_orders: tuple[str, ...]
    # 截至本班累计已放行的单
    open_orders: tuple[str, ...]
    quota_urgent_remaining: int
    quota_normal_remaining: int


class ShiftScheduler:
    """逐班推进送校，维护求解器、已送校集合与拼接单放行状态。"""

    # 每次校准为本类单新增的兑现额度
    CALIBRATION_QUOTA = {"A": {"urgent": 1, "normal": 0}, "B": {"urgent": 0, "normal": 3}}

    def __init__(self, solver: ZeroOffsetSolver, kinds, samples, orders, bands):
        self.solver = solver
        self.kinds = {kind.ruler_id: kind.kind for kind in kinds}
        unknown = sorted(set(self.kinds) - set(solver.rulers))
        if unknown:
            raise ShiftError(f"尺种表引用了未登记的弧尺：{', '.join(unknown)}")
        self.samples = tuple(samples)
        self.orders = tuple(orders)
        if len({order.order_id for order in orders}) != len(orders):
            raise ShiftError("拼接单编号必须唯一。")
        self.bands = tuple(bands)
        self.calibrated: set[str] = set()
        self.confirmed: set[str] = set()          # 已"定"（放行）的单
        self.quota = {"urgent": 0, "normal": 0}   # 累计未用兑现额度
        self.readbacks: list[ShiftReadback] = []
        # 出门之后才到达、需要留到下一班处理的对尺记录。
        self._held_comparisons: list[RulerComparison] = []

    # ---- 对尺与送校并发 -------------------------------------------------
    def ingest_comparisons(self, comparisons) -> None:
        """在出门前并入对尺记录；矛盾的记录会让零差进入无解状态。"""
        for comparison in comparisons:
            self.solver.add_comparison(comparison)

    def hold_late(self, comparison: RulerComparison) -> None:
        """尺子已送出后才到的对尺：不换尺，留到下一班处理（已经送出的不换）。"""
        self._held_comparisons.append(comparison)

    def _ambiguous_rulers(self) -> list[str]:
        return sorted(
            ruler_id for ruler_id in self.solver.rulers
            if ruler_id not in self.calibrated and not self.solver.is_ruler_pinned(ruler_id)
        )

    def _evaluate(self):
        result = evaluate_orders(self.solver, self.samples, self.orders, self.bands)
        return result["status"], list(result["verdicts"])

    def _simulate_pin(self, ruler_id: str) -> set[str] | None:
        """在不改动主求解器的前提下，模拟把某尺零差钉死后可整单对上的单集合。"""
        solutions = self.solver.feasible_solutions()
        if not solutions:
            return None
        pinned_values = {solution[ruler_id] for solution in solutions}
        if len(pinned_values) == 1:
            # 已被对尺夹住，校准不带来新信息。
            return {v.order_id for v in self._evaluate()[1] if v.openable}
        chosen = sorted(pinned_values)[0]
        filtered = [solution for solution in solutions if solution[ruler_id] == chosen]
        openable: set[str] = set()
        for order in self.orders:
            robust = True
            for solution in filtered:
                corrected = correct_and_classify(self.samples, solution.values, self.bands)
                matched = sum(1 for sample in corrected if sample.family == order.family)
                if matched < order.quantity:
                    robust = False
                    break
            if robust:
                openable.add(order.order_id)
        return openable

    def choose_ruler(self) -> tuple[str | None, str]:
        """出门前选尺：优先选能消歧且能解锁最多在等单的尺，并讲明缘由。"""
        status = self.solver.status()
        if status == "inconsistent":
            return None, "零差已无解，停拼，本班不送校。"
        candidates = self._ambiguous_rulers()
        if not candidates:
            return None, "全部弧尺零差均已确定，无需再送校。"

        urgent_waiting = {o.order_id for o in self.orders if o.urgent and o.order_id not in self.confirmed}
        normal_waiting = {o.order_id for o in self.orders if not o.urgent and o.order_id not in self.confirmed}

        def score(ruler_id: str):
            kind = self.kinds.get(ruler_id)
            simulated = self._simulate_pin(ruler_id)
            opens = set() if simulated is None else simulated
            urgent_gain = len(opens & urgent_waiting)
            normal_gain = len(opens & normal_waiting)
            # 配额上限：校甲一次最多兑现 1 张急单，校乙一次最多 3 张普通单。
            if kind == "A":
                urgent_gain = min(urgent_gain, self.CALIBRATION_QUOTA["A"]["urgent"])
                normal_gain = 0
            elif kind == "B":
                normal_gain = min(normal_gain, self.CALIBRATION_QUOTA["B"]["normal"])
                urgent_gain = 0
            # 该尺确实仍有歧义（能解疑）；再按急单、普通单收益排序，编号兜底保证确定性。
            return (1, urgent_gain, normal_gain)

        # 收益高者优先；同收益按编号升序稳定择一（min 配合取负的收益元组）。
        best = min(candidates, key=lambda r: (tuple(-x for x in score(r)), r))
        best_score = score(best)
        kind = self.kinds.get(best, "?")
        if best_score[1] == 0 and best_score[2] == 0:
            return best, (
                f"暂无尺能直接解锁在等单；{best}（{kind}尺）仍有零差歧义，先送校消歧，"
                "为后续拼接单确定零差。"
            )
        return best, (
            f"选 {best}（{kind}尺）：它仍有零差歧义、校准即可解疑，且在候选尺中可解锁的"
            f"在等单最多（急单 {best_score[1]} 张、普通单 {best_score[2]} 张，符合"
            f"校甲定1急单/校乙定3普通单的配额）。"
        )

    def calibrate(self, ruler_id: str) -> int:
        """量具室回读：把该尺零差钉死为唯一真值，返回校准零差（送出不换）。"""
        if ruler_id in self.calibrated:
            return self.solver.calibrated[ruler_id]
        value = self.solver.calibrate(ruler_id)
        self.calibrated.add(ruler_id)
        kind = self.kinds.get(ruler_id)
        if kind in self.CALIBRATION_QUOTA:
            self.quota["urgent"] += self.CALIBRATION_QUOTA[kind]["urgent"]
            self.quota["normal"] += self.CALIBRATION_QUOTA[kind]["normal"]
        return value

    def run_shift(self, shift: int, incoming_comparisons=()) -> ShiftReadback:
        """推进一个班次：出门前并入对尺→（可）重选→送校→校准后回读。"""
        # 1. 先消化上一班留在门外的对尺，再并入本班出门前到达的；此刻重选仍来得及。
        pending = [*self._held_comparisons, *incoming_comparisons]
        held_now = tuple(self._held_comparisons)
        self._held_comparisons = []
        try:
            self.ingest_comparisons(pending)
        except Exception as error:  # 对尺矛盾 → 零差无解，停拼回读
            _, verdicts = self._evaluate()
            return self._readback(shift, None, None, f"对尺约束导致零差无解，停拼（{error}）。", held_now, verdicts)

        # 2. 出门前基于全部已到对尺选尺（选的是当下最能解疑的尺）。
        ruler_id, reason = self.choose_ruler()
        kind = None
        if ruler_id is not None:
            self.calibrate(ruler_id)  # 3. 送出即不换；迟到对尺只能 hold_late 到下班
            kind = self.kinds.get(ruler_id)

        # 4. 校准后重新评估并按配额兑现，回读能开的单。
        _, verdicts = self._evaluate()
        return self._readback(shift, ruler_id, kind, reason, held_now, verdicts)

    def _readback(self, shift, ruler_id, kind, reason, late_held, verdicts) -> ShiftReadback:
        eligible = {v.order_id: v for v in verdicts if v.openable}
        # 仅在可开的单里、按编号确定性地消耗对应额度；已确认的不重复占用。
        pending_urgent = sorted(
            o.order_id for o in self.orders
            if o.urgent and o.order_id in eligible and o.order_id not in self.confirmed
        )
        pending_normal = sorted(
            o.order_id for o in self.orders
            if not o.urgent and o.order_id in eligible and o.order_id not in self.confirmed
        )
        new_urgent: list[str] = []
        while pending_urgent and self.quota["urgent"] > 0:
            new_urgent.append(pending_urgent.pop(0))
            self.quota["urgent"] -= 1
        new_normal: list[str] = []
        while pending_normal and self.quota["normal"] > 0:
            new_normal.append(pending_normal.pop(0))
            self.quota["normal"] -= 1
        self.confirmed.update(new_urgent)
        self.confirmed.update(new_normal)

        eligible_waiting = tuple(sorted(pending_urgent + pending_normal))
        blocked = tuple(v.order_id for v in verdicts if v.order_id not in self.confirmed and v.order_id not in eligible)
        readback = ShiftReadback(
            shift=shift, calibrated_ruler=ruler_id, ruler_kind=kind, reason=reason,
            late_comparisons_held=late_held, status=self.solver.status(),
            newly_open_urgent=tuple(new_urgent), newly_open_normal=tuple(new_normal),
            eligible_waiting=eligible_waiting, blocked_orders=blocked,
            open_orders=tuple(sorted(self.confirmed)),
            quota_urgent_remaining=self.quota["urgent"], quota_normal_remaining=self.quota["normal"],
        )
        self.readbacks.append(readback)
        return readback
