"""拼接单放行门控：写明族别，零差无解即停拼，整单对得上才开拼。

每张拼接单（:class:`SpliceOrder`）写明要哪个几何家族、需要几件，以及它是
急单还是占台的普通单。门控严格按题目口径执行：

1. 零差无解（求解器状态为 ``inconsistent``）——立即停拼，所有单都不开；
2. 零差有解但仍有歧义——只放行在"每一个可行零差组合"下都能整单对上的单，
   依赖某个尚未确定零差的尺的单必须继续等校准（保守口径，绝不凭猜测开拼）；
3. 有解且单内每一件都认入所要求的家族——整单对上，开拼；
   只要有一件对不上（游离、认入别族或家族冲突），整单不开。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from src.domain.arc_correction import CorrectedSample, FamilyBand, Sample, correct_and_classify
from src.domain.arc_offset import ZeroOffsetSolver


class SpliceError(ValueError):
    """拼接单或放行参数不合法。"""


@dataclass(frozen=True)
class SpliceOrder:
    order_id: str
    family: str
    quantity: int
    urgent: bool = False

    def __post_init__(self):
        if not self.order_id:
            raise SpliceError("order_id 不能为空。")
        if not self.family:
            raise SpliceError("拼接单必须写明要哪个族。")
        if int(self.quantity) < 1:
            raise SpliceError(f"拼接单 {self.order_id} 至少要一件。")
        object.__setattr__(self, "quantity", int(self.quantity))


@dataclass(frozen=True)
class OrderVerdict:
    order_id: str
    family: str
    quantity: int
    urgent: bool
    openable: bool
    matched: int
    blockers: tuple[str, ...]
    # 该单在哪些可行零差组合下可整单对上；全部组合都成立才允许放行
    robust_under_all_solutions: bool


def _samples_for_order(samples, order: SpliceOrder) -> list[Sample]:
    """一张单消费的候选样片：按编号稳定排序，保证结果可复现。"""
    return sorted(samples, key=lambda sample: sample.sample_id)


def _match_count(corrected: list[CorrectedSample], order: SpliceOrder) -> tuple[int, tuple[str, ...]]:
    blockers: list[str] = []
    matched = 0
    for sample in corrected:
        if sample.family == order.family:
            matched += 1
        elif not sample.matched_families:
            blockers.append(f"{sample.sample_id}:游离未认族")
        elif len(sample.matched_families) > 1:
            blockers.append(f"{sample.sample_id}:家族冲突{'/'.join(sample.matched_families)}")
        else:
            blockers.append(f"{sample.sample_id}:认入{sample.family}而非{order.family}")
    return matched, tuple(blockers)


def evaluate_orders(
    solver: ZeroOffsetSolver,
    samples,
    orders,
    bands: tuple[FamilyBand, ...],
) -> dict[str, object]:
    """在当前零差求解状态下评估全部拼接单。

    返回求解状态、可行零差组合，以及每张单的放行结论。零差无解时整体停拼。
    """
    samples = tuple(samples)
    orders = tuple(orders)
    ids = [order.order_id for order in orders]
    if len(set(ids)) != len(ids):
        raise SpliceError("拼接单编号必须唯一。")
    referenced = {sample.ruler_id for sample in samples}
    unknown = sorted(referenced - set(solver.rulers))
    if unknown:
        raise SpliceError(f"样片引用了未登记的弧尺：{', '.join(unknown)}")

    status = solver.status()
    solutions = solver.feasible_solutions() if status != "inconsistent" else []
    if status == "inconsistent" or not solutions:
        return {
            "status": "inconsistent",
            "halted": True,
            "solutions": [],
            "verdicts": [
                OrderVerdict(
                    order_id=order.order_id, family=order.family, quantity=order.quantity,
                    urgent=order.urgent, openable=False, matched=0,
                    blockers=("零差无解，停拼",), robust_under_all_solutions=False,
                )
                for order in orders
            ],
        }

    # 记录每张单在每个可行零差组合下能否整单对上，以及最近一次的明细。
    per_order_open: dict[str, list[bool]] = {order.order_id: [] for order in orders}
    per_order_detail: dict[str, tuple[int, tuple[str, ...]]] = {}
    corrected_by_solution: list[list[CorrectedSample]] = []
    for solution in solutions:
        corrected = correct_and_classify(samples, solution.values, bands)
        corrected_by_solution.append(corrected)
        by_ruler_pool = corrected  # 全部样片作为可领用候选池
        for order in orders:
            matched, blockers = _match_count(by_ruler_pool, order)
            per_order_open[order.order_id].append(matched >= order.quantity)
            per_order_detail[order.order_id] = (matched, blockers)

    verdicts: list[OrderVerdict] = []
    for order in orders:
        opens = per_order_open[order.order_id]
        robust = all(opens)
        matched, blockers = per_order_detail[order.order_id]
        openable = robust  # 仅当在每个可行零差组合下都整单对上才放行
        if openable:
            blockers = ()
        elif not blockers:
            blockers = (f"零差仍有歧义（{len(solutions)} 组可行解），该单无法保证整单对上",)
        verdicts.append(
            OrderVerdict(
                order_id=order.order_id, family=order.family, quantity=order.quantity,
                urgent=order.urgent, openable=openable, matched=matched,
                blockers=blockers, robust_under_all_solutions=robust,
            )
        )
    return {
        "status": status,
        "halted": False,
        "solutions": solutions,
        "verdicts": verdicts,
        "family_demand": dict(Counter(order.family for order in orders)),
    }


def openable_orders(verdicts) -> list[OrderVerdict]:
    return [verdict for verdict in verdicts if verdict.openable]
