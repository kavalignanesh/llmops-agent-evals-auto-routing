"""Run a deterministic tool-agent benchmark through the gateway policies."""

from __future__ import annotations

import argparse
import ast
import asyncio
import csv
import operator
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from .providers import ChatProvider, Completion, MockProvider, RuleBasedRouter
from .service import GatewayService
from .storage import SQLiteUsageStore


CATALOG = {
    "P001": {"price": 49.99, "stock": 12},
    "P002": {"price": 24.50, "stock": 30},
    "P003": {"price": 199.99, "stock": 5},
    "P004": {"price": 9.99, "stock": 50},
    "P005": {"price": 79.00, "stock": 8},
}


@dataclass(frozen=True)
class EvalTask:
    task_id: str
    prompt: str
    expected_answer: str
    expected_tools: tuple[str, ...]
    expected_tier: str
    max_steps: int = 3


@dataclass(frozen=True)
class AgentOutcome:
    answer: str
    tools_used: tuple[str, ...]
    steps: tuple[str, ...]


@dataclass(frozen=True)
class EvalCase:
    policy: str
    task_id: str
    prompt: str
    tier: str
    model: str
    answer: str
    tools_used: str
    step_count: int
    answer_correct: bool
    tool_use_correct: bool
    steps_correct: bool
    passed: bool
    estimated_cost_usd: float


@dataclass(frozen=True)
class BenchmarkSummary:
    policy: str
    passed: int
    total: int
    pass_rate_pct: float
    answer_accuracy_pct: float
    tool_accuracy_pct: float
    steps_accuracy_pct: float
    estimated_cost_usd: float
    average_steps: float


_NUMBER = r"\d+(?:\.\d+)?"
_CALCULATION = re.compile(
    rf"calculate\s+({_NUMBER}\s*[+\-*/]\s*{_NUMBER})",
    re.IGNORECASE,
)
_LOOKUP = re.compile(r"(price|stock)\s+for\s+(?:product\s+)?(P\d{3})", re.IGNORECASE)
_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_calculate(expression: str) -> float:
    """Evaluate arithmetic only; calls, names, and all other Python syntax are rejected."""
    try:
        root = ast.parse(expression, mode="eval").body
    except SyntaxError as error:
        raise ValueError("Invalid arithmetic expression.") from error

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, bool):
                raise ValueError("Boolean values are not supported.")
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            return _BINARY_OPERATORS[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](evaluate(node.operand))
        raise ValueError("Only basic arithmetic is supported by the calculator tool.")

    result = evaluate(root)
    if result != result or abs(result) == float("inf"):
        raise ValueError("The calculator result must be finite.")
    return result


def _format_number(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return f"{value:.4f}".rstrip("0").rstrip(".")


class ToolAgent:
    """Small deterministic agent that uses a calculator or product lookup tool."""

    def run(self, task: EvalTask, tier: str) -> AgentOutcome:
        steps = [f"Gateway selected the {tier} tier."]
        if task.expected_tier == "strong" and tier == "cheap":
            steps.append("The mock cheap tier stopped before using a tool.")
            return AgentOutcome("Unable to solve with the selected tier.", (), tuple(steps))

        calculation = _CALCULATION.search(task.prompt)
        if calculation:
            value = safe_calculate(calculation.group(1))
            steps.append(f"calculator({calculation.group(1)})")
            answer = _format_number(value)
            tools_used = ("calculator",)
        else:
            lookup = _LOOKUP.search(task.prompt)
            if not lookup:
                return AgentOutcome("No supported tool request was found.", (), tuple(steps))
            field, product_id = lookup.groups()
            product = CATALOG.get(product_id.upper())
            if product is None:
                return AgentOutcome("Product not found.", ("product_lookup",), tuple(steps))
            steps.append(f"product_lookup({product_id.upper()}, {field.lower()})")
            answer = (
                f"${product['price']:.2f}"
                if field.lower() == "price"
                else f"{product['stock']} units"
            )
            tools_used = ("product_lookup",)

        steps.append("Returned the tool result as the final answer.")
        return AgentOutcome(answer, tools_used, tuple(steps))


class FixedTierProvider:
    """Send benchmark traffic through one chosen mock model tier."""

    def __init__(self, provider: ChatProvider, tier: str) -> None:
        self.provider = provider
        self.tier = tier
        self.model_name = provider.model_name

    async def complete(self, messages: list[dict[str, str]]) -> Completion:
        completion = await self.provider.complete(messages)
        return Completion(
            model=completion.model,
            text=completion.text,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            estimated_cost_usd=completion.estimated_cost_usd,
            route=self.tier,
            route_reason=f"Benchmark policy: always {self.tier}",
        )


def build_tasks() -> tuple[EvalTask, ...]:
    tasks: list[EvalTask] = []
    easy_calculations = ((6, 7), (8, 9), (12, 4), (15, 3), (11, 11), (14, 5), (18, 2), (9, 13), (21, 4), (25, 4))
    for index, (left, right) in enumerate(easy_calculations, start=1):
        tasks.append(
            EvalTask(
                task_id=f"math-easy-{index:02d}",
                prompt=f"Calculate {left} * {right}.",
                expected_answer=str(left * right),
                expected_tools=("calculator",),
                expected_tier="cheap",
            )
        )

    lookup_requests = (
        ("price", "P001", "$49.99"),
        ("stock", "P002", "30 units"),
        ("price", "P003", "$199.99"),
        ("stock", "P004", "50 units"),
        ("price", "P005", "$79.00"),
    )
    for index, (field, product_id, answer) in enumerate(lookup_requests, start=1):
        tasks.append(
            EvalTask(
                task_id=f"lookup-easy-{index:02d}",
                prompt=f"Find the {field} for product {product_id}.",
                expected_answer=answer,
                expected_tools=("product_lookup",),
                expected_tier="cheap",
            )
        )

    hard_calculations = ((32, 17), (46, 23), (125, 16), (87, 34), (209, 15))
    for index, (left, right) in enumerate(hard_calculations, start=1):
        tasks.append(
            EvalTask(
                task_id=f"math-hard-{index:02d}",
                prompt=f"Analyze carefully: calculate {left} * {right} before answering.",
                expected_answer=str(left * right),
                expected_tools=("calculator",),
                expected_tier="strong",
            )
        )
    return tuple(tasks)


EVAL_TASKS = build_tasks()
POLICIES = ("always-cheap", "always-strong", "router")


def _normalized(text: str) -> str:
    return " ".join(text.strip().lower().split())


async def run_benchmark(policy: str, tasks: tuple[EvalTask, ...] = EVAL_TASKS) -> tuple[BenchmarkSummary, list[EvalCase]]:
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")

    cheap = MockProvider("mock-cheap", input_cost_per_million=0.5, output_cost_per_million=1.0)
    strong = MockProvider("mock-strong", input_cost_per_million=1.0, output_cost_per_million=2.0)
    if policy == "router":
        provider: ChatProvider = RuleBasedRouter(cheap, strong, max_retries=0)
    elif policy == "always-cheap":
        provider = FixedTierProvider(cheap, "cheap")
    else:
        provider = FixedTierProvider(strong, "strong")

    with tempfile.TemporaryDirectory(prefix="ai-gateway-eval-") as directory:
        store = SQLiteUsageStore(Path(directory) / "usage.db")
        gateway = GatewayService(provider, store)
        agent = ToolAgent()
        cases: list[EvalCase] = []

        for task in tasks:
            completion = await gateway.chat([{"role": "user", "content": task.prompt}])
            outcome = agent.run(task, completion.route)
            answer_correct = _normalized(outcome.answer) == _normalized(task.expected_answer)
            tool_use_correct = outcome.tools_used == task.expected_tools
            steps_correct = 1 <= len(outcome.steps) <= task.max_steps
            cases.append(
                EvalCase(
                    policy=policy,
                    task_id=task.task_id,
                    prompt=task.prompt,
                    tier=completion.route,
                    model=completion.model,
                    answer=outcome.answer,
                    tools_used=", ".join(outcome.tools_used),
                    step_count=len(outcome.steps),
                    answer_correct=answer_correct,
                    tool_use_correct=tool_use_correct,
                    steps_correct=steps_correct,
                    passed=answer_correct and tool_use_correct and steps_correct,
                    estimated_cost_usd=completion.estimated_cost_usd,
                )
            )

        usage = store.summary()

    passed = sum(case.passed for case in cases)
    total = len(cases)
    return (
        BenchmarkSummary(
            policy=policy,
            passed=passed,
            total=total,
            pass_rate_pct=round(100 * passed / total, 2) if total else 0.0,
            answer_accuracy_pct=round(100 * sum(case.answer_correct for case in cases) / total, 2)
            if total
            else 0.0,
            tool_accuracy_pct=round(100 * sum(case.tool_use_correct for case in cases) / total, 2)
            if total
            else 0.0,
            steps_accuracy_pct=round(100 * sum(case.steps_correct for case in cases) / total, 2)
            if total
            else 0.0,
            estimated_cost_usd=usage.estimated_cost_usd,
            average_steps=round(sum(case.step_count for case in cases) / total, 2) if total else 0.0,
        ),
        cases,
    )


async def run_all_benchmarks() -> tuple[list[BenchmarkSummary], list[EvalCase]]:
    summaries: list[BenchmarkSummary] = []
    cases: list[EvalCase] = []
    for policy in POLICIES:
        summary, policy_cases = await run_benchmark(policy)
        summaries.append(summary)
        cases.extend(policy_cases)
    return summaries, cases


def write_reports(
    summaries: list[BenchmarkSummary], cases: list[EvalCase], output_dir: str | Path
) -> tuple[Path, Path, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cases_path = output / "evaluation_results.csv"
    with cases_path.open("w", newline="", encoding="utf-8") as stream:
        fields = list(asdict(cases[0]).keys()) if cases else list(EvalCase.__dataclass_fields__)
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(case) for case in cases)

    summary_path = output / "evaluation_summary.md"
    lines = [
        "# Agent Evaluation Summary",
        "",
        "> Deterministic mock benchmark: the agent and model tiers are test doubles. Costs are illustrative, not vendor measurements.",
        "",
        f"Ran {len(EVAL_TASKS)} fixed tasks with calculator and product lookup tools under three gateway policies.",
        "",
        "| Policy | Passed | Pass rate | Answer accuracy | Tool accuracy | Step accuracy | Estimated cost (USD) | Average steps |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary.policy} | {summary.passed}/{summary.total} | {summary.pass_rate_pct:.1f}% "
            f"| {summary.answer_accuracy_pct:.1f}% | {summary.tool_accuracy_pct:.1f}% "
            f"| {summary.steps_accuracy_pct:.1f}% | ${summary.estimated_cost_usd:.8f} "
            f"| {summary.average_steps:.2f} |"
        )
    lines.extend(
        [
            "",
            "The router should preserve the mock strong-tier pass rate while sending straightforward tasks to the cheaper tier. Replace the mock providers and tool-agent test double before making claims about production model quality.",
            "",
        ]
    )
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chart_path = output / "evaluation_tradeoff.png"
    colors = {"always-cheap": "#537BA5", "always-strong": "#CC6677", "router": "#228833"}
    offsets = {"always-cheap": (8, -16), "always-strong": (8, -18), "router": (8, 7)}
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for summary in summaries:
        x_value = summary.estimated_cost_usd * 1_000_000
        axis.scatter(x_value, summary.pass_rate_pct, s=90, color=colors.get(summary.policy, "#4472C4"))
        axis.annotate(
            f"{summary.policy} ({summary.pass_rate_pct:.0f}%)",
            (x_value, summary.pass_rate_pct),
            xytext=offsets.get(summary.policy, (8, 8)),
            textcoords="offset points",
        )
    axis.set_title("Mock Agent Evaluation: Cost vs. Pass Rate")
    axis.set_xlabel("Estimated cost for 20 tasks (micro-USD)")
    axis.set_ylabel("Tasks passed (%)")
    axis.set_ylim(0, 108)
    axis.set_xlim(280, 700)
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(chart_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return cases_path, summary_path, chart_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare mock model-routing policies on fixed agent tasks.")
    parser.add_argument("--output", type=Path, default=Path("reports"), help="directory for evaluation reports")
    args = parser.parse_args(argv)
    summaries, cases = asyncio.run(run_all_benchmarks())
    cases_path, summary_path, chart_path = write_reports(summaries, cases, args.output)
    print(f"Evaluated {len(EVAL_TASKS)} tasks across {len(summaries)} policies.")
    for summary in summaries:
        print(
            f"{summary.policy}: {summary.pass_rate_pct:.1f}% pass rate, "
            f"estimated cost ${summary.estimated_cost_usd:.8f}"
        )
    print(f"Results: {cases_path}")
    print(f"Summary: {summary_path}")
    print(f"Chart: {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
