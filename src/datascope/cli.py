"""Rich CLI interface for DataScope-MAS (init, scenarios, inject, ask, patrol, benchmark, serve)."""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from datascope.agents.graph import DataTroubleshootingOrchestrator
from datascope.core.models import TraceEvent
from datascope.patrol.engine import DailyPatrolEngine
from datascope.simulator.engine import BigDataSimulator
from datascope.simulator.scenarios import FAULT_SCENARIOS

console = Console()


def cmd_init() -> None:
    sim = BigDataSimulator()
    state = sim.reset_healthy_environment()
    console.print(
        Panel.fit(
            f"模拟大数据环境初始化完成！\n"
            f"时间点: [cyan]{state['current_hour']}[/cyan] | 状态: [green]{state['active_scenario']}[/green]",
            title="DataScope-MAS Simulator",
        )
    )


def cmd_scenarios() -> None:
    table = Table(title="混沌故障注入场景清单 (11类故障 + 健康基线)")
    table.add_column("Scenario ID", style="cyan", no_wrap=True)
    table.add_column("Layer", style="magenta")
    table.add_column("名称", style="bold")
    table.add_column("示例排查提问")
    for s in FAULT_SCENARIOS.values():
        table.add_row(s.id, s.layer, s.name, s.sample_query)
    console.print(table)


def cmd_inject(scenario_id: str) -> None:
    sim = BigDataSimulator()
    state = sim.inject_scenario(scenario_id, reset_first=True)
    spec = FAULT_SCENARIOS[scenario_id]
    console.print(
        Panel.fit(
            f"已注入场景: [bold red]{spec.id}[/bold red] ({spec.name})\n"
            f"说明: {spec.description}\n"
            f"推荐测试命令:\n  [green]datascope ask \"{spec.sample_query}\"[/green]\n"
            f"当前时间点: {state['current_hour']}",
            title="Chaos Fault Injection",
        )
    )


def cmd_ask(query: str) -> None:
    orchestrator = DataTroubleshootingOrchestrator()
    console.print(Panel.fit(f"[bold]排查问题:[/bold] {query}", title="DataScope-MAS Multi-Agent RCA"))

    def on_event(ev: TraceEvent) -> None:
        color = {"tool_call": "green", "decision": "yellow", "llm_call": "magenta"}.get(
            ev.event_type, "cyan"
        )
        console.print(
            f"  [{color}]\\[#{ev.step:02d} {ev.node}][/{color}] {ev.message} "
            f"[dim]({ev.latency_ms:.1f}ms)[/dim]"
        )

    report = orchestrator.diagnose(query, on_event=on_event)
    console.print()
    console.print(Panel(Markdown(report.to_markdown()), title=f"RCA Report ({report.incident_id})"))


def cmd_patrol() -> None:
    patrol = DailyPatrolEngine()
    report = patrol.run_patrol()
    console.print(
        Panel.fit(
            f"巡检ID: [cyan]{report.patrol_id}[/cyan] | 分区: {report.target_date} / {report.target_hour}\n"
            f"扫描表数: {report.total_tables_checked} | 健康: [green]{report.healthy_tables_count}[/green] | "
            f"异常: [red]{report.anomalous_tables_count}[/red] | "
            f"收敛后事件数: [bold yellow]{report.converged_incidents_count}[/bold yellow] | "
            f"告警收敛率: [bold cyan]{report.alert_convergence_ratio * 100:.1f}%[/bold cyan] | "
            f"Stage1 LLM调用: [green]{report.stage1_llm_calls}[/green]\n"
            f"摘要: {report.summary}",
            title="Daily Patrol & Alert Convergence Report",
        )
    )

    tbl = Table(title="Web 特性表健康扫描明细")
    tbl.add_column("特性", style="cyan")
    tbl.add_column("Web表", style="bold")
    tbl.add_column("分区")
    tbl.add_column("当前行数", justify="right")
    tbl.add_column("基线均值", justify="right")
    tbl.add_column("站点覆盖")
    tbl.add_column("状态")
    tbl.add_column("异常说明")
    for c in report.table_checks:
        st = "[green]healthy[/green]" if c.status == "healthy" else "[red]anomaly[/red]"
        tbl.add_row(
            c.feature_id,
            c.table_name,
            c.partition_key,
            str(c.row_count),
            f"{c.baseline_mean:.0f}",
            f"{c.active_sites}/{c.expected_sites}",
            st,
            "; ".join(c.anomaly_reasons) or "-",
        )
    console.print(tbl)


def cmd_serve(host: str, port: int) -> None:
    import uvicorn

    console.print(f"[bold green]Starting DataScope-MAS Control Center at http://{host}:{port}[/bold green]")
    uvicorn.run("datascope.api.app:app", host=host, port=port, reload=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="datascope",
        description="DataScope-MAS: 大数据全链路多智能体排障与巡检 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="初始化健康状态模拟大数据平台")
    sub.add_parser("scenarios", help="查看全部 11 类混沌故障场景")

    p_inj = sub.add_parser("inject", help="向模拟平台注入指定故障场景")
    p_inj.add_argument("scenario_id", choices=list(FAULT_SCENARIOS.keys()))

    p_ask = sub.add_parser("ask", help="自然语言触发多智能体根因排查")
    p_ask.add_argument("query", type=str)

    sub.add_parser("patrol", help="立即执行每日巡检与血缘告警收敛")

    p_srv = sub.add_parser("serve", help="启动 FastAPI + Web 控制台服务")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.command == "init":
        cmd_init()
    elif args.command == "scenarios":
        cmd_scenarios()
    elif args.command == "inject":
        cmd_inject(args.scenario_id)
    elif args.command == "ask":
        cmd_ask(args.query)
    elif args.command == "patrol":
        cmd_patrol()
    elif args.command == "serve":
        cmd_serve(args.host, args.port)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
