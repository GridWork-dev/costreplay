"""The demo runs, tells the truth for other seeds too, and matches what the README shows."""

import re
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree

import pytest

from costreplay import calibration_error, demo

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_shows_the_real_output_and_chart(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    demo.main([])

    shown = re.search(r"```text\n(.*?)```", README, re.DOTALL)
    assert shown is not None
    assert shown[1] == capsys.readouterr().out
    assert (ROOT / "docs/demo.svg").read_bytes() == (tmp_path / "demo.svg").read_bytes()


def test_readme_example_runs_and_prints_what_it_says(capsys) -> None:
    example = re.search(r"```python\n(.*?)```", README, re.DOTALL)
    assert example is not None
    exec(compile(example[1], "README.md", "exec"), {})

    promised = re.findall(r"print\(.*\)  # (.*)", example[1])
    assert promised
    assert capsys.readouterr().out.splitlines() == promised


def test_readme_tells_the_truth_about_many_markets() -> None:
    markets = [demo.run(seed) for seed in range(demo.MARKETS)]
    beat = sum(m.scores["steady"].skill > 0 for m in markets)
    lost = sum(m.scores["overconfident"].skill < 0 for m in markets)
    gross = sum(m.trades[demo.FEE].gross_profit > 0 for m in markets)
    profitable = {fee: sum(m.trades[fee].net_profit > 0 for m in markets) for fee in demo.FEES}

    assert profitable == demo.markets_in_profit()
    readme = " ".join(README.split())
    assert (
        f"Over seeds 0 to 199, the steady forecast beat the base rate {beat} times and the "
        f"overconfident one lost to it {lost} times. The trades made money before costs in all "
        f"{gross} markets. After costs, {profitable[0.001]} were still in profit with a 0.10% fee "
        f"and {profitable[0.0005]} with a 0.05% fee."
    ) in readme


def test_readme_tells_the_truth_about_the_two_fees() -> None:
    trades = demo.run(seed=0).trades

    assert f"ends with a loss of ${-trades[0.001].net_profit:,.0f}." in README
    assert f"ends slightly up, by ${trades[0.0005].net_profit:,.0f}." in README


def test_readme_caption_under_the_chart_is_true() -> None:
    market = demo.run(seed=0)
    sim, trades = market.simulation, market.trades
    right = {
        name: fmean((p > 0.5) == rose for p, rose in zip(said, sim.went_up, strict=True))
        for name, said in market.forecasts.items()
    }
    sure = [rose for p, rose in zip(sim.overconfident, sim.went_up, strict=True) if p >= 0.8]
    before = demo.CAPITAL + trades[demo.FEE].gross_profit
    after = {fee: demo.CAPITAL + trades[fee].net_profit for fee in demo.FEES}

    assert f"{right['steady']:.0%}" == f"{right['overconfident']:.0%}"
    assert f"are right {right['steady']:.0%} of the time." in README
    assert f"the price rose on only {fmean(sure):.0%} of those days." in README
    assert (
        f"turn ${demo.CAPITAL:,.0f} into ${before:,.0f} before costs, ${after[0.0005]:,.0f} after "
        f"costs with a 0.05% fee, and ${after[0.001]:,.0f} after costs with a 0.10% fee."
    ) in README


def test_a_lower_fee_changes_nothing_but_the_fee() -> None:
    low, high = (demo.run(seed=3).trades[fee] for fee in (0.0005, 0.001))

    assert low.gross_profit == high.gross_profit
    assert low.spread == high.spread
    assert low.funding == high.funding
    assert low.fees == pytest.approx(high.fees / 2)


def test_printed_assumptions_are_the_ones_used() -> None:
    printed = demo.report(demo.run(seed=0), seed=0)
    sim = demo.simulate(seed=1, days=50_000)
    moves = [abs(end / start - 1) for start, end in pairwise(sim.prices)]
    likelier_side_won = fmean(
        (p > 0.5) == rose for p, rose in zip(sim.steady, sim.went_up, strict=True)
    )

    assert f"moves {fmean(moves):.1%} a day on average" in printed
    assert f"wins about {likelier_side_won:.0%} of days" in printed
    assert f"funding, on average {fmean(sim.funding_rates):.2%} a day" in printed


def test_the_simulation_does_what_it_says() -> None:
    sim = demo.simulate(seed=1, days=50_000)

    assert calibration_error(sim.steady, sim.went_up) < 0.01
    assert calibration_error(sim.overconfident, sim.went_up) > 0.1
    assert [p > 0.5 for p in sim.steady] == [p > 0.5 for p in sim.overconfident]
    assert fmean(sim.funding_rates) == pytest.approx(demo.FUNDING_RATE, rel=0.02)
    rises = [end > start for start, end in pairwise(sim.prices)]
    assert rises == sim.went_up


def test_another_seed_gives_another_market(capsys, tmp_path) -> None:
    chart = tmp_path / "other.svg"
    demo.main(["--seed", "7", "--chart", str(chart)])

    printed = capsys.readouterr().out
    assert "seed 7" in printed
    assert printed not in README
    ElementTree.parse(chart)


def test_the_module_runs_as_a_command(tmp_path) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "costreplay", "--chart", "made.svg"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "Costs decide it" in done.stdout
    assert (tmp_path / "made.svg").exists()
