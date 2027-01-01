"""
Run a two-for-one split and a cash credit with synthetic quotes.

Run this file with a build containing EquitySettlement. Two clock alerts
separate settlement from the decision because timers precede simulation
modules at the same timestamp.

A failed settlement can restore cached balances and positions. Account
events already seen by subscribers cannot be withdrawn. Use the batch
acknowledgment to gate trading.
"""

from decimal import Decimal

from nautilus_trader.backtest import AccountAdjustmentOutcome
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.backtest import BacktestEngineConfig
from nautilus_trader.backtest import EquitySettlement
from nautilus_trader.backtest import SimulationModule
from nautilus_trader.backtest import SimulationModuleContext
from nautilus_trader.common import TimeEvent
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.model import AccountType
from nautilus_trader.model import Currency
from nautilus_trader.model import Equity
from nautilus_trader.model import InstrumentId
from nautilus_trader.model import Money
from nautilus_trader.model import OmsType
from nautilus_trader.model import OrderSide
from nautilus_trader.model import PositionAdjustmentType
from nautilus_trader.model import Price
from nautilus_trader.model import Quantity
from nautilus_trader.model import QuoteTick
from nautilus_trader.model import Symbol
from nautilus_trader.model import Venue
from nautilus_trader.trading import Strategy


HKD = Currency.from_str("HKD")
VENUE = Venue("SIM")
EQUITY = Equity(
    InstrumentId.from_str("ABC.SIM"),
    Symbol("ABC"),
    HKD,
    2,
    Price.from_str("0.01"),
    0,
    0,
    lot_size=Quantity.from_str("100"),
)


def quote(t: int, bid: str, ask: str) -> QuoteTick:
    """Build one top-of-book update at a nanosecond timestamp."""
    size = Quantity.from_str("1000")
    return QuoteTick(EQUITY.id, Price.from_str(bid), Price.from_str(ask), size, size, t, t)


class Split(SimulationModule):
    """Return one batch on the settlement tick."""

    applied: bool | None = None

    def process(self, ts_now: int, context: SimulationModuleContext) -> EquitySettlement | None:
        """Request the split only after the opening trade."""
        if ts_now != 2 or self.applied is not None:
            return None
        (position,) = context.positions
        assert position.signed_qty == 100
        assert position.avg_px_open == 20
        return EquitySettlement(ts_now, [(position.id, 100)], Money.from_str("5 HKD"))

    def acknowledge(self, outcomes: list[AccountAdjustmentOutcome]) -> None:
        """Block the decision if the batch failed."""
        (outcome,) = outcomes
        self.applied = outcome.applied
        if not outcome.applied:
            raise RuntimeError(outcome.error)


class RoundTrip(Strategy):
    """Buy before the split and sell only after the batch succeeds."""

    def __init__(self, split: Split) -> None:
        """Share the settlement outcome with the strategy."""
        super().__init__()
        self.split = split

    def on_start(self) -> None:
        """Schedule separate settlement and decision ticks."""
        self.subscribe_quotes(EQUITY.id)
        self.clock.set_time_alert_ns("settle", 2)
        self.clock.set_time_alert_ns("decide", 4)

    def on_quote(self, quote: QuoteTick) -> None:
        """Buy on the first quote."""
        if quote.ts_event == 1:
            self.submit_order(
                self.order_factory.market(EQUITY.id, OrderSide.BUY, Quantity.from_str("100"))
            )

    def on_time_event(self, event: TimeEvent) -> None:
        """Verify both changes before submitting the reduce-only exit."""
        if event.name == "settle":
            assert self.split.applied is None
            return
        if event.name != "decide" or not self.split.applied:
            return
        (position,) = self.cache.positions_open()
        assert position.signed_qty == 200
        assert position.avg_px_open == 10
        assert self.cache.account_for_venue(VENUE).balance_total(HKD) == Money.from_str("8005 HKD")
        self.submit_order(
            self.order_factory.market(
                EQUITY.id, OrderSide.SELL, position.quantity, reduce_only=True
            )
        )


def main() -> None:
    """Check both fills, the adjustment, realized profit and final cash."""
    split = Split()
    engine = BacktestEngine(BacktestEngineConfig(bypass_logging=True, run_analysis=False))
    try:
        engine.add_venue(
            venue=VENUE,
            oms_type=OmsType.NETTING,
            account_type=AccountType.CASH,
            starting_balances=[Money.from_str("10000 HKD")],
            base_currency=HKD,
            fee_model=MakerTakerFeeModel(maker_rate=Decimal(0), taker_rate=Decimal(0)),
            modules=[split],
        )
        engine.add_instrument(EQUITY)
        engine.add_strategy(RoundTrip(split))
        engine.add_data(
            [quote(1, "19.99", "20.00"), quote(3, "11.00", "11.01"), quote(5, "11.00", "11.01")]
        )
        engine.run()
        (position,) = engine.cache.positions()
        assert position.is_closed
        assert position.realized_pnl == Money.from_str("200 HKD")
        buy, sell = position.events()
        assert (buy.last_qty, buy.last_px) == (Quantity.from_str("100"), Price.from_str("20.00"))
        assert (sell.last_qty, sell.last_px) == (Quantity.from_str("200"), Price.from_str("11.00"))
        (adjustment,) = position.adjustments()
        assert adjustment.adjustment_type == PositionAdjustmentType.STOCK_SPLIT
        balance = engine.cache.account_for_venue(VENUE).balance_total(HKD)
        assert balance == Money.from_str("10205 HKD")
        print(f"Two fills, realized PnL {position.realized_pnl}, final balance {balance}")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
