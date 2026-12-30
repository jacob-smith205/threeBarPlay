"""Central configuration for IBKR access, scanner rules, and scheduled runs.

Keeping adjustable values here makes it easier to change scanner behavior
without editing the data and ranking logic in several different modules.
"""

import os
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TICKERS_FILE = PROJECT_ROOT / "tickers.txt"

# CSV output is grouped by trading date so the project directory does not fill
# up with daily scanner, setup, futures, flag, ORB, outcome, and paper-plan files.
USE_DAILY_OUTPUT_FOLDERS = True
DAILY_OUTPUT_FOLDER_PREFIX = "data"

# Change this to 20 later if you want the 9:25 AM premarket process to keep
# a larger final watchlist before the setup monitor starts watching after open.
FINAL_WATCHLIST_SIZE = 15
CANDIDATE_POOL_SIZE = 60

# Paper trade planning is evaluation-only. These values size hypothetical stock
# plans after a valid setup signal is detected; they do not enable order entry.
ACCOUNT_SIZE = 10000
RISK_PERCENT_PER_TRADE = 0.01
USE_IBKR_ACCOUNT_SIZE = True
ACCOUNT_SIZE_FALLBACK = 10000
ACCOUNT_SIZE_TAG = "NetLiquidation"
STOCK_BUYING_POWER_TAG = "BuyingPower"
USE_MAX_DOLLAR_RISK_CAP = False
MAX_DOLLAR_RISK_PER_TRADE = 500
USE_MAX_SHARE_SIZE_CAP = True
MAX_EQUITY_SHARES_PER_TRADE = 500
ENABLE_STOCK_NOTIONAL_CAP = True
STOCK_MAX_NOTIONAL_MULTIPLE_OF_NET_LIQ = 1.0
STOCK_BUYING_POWER_UTILIZATION = 0.90
TARGET_R_MULTIPLE = 1.5
ENABLE_PAPER_TRADE_PLANNING = True
ENABLE_PAPER_ORDER_PLACEMENT = False

# Bull/Bear Flag monitoring is signal-only and isolated from the existing
# 3-Bar / 4-Bar Play detector and paper trade planner.
ENABLE_FLAG_MONITORING = True
FLAG_TIMEFRAME = "5 mins"
FLAG_MIN_POLE_BARS = 2
FLAG_MAX_POLE_BARS = 4
FLAG_MIN_FLAG_BARS = 3
FLAG_MAX_FLAG_BARS = 8
FLAG_MIN_POLE_ATR_MULTIPLE = 1.5
FLAG_IDEAL_MIN_RETRACEMENT = 0.20
FLAG_IDEAL_MAX_RETRACEMENT = 0.50
FLAG_MAX_RETRACEMENT = 0.60
FLAG_REQUIRE_VWAP_ALIGNMENT = True
FLAG_REQUIRE_EMA_ALIGNMENT = True
FLAG_REQUIRE_BREAKOUT_CLOSE = True
FLAG_BREAKOUT_CLOSE_STRENGTH_PERCENT = 0.25
FLAG_REQUIRE_VOLUME_FADE = True
FLAG_REQUIRE_BREAKOUT_VOLUME_EXPANSION = True
FLAG_MIN_RR = 1.5
FLAG_MAX_EXTENSION_FROM_VWAP_ATR = 3.0
FLAG_MAX_RISK_ATR_MULTIPLE = 2.5
FLAG_OUTCOME_R_LEVELS = (1.5, 2.0)

# Futures monitoring is signal-only in this phase. It analyzes momentum and
# detects setups, but it does not create futures trade plans or orders.
ENABLE_FUTURES_MONITORING = True
ENABLE_FUTURES_ORDER_PLACEMENT = False
ENABLE_FUTURES_PAPER_TRADING = False
FUTURES_SYMBOLS = [
    "MES",
    "MNQ",
    "M2K",
    "MYM",
]
# Automatic quarterly selection is the default. A manual pin still expires.
USE_CONFIGURED_FUTURES_CONTRACT_MONTH = False
FUTURES_CONTRACT_MONTH = "202612"
FUTURES_EXCHANGE_BY_SYMBOL = {
    "MES": "CME",
    "MNQ": "CME",
    "M2K": "CME",
    "MYM": "CBOT",
}
FUTURES_POINT_VALUES = {
    "MES": 5,
    "MNQ": 2,
    "M2K": 5,
    "MYM": 0.5,
}
# Used only when IBKR contract details do not provide minTick. Broker contract
# metadata remains authoritative whenever it is available.
FUTURES_MIN_TICK_BY_SYMBOL = {
    "MES": 0.25,
    "MNQ": 0.25,
    "M2K": 0.10,
    "MYM": 1.00,
}
FUTURES_MONITOR_START_TIME = "09:30"
FUTURES_MONITOR_END_TIME = "12:00"
FUTURES_MONITOR_BAR_SIZE = "5 mins"
FUTURES_MONITOR_DURATION = "2 D"
# Broker-paper execution must never react to delayed candles. The separate
# stock setup monitor retains its own delayed-data switch below.
FUTURES_USE_DELAYED_DATA_TEST_MODE = False
FUTURES_DELAYED_DATA_MINUTES = 15

# Futures Opening Range Breakout keeps signal generation and simulation intact.
# A separate fail-closed service may execute only MES/M2K in the expected IBKR
# PAPER account; every other strategy and symbol remains research-only.
ENABLE_FUTURES_ORB_MONITORING = True
FUTURES_ORB_SIGNAL_ONLY = False
# All four contracts remain in the research universe. Paper eligibility is a
# separate manual decision so a WATCH/research status cannot enable a symbol.
FUTURES_ORB_RESEARCH_SYMBOLS = [
    "MES",
    "MNQ",
    "M2K",
    "MYM",
]
FUTURES_ORB_PAPER_ACTIVE_SYMBOLS = ["MES", "M2K"]
# Backward-compatible aliases used by existing monitor/reporting code.
FUTURES_ORB_SYMBOLS = FUTURES_ORB_RESEARCH_SYMBOLS
FUTURES_ORB_WINDOWS_MINUTES = [15, 20, 25]
FUTURES_ORB_SESSION_START = "09:30"
FUTURES_ORB_ENTRY_TIMEFRAME = "2 mins"
FUTURES_ORB_REQUIRE_CLOSE_OUTSIDE_RANGE = True
FUTURES_ORB_REQUIRE_MOMENTUM_ALIGNMENT = True
FUTURES_ORB_ALLOW_NEUTRAL_MOMENTUM = False
FUTURES_ORB_MIN_RANGE_ATR_MULTIPLE = 0.5
FUTURES_ORB_MAX_RANGE_ATR_MULTIPLE = 4.0
FUTURES_ORB_MAX_ENTRY_EXTENSION_ATR = 0.75
FUTURES_ORB_BREAKOUT_CLOSE_STRENGTH_PERCENT = 0.25
FUTURES_ORB_ATR_PERIOD = 14
FUTURES_ORB_STOP_ATR_MULTIPLES = [1.5, 2.0]
FUTURES_ORB_TARGET_R_LEVELS = [1.0, 1.5, 2.0]
FUTURES_ORB_OUTCOME_END_TIME = "12:16"
FUTURES_ORB_DEDUPE_ENABLED = True
FUTURES_ORB_RISK_DOLLARS_PER_TRADE = 200
FUTURES_ORB_INCLUDE_SIZING_COLUMNS = True
FUTURES_ORB_PARTIAL_PROFIT_PERCENT = 0.50
ENABLE_FUTURES_ORB_PAPER_PLANNING = True
ENABLE_FUTURES_ORB_PAPER_ORDER_PLACEMENT = False
FUTURES_ORB_PAPER_RISK_DOLLARS_PER_TRADE = 200
FUTURES_ORB_PAPER_MAX_TRADES_PER_DAY = 3
FUTURES_ORB_PAPER_MAX_TOTAL_OPEN_RISK_DOLLARS = 400
FUTURES_ORB_PAPER_ALLOWED_SYMBOLS = FUTURES_ORB_PAPER_ACTIVE_SYMBOLS
FUTURES_ORB_PAPER_USE_PRIORITY_LADDER = True
FUTURES_ORB_PAPER_ALLOW_MULTIPLE_WINDOWS_PER_SYMBOL = False
FUTURES_ORB_PAPER_USE_FIRST_VALID_SIGNAL_PER_SYMBOL = True
FUTURES_ORB_PAPER_SKIP_IF_CONTRACTS_LESS_THAN_ONE = True
FUTURES_ORB_PAPER_REQUIRE_SIGNAL_DETECTED = True
FUTURES_ORB_PAPER_EXIT_FULL_TARGET_R_WHEN_SMALL_SIZE = 1.5
FUTURES_ORB_PAPER_SMALL_SIZE_CONTRACT_THRESHOLD = 3
FUTURES_ORB_PAPER_FIRST_PARTIAL_R = 1.5
FUTURES_ORB_PAPER_SECOND_PARTIAL_R = 2.0
FUTURES_ORB_PAPER_STOP_AFTER_FIRST_PARTIAL = "BREAKEVEN"
FUTURES_ORB_PAPER_STOP_AFTER_SECOND_PARTIAL_R = 1.0
FUTURES_ORB_RUNNER_TRAIL_MODE = "ATR"
FUTURES_ORB_RUNNER_ATR_MULTIPLIER = 1.0
FUTURES_ORB_RUNNER_MIN_LOCKED_R = 1.5
FUTURES_ORB_RUNNER_MANAGEMENT_BAR_SIZE = "2 mins"
# Backward-compatible names retained for existing CSV/reporting fields.
FUTURES_ORB_PAPER_RUNNER_HARD_STOP_R = FUTURES_ORB_RUNNER_MIN_LOCKED_R
FUTURES_ORB_PAPER_RUNNER_TRAIL_MODE = FUTURES_ORB_RUNNER_TRAIL_MODE
ENABLE_FUTURES_ORB_FULL_DAY_MANAGEMENT = True
FUTURES_ORB_MANAGEMENT_BAR_SIZE = FUTURES_ORB_RUNNER_MANAGEMENT_BAR_SIZE
FUTURES_ORB_FORCE_CLOSE_TIME_ET = "15:55:00"
FUTURES_ORB_NO_OVERNIGHT_HOLDS = True
FUTURES_ORB_ALLOW_OPEN_UNRESOLVED_BEFORE_EOD = True
FUTURES_ORB_ALLOW_OPEN_UNRESOLVED_AFTER_EOD = False
FUTURES_ORB_EOD_EXIT_PRICE_SOURCE = "LAST_AVAILABLE_BAR_CLOSE"
FUTURES_ORB_EOD_EXIT_ORDER_TYPE_FUTURE = "MARKET"

# Only the dedicated Futures ORB execution service may submit orders. The
# expected account comes from the local environment and is never written to CSV.
ENABLE_IBKR_PAPER_ORDER_PLACEMENT = True
ENABLE_IBKR_LIVE_ORDER_PLACEMENT = False
REQUIRE_EXPECTED_IBKR_ACCOUNT = True
EXPECTED_IBKR_PAPER_ACCOUNT = os.getenv("EXPECTED_IBKR_PAPER_ACCOUNT", "").strip()
IBKR_PAPER_ACCOUNT_PREFIXES = ("DU",)
BROKER_EXECUTION_ALLOWED_STRATEGIES = ("FUTURES_ORB",)
BROKER_EXECUTION_ALLOWED_SYMBOLS = ("MES", "M2K")
FUTURES_ORB_EXECUTION_KILL_SWITCH = False
FUTURES_ORB_RISK_PERCENT_PER_TRADE = 0.02
FUTURES_ORB_MAX_OPEN_RISK_PERCENT = 0.04
FUTURES_ORB_MAX_TRADES_PER_DAY = 3
FUTURES_ORB_EXECUTION_FILL_TIMEOUT_SECONDS = 10.0
FUTURES_ORB_EXECUTION_POLL_INTERVAL_SECONDS = 0.25
FUTURES_ORB_REQUIRE_FRESH_ENTRY = True
FUTURES_ORB_MAX_ENTRY_DELAY_SECONDS = 120
FUTURES_ORB_EXECUTION_POLL_SECONDS = 30
FUTURES_ORB_EXECUTION_CLIENT_ID = 11
FUTURES_ORB_REQUIRE_MARGIN_CHECK = True
FUTURES_ORB_MARGIN_CHECK_TIMEOUT_SECONDS = 5.0
FUTURES_ORB_PROTECTIVE_STOP_ACK_TIMEOUT_SECONDS = 3.0
FUTURES_ORB_PROTECTIVE_STOP_MAX_RETRIES = 2
# Cancellation acknowledgement is asynchronous in IBKR.  A flat position with
# a bot-requested stop cancellation may legitimately remain PendingCancel for
# this bounded interval before reconciliation considers a retry.
FUTURES_ORB_PROTECTIVE_STOP_CANCEL_ACK_TIMEOUT_SECONDS = 3.0
# IBKR position updates can lead the final stop execution callback by several
# seconds. During this bounded window the bot reconciles instead of fighting a
# protective order that is already filling its own position.
FUTURES_ORB_PROTECTIVE_STOP_FILL_GRACE_SECONDS = 8.0
ENABLE_FUTURES_ORB_FAST_EXECUTION_POLLING = True
# Research-only fallback used only when no persisted execution sizing exists.
# Production broker sizing never falls back when NetLiquidation is unavailable.
FUTURES_ORB_SIMULATION_ACCOUNT_SIZE = 10000.0

# MNQ/MYM reuse the official strategy rules for full-day shadow statistics but
# never enter the broker execution service or consume official risk/trade slots.
ENABLE_FUTURES_ORB_SHADOW_RESEARCH = True
FUTURES_ORB_SHADOW_SYMBOLS = ("MNQ", "MYM")

# SPY/QQQ ORB is deliberately separate from futures and remains research-only.
ENABLE_ETF_ORB_RESEARCH = True
ETF_ORB_SYMBOLS = ("SPY", "QQQ")
ETF_ORB_WINDOWS_MINUTES = (15, 20, 25)
ETF_ORB_BAR_SIZE = "2 mins"
ETF_ORB_DURATION = "2 D"
ETF_ORB_FORCE_CLOSE_TIME_ET = "15:55:00"

# Delayed-data mode shifts the recurring monitor window so each completed
# five-minute candle has had time to reach a non-live IBKR market-data account.
USE_DELAYED_DATA_TEST_MODE = True
SETUP_MONITOR_END_TIME = "12:00"
STOCK_OUTCOME_TRACKING_END_TIME = "16:00"
DELAYED_DATA_MINUTES = 15

# Optional IBKR primary exchange hints for symbols that can be ambiguous when
# routed through SMART. Add to this map only when IBKR needs help resolving a
# stock contract; symbols not listed still use SMART/USD as before.
PRIMARY_EXCHANGE_BY_TICKER = {
    "BK": "NYSE",
    "MMC": "NYSE",
    "PARA": "NASDAQ",
}


@dataclass(frozen=True)
class IBKRConfig:
    """Connection settings used by ``ib_async`` to reach TWS or IB Gateway.

    Port 7497 is the usual TWS paper-trading API port. ``client_id`` identifies
    this application session and must not conflict with another connected API
    client. Read-only mode is disabled only for the tightly gated Futures ORB
    PAPER execution phase.
    """

    # TWS / IB Gateway normally runs on the same computer as this scanner.
    host: str = "127.0.0.1"
    port: int = 7497
    client_id: int = 10
    timeout_seconds: float = 10.0
    readonly: bool = not ENABLE_IBKR_PAPER_ORDER_PLACEMENT


@dataclass(frozen=True)
class ScannerConfig:
    """Filtering, scoring, historical data, and output settings."""

    tickers_file: Path = DEFAULT_TICKERS_FILE
    output_dir: Path = Path.cwd()
    use_daily_output_folders: bool = USE_DAILY_OUTPUT_FOLDERS
    daily_output_folder_prefix: str = DAILY_OUTPUT_FOLDER_PREFIX

    # When enabled, candidates must agree with both SPY and QQQ versus VWAP.
    use_market_filter: bool = False #True
    score_threshold: float = 70.0
    max_candidates: int = FINAL_WATCHLIST_SIZE
    candidate_pool_size: int = CANDIDATE_POOL_SIZE
    final_watchlist_size: int = FINAL_WATCHLIST_SIZE

    # These are the normal momentum thresholds used by manual and regular scans.
    min_abs_gap_percent: float = 2.0
    min_relative_volume: float = 1.5
    min_current_price: float = 10.0
    volume_average_bars: int = 10

    # RVOL remains a quality/scoring input, but premarket RVOL can be noisy and
    # should not reject otherwise useful gap candidates during watchlist prep.
    enforce_gap_filter: bool = True
    enforce_relative_volume_filter: bool = False
    enforce_score_threshold: bool = True
    gap_score_min_percent: float = 2.0
    relative_volume_score_min: float = 1.5
    final_watchlist_min_gap_percent: float = 1.5
    final_watchlist_secondary_gap_percent: float = 1.0
    final_watchlist_min_relative_volume: float = 1.5
    use_candidate_pool_qualification_rule: bool = False
    candidate_pool_primary_gap_percent: float = 2.0
    candidate_pool_secondary_gap_percent: float = 1.0
    candidate_pool_min_relative_volume: float = 1.2

    # Current/premarket data includes extended hours so early momentum is visible.
    historical_duration: str = "5 D"
    # Two days gives setup monitoring enough history for today's opening bars
    # and a useful recent-volume baseline across the prior session.
    monitor_duration: str = "2 D"
    # A longer RTH-only request helps cross weekends and exchange holidays.
    previous_close_duration: str = "10 D"
    bar_size: str = "5 mins"
    setup_bar_duration_minutes: int = 5
    what_to_show: str = "TRADES"
    # False is intentional: the latest bar may be from premarket or after-hours.
    use_rth: bool = False
    # A short pause reduces pressure on IBKR historical-data pacing limits.
    request_delay_seconds: float = 0.2

    # US equity session boundaries and all scheduled times use Eastern Time.
    market_timezone: str = "America/New_York"
    rth_start: str = "09:30"
    rth_end: str = "16:00"
    primary_exchange_by_ticker: dict[str, str] = field(
        default_factory=lambda: PRIMARY_EXCHANGE_BY_TICKER.copy()
    )

    # Paper trade planning settings. NetLiquidation is preferred for sizing so
    # account-percent risk can grow with the paper account. The fallback keeps
    # planning usable when IBKR account summary data is unavailable.
    account_size: float = ACCOUNT_SIZE
    risk_percent_per_trade: float = RISK_PERCENT_PER_TRADE
    use_ibkr_account_size: bool = USE_IBKR_ACCOUNT_SIZE
    account_size_fallback: float = ACCOUNT_SIZE_FALLBACK
    account_size_tag: str = ACCOUNT_SIZE_TAG
    stock_buying_power_tag: str = STOCK_BUYING_POWER_TAG
    use_max_dollar_risk_cap: bool = USE_MAX_DOLLAR_RISK_CAP
    max_dollar_risk_per_trade: float = MAX_DOLLAR_RISK_PER_TRADE
    use_max_share_size_cap: bool = USE_MAX_SHARE_SIZE_CAP
    max_equity_shares_per_trade: int = MAX_EQUITY_SHARES_PER_TRADE
    enable_stock_notional_cap: bool = ENABLE_STOCK_NOTIONAL_CAP
    stock_max_notional_multiple_of_net_liq: float = (
        STOCK_MAX_NOTIONAL_MULTIPLE_OF_NET_LIQ
    )
    stock_buying_power_utilization: float = STOCK_BUYING_POWER_UTILIZATION
    target_r_multiple: float = TARGET_R_MULTIPLE
    enable_paper_trade_planning: bool = ENABLE_PAPER_TRADE_PLANNING
    enable_paper_order_placement: bool = ENABLE_PAPER_ORDER_PLACEMENT

    # Bull/Bear Flag settings. These are separate from the strict 3-Bar /
    # 4-Bar Play strategy and only control the new signal-only flag monitor.
    enable_flag_monitoring: bool = ENABLE_FLAG_MONITORING
    # Read cached quotes at submission; optional subscriptions are off by default.
    enable_research_quote_streaming: bool = False
    flag_timeframe: str = FLAG_TIMEFRAME
    flag_min_pole_bars: int = FLAG_MIN_POLE_BARS
    flag_max_pole_bars: int = FLAG_MAX_POLE_BARS
    flag_min_flag_bars: int = FLAG_MIN_FLAG_BARS
    flag_max_flag_bars: int = FLAG_MAX_FLAG_BARS
    flag_min_pole_atr_multiple: float = FLAG_MIN_POLE_ATR_MULTIPLE
    flag_ideal_min_retracement: float = FLAG_IDEAL_MIN_RETRACEMENT
    flag_ideal_max_retracement: float = FLAG_IDEAL_MAX_RETRACEMENT
    flag_max_retracement: float = FLAG_MAX_RETRACEMENT
    flag_require_vwap_alignment: bool = FLAG_REQUIRE_VWAP_ALIGNMENT
    flag_require_ema_alignment: bool = FLAG_REQUIRE_EMA_ALIGNMENT
    flag_require_breakout_close: bool = FLAG_REQUIRE_BREAKOUT_CLOSE
    flag_breakout_close_strength_percent: float = (
        FLAG_BREAKOUT_CLOSE_STRENGTH_PERCENT
    )
    flag_require_volume_fade: bool = FLAG_REQUIRE_VOLUME_FADE
    flag_require_breakout_volume_expansion: bool = (
        FLAG_REQUIRE_BREAKOUT_VOLUME_EXPANSION
    )
    flag_min_rr: float = FLAG_MIN_RR
    flag_max_extension_from_vwap_atr: float = FLAG_MAX_EXTENSION_FROM_VWAP_ATR
    flag_max_risk_atr_multiple: float = FLAG_MAX_RISK_ATR_MULTIPLE
    flag_outcome_r_levels: tuple[float, ...] = FLAG_OUTCOME_R_LEVELS

    # Futures monitoring stays separate from the stock scanner. Futures use a
    # fixed watchlist and intraday momentum analysis instead of gap/RVOL scans.
    enable_futures_monitoring: bool = ENABLE_FUTURES_MONITORING
    enable_futures_order_placement: bool = ENABLE_FUTURES_ORDER_PLACEMENT
    enable_futures_paper_trading: bool = ENABLE_FUTURES_PAPER_TRADING
    futures_symbols: tuple[str, ...] = tuple(FUTURES_SYMBOLS)
    use_configured_futures_contract_month: bool = (
        USE_CONFIGURED_FUTURES_CONTRACT_MONTH
    )
    futures_contract_month: str = FUTURES_CONTRACT_MONTH
    futures_exchange_by_symbol: dict[str, str] = field(
        default_factory=lambda: FUTURES_EXCHANGE_BY_SYMBOL.copy()
    )
    futures_point_values: dict[str, float] = field(
        default_factory=lambda: FUTURES_POINT_VALUES.copy()
    )
    futures_min_tick_by_symbol: dict[str, float] = field(
        default_factory=lambda: FUTURES_MIN_TICK_BY_SYMBOL.copy()
    )
    futures_monitor_start_time: str = FUTURES_MONITOR_START_TIME
    futures_monitor_end_time: str = FUTURES_MONITOR_END_TIME
    futures_monitor_bar_size: str = FUTURES_MONITOR_BAR_SIZE
    futures_monitor_duration: str = FUTURES_MONITOR_DURATION
    futures_use_delayed_data_test_mode: bool = FUTURES_USE_DELAYED_DATA_TEST_MODE
    futures_delayed_data_minutes: int = FUTURES_DELAYED_DATA_MINUTES

    # Futures ORB settings. The ORB module is isolated and uses two-minute
    # trigger candles while leaving existing five-minute strategy modules alone.
    enable_futures_orb_monitoring: bool = ENABLE_FUTURES_ORB_MONITORING
    futures_orb_signal_only: bool = FUTURES_ORB_SIGNAL_ONLY
    futures_orb_research_symbols: tuple[str, ...] = tuple(
        FUTURES_ORB_RESEARCH_SYMBOLS
    )
    futures_orb_paper_active_symbols: tuple[str, ...] = tuple(
        FUTURES_ORB_PAPER_ACTIVE_SYMBOLS
    )
    futures_orb_symbols: tuple[str, ...] = tuple(FUTURES_ORB_SYMBOLS)
    futures_orb_windows_minutes: tuple[int, ...] = tuple(
        FUTURES_ORB_WINDOWS_MINUTES
    )
    futures_orb_session_start: str = FUTURES_ORB_SESSION_START
    futures_orb_entry_timeframe: str = FUTURES_ORB_ENTRY_TIMEFRAME
    futures_orb_require_close_outside_range: bool = (
        FUTURES_ORB_REQUIRE_CLOSE_OUTSIDE_RANGE
    )
    futures_orb_require_momentum_alignment: bool = (
        FUTURES_ORB_REQUIRE_MOMENTUM_ALIGNMENT
    )
    futures_orb_allow_neutral_momentum: bool = FUTURES_ORB_ALLOW_NEUTRAL_MOMENTUM
    futures_orb_min_range_atr_multiple: float = FUTURES_ORB_MIN_RANGE_ATR_MULTIPLE
    futures_orb_max_range_atr_multiple: float = FUTURES_ORB_MAX_RANGE_ATR_MULTIPLE
    futures_orb_max_entry_extension_atr: float = FUTURES_ORB_MAX_ENTRY_EXTENSION_ATR
    futures_orb_breakout_close_strength_percent: float = (
        FUTURES_ORB_BREAKOUT_CLOSE_STRENGTH_PERCENT
    )
    futures_orb_atr_period: int = FUTURES_ORB_ATR_PERIOD
    futures_orb_stop_atr_multiples: tuple[float, ...] = tuple(
        FUTURES_ORB_STOP_ATR_MULTIPLES
    )
    futures_orb_target_r_levels: tuple[float, ...] = tuple(
        FUTURES_ORB_TARGET_R_LEVELS
    )
    futures_orb_outcome_end_time: str = FUTURES_ORB_OUTCOME_END_TIME
    futures_orb_dedupe_enabled: bool = FUTURES_ORB_DEDUPE_ENABLED
    futures_orb_risk_dollars_per_trade: float = FUTURES_ORB_RISK_DOLLARS_PER_TRADE
    futures_orb_include_sizing_columns: bool = FUTURES_ORB_INCLUDE_SIZING_COLUMNS
    futures_orb_partial_profit_percent: float = FUTURES_ORB_PARTIAL_PROFIT_PERCENT
    enable_futures_orb_paper_planning: bool = ENABLE_FUTURES_ORB_PAPER_PLANNING
    enable_futures_orb_paper_order_placement: bool = (
        ENABLE_FUTURES_ORB_PAPER_ORDER_PLACEMENT
    )
    futures_orb_paper_risk_dollars_per_trade: float = (
        FUTURES_ORB_PAPER_RISK_DOLLARS_PER_TRADE
    )
    futures_orb_paper_max_trades_per_day: int = FUTURES_ORB_PAPER_MAX_TRADES_PER_DAY
    futures_orb_paper_max_total_open_risk_dollars: float = (
        FUTURES_ORB_PAPER_MAX_TOTAL_OPEN_RISK_DOLLARS
    )
    futures_orb_paper_allowed_symbols: tuple[str, ...] = tuple(
        FUTURES_ORB_PAPER_ALLOWED_SYMBOLS
    )
    futures_orb_paper_use_priority_ladder: bool = (
        FUTURES_ORB_PAPER_USE_PRIORITY_LADDER
    )
    futures_orb_paper_allow_multiple_windows_per_symbol: bool = (
        FUTURES_ORB_PAPER_ALLOW_MULTIPLE_WINDOWS_PER_SYMBOL
    )
    futures_orb_paper_use_first_valid_signal_per_symbol: bool = (
        FUTURES_ORB_PAPER_USE_FIRST_VALID_SIGNAL_PER_SYMBOL
    )
    futures_orb_paper_skip_if_contracts_less_than_one: bool = (
        FUTURES_ORB_PAPER_SKIP_IF_CONTRACTS_LESS_THAN_ONE
    )
    futures_orb_paper_require_signal_detected: bool = (
        FUTURES_ORB_PAPER_REQUIRE_SIGNAL_DETECTED
    )
    futures_orb_paper_exit_full_target_r_when_small_size: float = (
        FUTURES_ORB_PAPER_EXIT_FULL_TARGET_R_WHEN_SMALL_SIZE
    )
    futures_orb_paper_small_size_contract_threshold: int = (
        FUTURES_ORB_PAPER_SMALL_SIZE_CONTRACT_THRESHOLD
    )
    futures_orb_paper_first_partial_r: float = FUTURES_ORB_PAPER_FIRST_PARTIAL_R
    futures_orb_paper_second_partial_r: float = FUTURES_ORB_PAPER_SECOND_PARTIAL_R
    futures_orb_paper_stop_after_first_partial: str = (
        FUTURES_ORB_PAPER_STOP_AFTER_FIRST_PARTIAL
    )
    futures_orb_paper_stop_after_second_partial_r: float = (
        FUTURES_ORB_PAPER_STOP_AFTER_SECOND_PARTIAL_R
    )
    futures_orb_paper_runner_hard_stop_r: float = (
        FUTURES_ORB_PAPER_RUNNER_HARD_STOP_R
    )
    futures_orb_paper_runner_trail_mode: str = FUTURES_ORB_PAPER_RUNNER_TRAIL_MODE
    futures_orb_runner_trail_mode: str = FUTURES_ORB_RUNNER_TRAIL_MODE
    futures_orb_runner_atr_multiplier: float = FUTURES_ORB_RUNNER_ATR_MULTIPLIER
    futures_orb_runner_min_locked_r: float = FUTURES_ORB_RUNNER_MIN_LOCKED_R
    futures_orb_runner_management_bar_size: str = (
        FUTURES_ORB_RUNNER_MANAGEMENT_BAR_SIZE
    )
    enable_futures_orb_full_day_management: bool = (
        ENABLE_FUTURES_ORB_FULL_DAY_MANAGEMENT
    )
    futures_orb_management_bar_size: str = FUTURES_ORB_MANAGEMENT_BAR_SIZE
    futures_orb_force_close_time_et: str = FUTURES_ORB_FORCE_CLOSE_TIME_ET
    futures_orb_no_overnight_holds: bool = FUTURES_ORB_NO_OVERNIGHT_HOLDS
    futures_orb_allow_open_unresolved_before_eod: bool = (
        FUTURES_ORB_ALLOW_OPEN_UNRESOLVED_BEFORE_EOD
    )
    futures_orb_allow_open_unresolved_after_eod: bool = (
        FUTURES_ORB_ALLOW_OPEN_UNRESOLVED_AFTER_EOD
    )
    futures_orb_eod_exit_price_source: str = FUTURES_ORB_EOD_EXIT_PRICE_SOURCE
    futures_orb_eod_exit_order_type_future: str = (
        FUTURES_ORB_EOD_EXIT_ORDER_TYPE_FUTURE
    )
    enable_ibkr_paper_order_placement: bool = ENABLE_IBKR_PAPER_ORDER_PLACEMENT
    enable_ibkr_live_order_placement: bool = ENABLE_IBKR_LIVE_ORDER_PLACEMENT
    require_expected_ibkr_account: bool = REQUIRE_EXPECTED_IBKR_ACCOUNT
    expected_ibkr_paper_account: str = EXPECTED_IBKR_PAPER_ACCOUNT
    ibkr_paper_account_prefixes: tuple[str, ...] = IBKR_PAPER_ACCOUNT_PREFIXES
    broker_execution_allowed_strategies: tuple[str, ...] = (
        BROKER_EXECUTION_ALLOWED_STRATEGIES
    )
    broker_execution_allowed_symbols: tuple[str, ...] = (
        BROKER_EXECUTION_ALLOWED_SYMBOLS
    )
    futures_orb_execution_kill_switch: bool = FUTURES_ORB_EXECUTION_KILL_SWITCH
    futures_orb_risk_percent_per_trade: float = (
        FUTURES_ORB_RISK_PERCENT_PER_TRADE
    )
    futures_orb_max_open_risk_percent: float = FUTURES_ORB_MAX_OPEN_RISK_PERCENT
    futures_orb_max_trades_per_day: int = FUTURES_ORB_MAX_TRADES_PER_DAY
    futures_orb_execution_fill_timeout_seconds: float = (
        FUTURES_ORB_EXECUTION_FILL_TIMEOUT_SECONDS
    )
    futures_orb_execution_poll_interval_seconds: float = (
        FUTURES_ORB_EXECUTION_POLL_INTERVAL_SECONDS
    )
    futures_orb_require_fresh_entry: bool = FUTURES_ORB_REQUIRE_FRESH_ENTRY
    futures_orb_max_entry_delay_seconds: int = FUTURES_ORB_MAX_ENTRY_DELAY_SECONDS
    futures_orb_execution_poll_seconds: int = FUTURES_ORB_EXECUTION_POLL_SECONDS
    futures_orb_execution_client_id: int = FUTURES_ORB_EXECUTION_CLIENT_ID
    futures_orb_require_margin_check: bool = FUTURES_ORB_REQUIRE_MARGIN_CHECK
    futures_orb_margin_check_timeout_seconds: float = (
        FUTURES_ORB_MARGIN_CHECK_TIMEOUT_SECONDS
    )
    futures_orb_protective_stop_ack_timeout_seconds: float = (
        FUTURES_ORB_PROTECTIVE_STOP_ACK_TIMEOUT_SECONDS
    )
    futures_orb_protective_stop_max_retries: int = (
        FUTURES_ORB_PROTECTIVE_STOP_MAX_RETRIES
    )
    futures_orb_protective_stop_cancel_ack_timeout_seconds: float = (
        FUTURES_ORB_PROTECTIVE_STOP_CANCEL_ACK_TIMEOUT_SECONDS
    )
    futures_orb_protective_stop_fill_grace_seconds: float = (
        FUTURES_ORB_PROTECTIVE_STOP_FILL_GRACE_SECONDS
    )
    enable_futures_orb_fast_execution_polling: bool = (
        ENABLE_FUTURES_ORB_FAST_EXECUTION_POLLING
    )
    futures_orb_simulation_account_size: float = FUTURES_ORB_SIMULATION_ACCOUNT_SIZE
    enable_futures_orb_shadow_research: bool = ENABLE_FUTURES_ORB_SHADOW_RESEARCH
    futures_orb_shadow_symbols: tuple[str, ...] = FUTURES_ORB_SHADOW_SYMBOLS
    enable_etf_orb_research: bool = ENABLE_ETF_ORB_RESEARCH
    etf_orb_symbols: tuple[str, ...] = ETF_ORB_SYMBOLS
    etf_orb_windows_minutes: tuple[int, ...] = ETF_ORB_WINDOWS_MINUTES
    etf_orb_bar_size: str = ETF_ORB_BAR_SIZE
    etf_orb_duration: str = ETF_ORB_DURATION
    etf_orb_force_close_time_et: str = ETF_ORB_FORCE_CLOSE_TIME_ET


@dataclass(frozen=True, slots=True)
class ScheduledScan:
    """Eastern Time and thresholds for one recurring weekday scan."""

    label: str
    job_type: str
    hour: int
    minute: int
    min_gap_percent: float
    min_relative_volume: float
    score_threshold: float


def _clock_minutes(value: str) -> int:
    """Convert an ``HH:MM`` or ``HH:MM:SS`` market time into minutes after midnight."""
    try:
        parts = value.split(":")
        if len(parts) not in {2, 3}:
            raise ValueError
        hour_text, minute_text = parts[0], parts[1]
        hour = int(hour_text)
        minute = int(minute_text)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid market time {value!r}; expected HH:MM or HH:MM:SS."
        ) from exc

    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        raise ValueError(
            f"Invalid market time {value!r}; expected HH:MM or HH:MM:SS."
        )
    return hour * 60 + minute


def _build_setup_monitor_jobs(
    use_delayed_data_test_mode: bool,
) -> tuple[ScheduledScan, ...]:
    """Build five-minute setup-monitor jobs for delayed or live market data."""
    live_start_minutes = _clock_minutes("09:36")
    configured_end_minutes = _clock_minutes(SETUP_MONITOR_END_TIME)

    if use_delayed_data_test_mode:
        # Fifteen minutes covers the data delay; one extra five-minute interval
        # lets the first delayed trigger candle finish before evaluation.
        start_minutes = live_start_minutes + DELAYED_DATA_MINUTES + 5
        # The extra minute mirrors the live 12:01 run after the 12:00 cutoff.
        end_minutes = configured_end_minutes + DELAYED_DATA_MINUTES + 1
    else:
        start_minutes = live_start_minutes
        end_minutes = configured_end_minutes + 1

    jobs: list[ScheduledScan] = []
    for run_minutes in range(start_minutes, end_minutes + 1, 5):
        hour, minute = divmod(run_minutes, 60)
        jobs.append(
            ScheduledScan(
                "post-open setup monitor",
                "monitor",
                hour,
                minute,
                2.0,
                1.5,
                70.0,
            )
        )
    return tuple(jobs)


def _build_stock_outcome_tracking_jobs(
    use_delayed_data_test_mode: bool,
) -> tuple[ScheduledScan, ...]:
    """Continue existing stock outcomes after new-signal discovery closes."""
    discovery_end = _clock_minutes(SETUP_MONITOR_END_TIME)
    session_end = _clock_minutes(STOCK_OUTCOME_TRACKING_END_TIME)
    delay = DELAYED_DATA_MINUTES if use_delayed_data_test_mode else 0
    # Discovery runs one minute after its logical cutoff; outcome-only tracking
    # starts on the next five-minute scheduler interval.
    start_minutes = discovery_end + delay + 6
    end_minutes = session_end + delay + 1
    jobs: list[ScheduledScan] = []
    for run_minutes in range(start_minutes, end_minutes + 1, 5):
        hour, minute = divmod(run_minutes, 60)
        jobs.append(
            ScheduledScan(
                "stock setup outcome tracking only",
                "outcome_monitor",
                hour,
                minute,
                0.0,
                0.0,
                0.0,
            )
        )
    return tuple(jobs)


def _build_futures_monitor_jobs(
    enable_futures_monitoring: bool,
    enable_futures_orb_monitoring: bool,
    use_delayed_data_test_mode: bool,
    enable_futures_orb_full_day_management: bool,
) -> tuple[ScheduledScan, ...]:
    """Build futures monitor jobs for morning signals plus ORB EOD finalization."""
    if not enable_futures_monitoring and not enable_futures_orb_monitoring:
        return ()

    live_start_minutes = _clock_minutes(FUTURES_MONITOR_START_TIME) + 6
    configured_end_minutes = _clock_minutes(FUTURES_MONITOR_END_TIME)

    if use_delayed_data_test_mode:
        start_minutes = live_start_minutes + FUTURES_DELAYED_DATA_MINUTES + 5
        end_minutes = configured_end_minutes + FUTURES_DELAYED_DATA_MINUTES + 1
    else:
        start_minutes = live_start_minutes
        end_minutes = configured_end_minutes + 1

    jobs: list[ScheduledScan] = []
    for run_minutes in range(start_minutes, end_minutes + 1, 5):
        hour, minute = divmod(run_minutes, 60)
        jobs.append(
            ScheduledScan(
                "futures setup monitor",
                "futures_monitor",
                hour,
                minute,
                0.0,
                0.0,
                0.0,
            )
        )

    if enable_futures_orb_monitoring and enable_futures_orb_full_day_management:
        finalization_minutes = _clock_minutes(FUTURES_ORB_FORCE_CLOSE_TIME_ET) + 1
        if use_delayed_data_test_mode:
            finalization_minutes += FUTURES_DELAYED_DATA_MINUTES
        # After the noon signal-discovery cutoff, keep checking only existing
        # ORB positions so partial exits, protective stops, and the ATR runner
        # remain managed through the cash-session close. These jobs cannot open
        # a new trade.
        afternoon_start = end_minutes + 5
        for run_minutes in range(afternoon_start, finalization_minutes, 5):
            hour, minute = divmod(run_minutes, 60)
            jobs.append(
                ScheduledScan(
                    "futures ORB management only",
                    "futures_orb_manage",
                    hour,
                    minute,
                    0.0,
                    0.0,
                    0.0,
                )
            )
        hour, minute = divmod(finalization_minutes, 60)
        if 0 <= hour <= 23:
            jobs.append(
                ScheduledScan(
                    "futures ORB EOD finalization",
                    "futures_orb_finalize",
                    hour,
                    minute,
                    0.0,
                    0.0,
                    0.0,
                )
            )
    return tuple(jobs)


# The early run creates a broad candidate pool from the full tickers.txt universe.
# The 9:25 AM run finalizes the premarket watchlist. Every later monitor job loads
# that day's final watchlist and never applies scanner filters to remove symbols.
SCHEDULED_SCANS = (
    ScheduledScan("broad candidate pool", "candidate_pool", 8, 30, 2.0, 1.2, 0.0),
    ScheduledScan("final premarket watchlist", "final_watchlist", 9, 25, 1.5, 1.5, 60.0),
) + _build_setup_monitor_jobs(
    USE_DELAYED_DATA_TEST_MODE
) + _build_stock_outcome_tracking_jobs(
    USE_DELAYED_DATA_TEST_MODE
) + _build_futures_monitor_jobs(
    ENABLE_FUTURES_MONITORING,
    ENABLE_FUTURES_ORB_MONITORING,
    FUTURES_USE_DELAYED_DATA_TEST_MODE,
    ENABLE_FUTURES_ORB_FULL_DAY_MANAGEMENT,
)


@dataclass(frozen=True)
class SchedulerConfig:
    """Settings shared by the long-running weekday scheduler."""

    market_timezone: str = "America/New_York"
    connection_retry_delay_seconds: float = 5.0
    jobs: tuple[ScheduledScan, ...] = SCHEDULED_SCANS


def dated_output_dir(
    base_output_dir: Path,
    value: date | datetime,
    *,
    use_daily_output_folders: bool = USE_DAILY_OUTPUT_FOLDERS,
    daily_output_folder_prefix: str = DAILY_OUTPUT_FOLDER_PREFIX,
    create: bool = True,
) -> Path:
    """Return the folder where CSV files for one trading date should live.

    With the default settings, a run on July 30, 2026 writes files under
    ``data_20260730`` inside the configured ``output_dir``. Keeping this helper
    in config lets every scanner/monitor module use the same folder convention.
    """
    base_dir = Path(base_output_dir)
    if not use_daily_output_folders:
        if create:
            base_dir.mkdir(parents=True, exist_ok=True)
        return base_dir

    if isinstance(value, datetime):
        output_date = value.date()
    else:
        output_date = value
    folder_prefix = str(daily_output_folder_prefix or "data").strip() or "data"
    daily_dir = base_dir / f"{folder_prefix}_{output_date.strftime('%Y%m%d')}"
    if create:
        daily_dir.mkdir(parents=True, exist_ok=True)
    return daily_dir
