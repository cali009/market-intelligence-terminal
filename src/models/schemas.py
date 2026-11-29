"""
Canonical Pydantic v2 Models & Data Lineage Contracts
US + Canada Market Intelligence Platform
"""

from datetime import date, datetime
from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field, model_validator


class SecurityMaster(BaseModel):
    symbol: str
    exchange: Literal["NYSE", "NASDAQ", "AMEX", "TSX", "TSXV"]
    country: Literal["US", "CA"]
    currency: Literal["USD", "CAD"]
    name: str
    sector: Optional[str] = None
    industry: Optional[str] = None
    cik_padded: Optional[str] = None
    sedar_issuer_id: Optional[str] = None
    paired_security_id: Optional[int] = None
    calendar_id: Literal["XNYS", "XTSE"]
    is_active: bool = True


class DailyBar(BaseModel):
    security_id: int
    trading_date: date
    knowledge_at: datetime
    open: float = Field(..., gt=0)
    high: float = Field(..., gt=0)
    low: float = Field(..., gt=0)
    close: float = Field(..., gt=0)
    volume: float = Field(..., ge=0)
    adjusted_close: float = Field(..., gt=0)
    vwap: Optional[float] = None
    rvol: Optional[float] = None
    source: str
    confidence: Literal["HIGH", "MEDIUM", "LOW"] = "HIGH"

    @model_validator(mode="after")
    def validate_ohlc_consistency(self):
        if not (self.low <= self.open <= self.high):
            raise ValueError(f"Open {self.open} must be between Low {self.low} and High {self.high}")
        if not (self.low <= self.close <= self.high):
            raise ValueError(f"Close {self.close} must be between Low {self.low} and High {self.high}")
        if self.low > self.high:
            raise ValueError(f"Low {self.low} cannot exceed High {self.high}")
        return self


class MacroObservation(BaseModel):
    series_id: str
    observation_date: date
    knowledge_at: datetime
    value: float
    source: str
    provenance_metadata: Optional[Dict[str, Any]] = None


class FundamentalFact(BaseModel):
    security_id: int
    concept: str
    period_end: date
    filing_date: date
    knowledge_at: datetime
    fiscal_year: int
    fiscal_period: Literal["Q1", "Q2", "Q3", "FY"]
    form: str
    value: float
    currency: Literal["USD", "CAD"]
    source: str = "SEC_EDGAR_XBRL"
    confidence: Literal["HIGH", "MEDIUM", "LOW"] = "HIGH"

    @model_validator(mode="after")
    def validate_filing_date_after_period_end(self):
        # Point-in-time sanity check: filing date must be >= period_end
        if self.filing_date < self.period_end:
            raise ValueError(
                f"Filing date {self.filing_date} cannot be before fiscal period end {self.period_end}"
            )
        return self


class FundamentalQualityMetrics(BaseModel):
    roic: Optional[float] = None
    roe: Optional[float] = None
    accruals_ratio: Optional[float] = None
    operating_margin_pct: Optional[float] = None
    margin_trend_yoy_bps: Optional[float] = None
    debt_to_equity: Optional[float] = None
    quality_score: int = Field(50, ge=0, le=100)


class ValuationMultiples(BaseModel):
    pe_ratio: Optional[float] = None
    ps_ratio: Optional[float] = None
    pb_ratio: Optional[float] = None
    fcf_yield_pct: Optional[float] = None
    dividend_yield_pct: Optional[float] = None
    valuation_score: int = Field(50, ge=0, le=100)


class DividendSafetyMetrics(BaseModel):
    dividend_yield_pct: Optional[float] = None
    payout_ratio_pct: Optional[float] = None
    fcf_coverage: Optional[float] = None
    safety_score: int = Field(50, ge=0, le=100)
    safety_tier: Literal["HIGH_SAFETY", "MODERATE_SAFETY", "AT_RISK", "N/A_NO_DIVIDEND"] = "MODERATE_SAFETY"


class FundamentalDossier(BaseModel):
    symbol: str
    as_of_date: str
    filing_date: str
    currency: str
    fiscal_period: str
    fiscal_year: int
    quality: FundamentalQualityMetrics
    valuation: ValuationMultiples
    dividend_safety: DividendSafetyMetrics
    composite_fundamental_score: int = Field(50, ge=0, le=100)
    coverage_status: Literal["FULL", "PARTIAL", "INDEX_ETF_BYPASS"]
    missing_fields: List[str] = Field(default_factory=list)
    raw_concepts: Dict[str, float] = Field(default_factory=dict)
    provenance_source: str = "SEC_EDGAR_XBRL"


class NewsCluster(BaseModel):
    dedup_hash: str
    primary_security_id: Optional[int] = None
    headline: str
    summary: Optional[str] = None
    source: str
    published_at: datetime
    knowledge_at: datetime
    is_primary_source: bool = True
    event_category: Optional[str] = None
    sentiment_score: Optional[float] = Field(None, ge=-1.0, le=1.0)
    materiality_score: Optional[int] = Field(None, ge=1, le=5)


class CatalystEvent(BaseModel):
    id: str
    symbol: str
    company_name: str
    market: Literal["US", "CA", "MACRO"]
    source: str
    source_url: str
    headline: str
    summary: str
    filing_date: str
    published_at: str
    event_category: str
    materiality_level: Literal["HIGH", "MEDIUM", "LOW"]
    materiality_score: int = Field(..., ge=1, le=5)
    materiality_rationale: str
    sentiment_score: float = Field(..., ge=-1.0, le=1.0)
    sentiment_label: Literal["BULLISH", "LEAN_BULLISH", "NEUTRAL", "LEAN_BEARISH", "BEARISH"]
    sentiment_drivers: List[str] = Field(default_factory=list)
    horizon: Literal["IMMEDIATE", "SHORT_TERM", "MEDIUM_TERM", "STRUCTURAL"]
    priced_in_status: Literal["FRESH", "PARTIAL", "PRICED_IN"]
    reaction_1d_pct: Optional[float] = None
    reaction_3d_pct: Optional[float] = None
    rvol_at_event: Optional[float] = None
    factual_claims: List[str] = Field(default_factory=list)
    invalidation_risks: List[str] = Field(default_factory=list)
    hard_gate_triggered: bool = False
    score_impact_pts: float = 0.0


class ScoreRecord(BaseModel):
    security_id: int
    as_of_date: date
    knowledge_at: datetime
    technical_score: int = Field(..., ge=0, le=100)
    fundamental_score: Optional[int] = Field(None, ge=0, le=100)
    regime_state: str
    regime_multiplier: float
    news_contribution: float = 0.0
    sector_contribution: float = 0.0
    risk_penalty: float = 0.0
    composite_score: int = Field(..., ge=0, le=100)
    confidence_tier: Literal["A", "B", "C", "D"]
    data_quality_floor: Literal["HIGH", "MEDIUM", "LOW"]
    factor_attribution_json: Dict[str, Any]
    model_version: str


class SignalPlanContract(BaseModel):
    stance: Literal["POTENTIAL LONG SETUP", "NO_SETUP", "EXIT_ADVISORY"] = "POTENTIAL LONG SETUP"
    setup_type: Literal[
        "BREAKOUT",
        "PULLBACK",
        "BASE_BREAKOUT",
        "TREND_CONTINUATION",
        "OVERSOLD_REVERSAL",
        "EARNINGS_DRIFT",
    ] = "PULLBACK"
    entry_zone_low: float
    entry_zone_high: float
    preferred_entry: float
    alt_entry: float
    stop_loss: float
    stop_method: str = "ATR_AND_STRUCTURE"
    stop_distance_pct: float
    risk_per_share: float
    target_1: float
    target_1_basis: str
    target_2: float
    target_2_basis: str
    target_3: float
    target_3_basis: str
    planned_rr_t1: float
    planned_rr_t2: float
    # HONESTY OVERHAUL (Phase 3): was a required float that every plan filled with
    # planned_rr_t1 * 0.88, annotated "empirical historical realization ratio".
    # No such measurement exists, so None is the honest value.
    realized_rr_t1: Optional[float] = None
    holding_period_desc: str
    strength: int = Field(..., ge=0, le=100)
    confidence_tier: Literal["A", "B", "C", "D"]
    rationale: Dict[str, List[str]]
    invalidation_predicates: List[Dict[str, Any]]
    risks: List[str]
    data_lineage: Dict[str, Any]
    disclaimer_version: str


class ExitVerdict(BaseModel):
    position_id: Optional[int] = None
    symbol: str
    state: Literal["HOLD", "WATCH", "REDUCE", "EXIT", "EMERGENCY_RISK"]
    active_triggers: List[str]
    trigger_severity: Literal["INFO", "WATCH", "REDUCE", "EXIT", "EMERGENCY"]
    trigger_details: List[Dict[str, Any]]
    pnl_pct: float
    r_multiple: float
    reversal_condition: str
    escalation_cycles: int = 0
    timestamp: str
    primary_trigger: Optional[str] = None
    action_summary: Optional[str] = None
    target_allocation_pct: float = 100.0
    suggested_trailing_stop: Optional[float] = None

    @property
    def recommended_state(self) -> str:
        return self.state

    def to_dict(self) -> Dict[str, Any]:
        d = self.model_dump()
        d["recommended_state"] = self.state
        return d


class JournalPosition(BaseModel):
    id: Optional[int] = None
    user_id: str = "default_user"
    symbol: str
    direction: Literal["LONG", "SHORT"] = "LONG"
    shares: float = Field(..., gt=0)
    entry_price: float = Field(..., gt=0)
    entry_date: str
    stop_loss: Optional[float] = None
    profit_target: Optional[float] = None
    exit_price: Optional[float] = None
    exit_date: Optional[str] = None
    status: Literal["OPEN", "CLOSED", "WATCHLIST"] = "OPEN"
    currency: Literal["USD", "CAD"] = "USD"
    conviction: int = Field(default=3, ge=1, le=5)
    thesis_notes: Optional[str] = None
    strategy_tag: Optional[str] = None
    market: Literal["US", "CA"] = "US"
    current_price: Optional[float] = None
    market_value: Optional[float] = None
    unrealized_pnl: Optional[float] = None
    unrealized_pnl_pct: Optional[float] = None
    risk_reward_ratio: Optional[float] = None


class WatchlistItem(BaseModel):
    item_id: Optional[int] = None
    watchlist_id: int
    symbol: str
    company_name: Optional[str] = None
    market: Literal["US", "CA"] = "US"
    currency: Literal["USD", "CAD"] = "USD"
    last_price: Optional[float] = None
    day_change_pct: Optional[float] = None
    rvol: Optional[float] = None
    composite_score: Optional[int] = None
    notes: Optional[str] = None
    added_at: str


class Watchlist(BaseModel):
    watchlist_id: int
    name: str
    description: Optional[str] = None
    created_at: str
    items: List[WatchlistItem] = Field(default_factory=list)


class FeedHealth(BaseModel):
    feed_id: str
    name: str
    market: Literal["US", "CA", "MACRO"]
    primary_source: str
    status: Literal["HEALTHY", "DEGRADED", "STALE", "DOWN"]
    freshness_hours: float
    staleness_badge: Literal["FRESH", "WARNING", "STALE"]
    last_synced_at: str
    records_count: int
    missing_days_count: int = 0
    coverage_pct: float = 100.0
    notes: str


# ==============================================================================
# PHASE 8: PAPER TRADING & RESOLUTION TRACKING (MFE / MAE / SCOREBOARD)
# ==============================================================================

class PaperTradeRecord(BaseModel):
    trade_id: Optional[int] = None
    portfolio_id: str = "default_paper_book"
    strategy_id: str
    symbol: str
    direction: Literal["LONG", "SHORT"] = "LONG"
    status: Literal["OPEN", "CLOSED"] = "OPEN"
    signal_date: str
    entry_date: str
    entry_price: float
    entry_price_net: float
    shares: int
    stop_loss: float
    target_1: float
    target_2: float
    target_3: float
    initial_risk_per_share: float
    exit_date: Optional[str] = None
    exit_price: Optional[float] = None
    exit_price_net: Optional[float] = None
    exit_reason: Optional[str] = None
    gross_pnl_usd: float = 0.0
    net_pnl_usd: float = 0.0
    fee_drag_usd: float = 0.0
    return_pct: float = 0.0
    r_multiple: float = 0.0
    mfe_pct: float = 0.0
    mfe_r: float = 0.0
    mae_pct: float = 0.0
    mae_r: float = 0.0
    holding_days: int = 0
    currency: Literal["USD", "CAD"] = "USD"
    is_random_control: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class StrategyPaperScorecard(BaseModel):
    strategy_id: str
    strategy_name: str
    status: Literal["LIVE_QUALIFIED", "INCUBATING", "DEGRADED", "RETIRED"]
    total_trades: int
    win_rate_pct: float
    expectancy_r: float
    sharpe_ratio: float
    profit_factor: float
    max_drawdown_pct: float
    backtest_expectancy_r: float
    backtest_win_rate_pct: float
    degradation_pct: float
    random_control_expectancy_r: float
    random_control_win_rate_pct: float
    excess_over_random_r: float
    avg_mfe_r: float
    avg_mae_r: float
    mfe_mae_ratio: float
    promotion_verdict: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class PortfolioHoldingRecord(BaseModel):
    symbol: str
    company_name: str
    exchange: str
    country: Literal["US", "CA"]
    currency: Literal["USD", "CAD"]
    shares: float
    cost_basis_per_share: float
    cost_basis_total: float
    current_price: float
    market_value_local: float
    market_value_base: float
    unrealized_pnl_base: float
    unrealized_pnl_pct: float
    weight_pct: float
    sector: str
    industry: str
    beta_local: float
    beta_cross: float
    risk_contribution_pct: float
    daily_volatility_pct: float
    days_to_liquidate: float
    exit_verdict: Literal["HOLD", "WATCH", "REDUCE", "EXIT"] = "HOLD"
    exit_trigger: Optional[str] = None
    exit_score: int = 0
    suggested_trailing_stop: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class PortfolioAnalyticsReport(BaseModel):
    portfolio_id: str
    portfolio_name: str
    as_of_date: str
    base_currency: Literal["USD", "CAD"]
    risk_profile: Literal["CONSERVATIVE", "MODERATE", "AGGRESSIVE"]
    total_cost_basis_base: float
    total_market_value_base: float
    total_unrealized_pnl_base: float
    total_unrealized_pnl_pct: float
    cash_base: float
    effective_bets: float
    portfolio_beta_local: float
    portfolio_beta_cross: float
    portfolio_daily_vol_pct: float
    portfolio_annualized_vol_pct: float
    var_95_daily_pct: float
    cvar_95_daily_pct: float
    fx_exposure: Dict[str, Any]
    sector_concentrations: Dict[str, float]
    correlation_clusters: List[Dict[str, Any]]
    stress_replays: List[Dict[str, Any]]
    circuit_breakers: List[Dict[str, Any]]
    holdings: List[PortfolioHoldingRecord]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class AlertRecord(BaseModel):
    alert_id: str
    timestamp: str
    symbol: Optional[str] = None
    taxonomy: Literal[
        "TECHNICAL_BREAKOUT",
        "EXIT_TRIGGER_ESCALATION",
        "REGIME_SHIFT",
        "CATALYST_MATERIALITY",
        "PORTFOLIO_CIRCUIT_BREAKER",
        "PRICE_VOLUME_SPIKE"
    ]
    severity: Literal["INFO", "NOTICE", "WARNING", "CRITICAL"]
    headline: str
    body: str
    channels: List[Literal["IN_APP", "EMAIL", "WEB_PUSH", "SMS"]]
    dedupe_key: str
    data_payload: Dict[str, Any] = {}
    is_quiet_hours_eligible: bool = True
    disclaimer: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class ConsentRecord(BaseModel):
    consent_id: str
    user_id: str
    channel: Literal["EMAIL", "SMS", "WEB_PUSH", "IN_APP"]
    consent_type: Literal["EXPRESS_OPT_IN", "DOUBLE_OPT_IN_SMS", "IMPLIED_TRANSACTIONAL"]
    jurisdiction: Literal["CA", "US"]
    ip_address: str
    user_agent: str
    granted_at: str
    expires_at: Optional[str] = None
    revoked_at: Optional[str] = None
    unsubscribe_token: str
    evidence_text: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class AlertPolicyConfig(BaseModel):
    quiet_hours_enabled: bool = True
    quiet_hours_start: str = "21:00"
    quiet_hours_end: str = "07:00"
    user_timezone: str = "America/Vancouver"
    max_alerts_per_day_email: int = 10
    max_alerts_per_day_sms: int = 5
    cooldown_minutes_per_symbol: int = 120

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class AlertDeliveryTelemetry(BaseModel):
    p95_latency_email_seconds: float
    p95_latency_in_app_seconds: float
    bounce_rate_pct: float
    monthly_opt_out_rate_pct: float
    total_delivered_24h: int
    total_suppressed_quiet_hours: int
    total_suppressed_budget: int
    total_suppressed_cooldown: int

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class CitationSpan(BaseModel):
    citation_id: str
    doc_ref: str
    form_type: str
    section: str
    filing_date: str
    start_char: int
    end_char: int
    verbatim_text: str
    is_verified: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class SectionDiffRecord(BaseModel):
    diff_id: str
    symbol: str
    section: str
    current_filing: str
    prior_filing: str
    current_date: str
    prior_date: str
    significance_score: int
    added_items: List[Dict[str, Any]]
    removed_items: List[Dict[str, Any]]
    material_shifts: List[Dict[str, Any]]
    summary: str
    citation: CitationSpan

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class GuidanceTargetRecord(BaseModel):
    symbol: str
    metric: str
    period: str
    range_low: float
    range_high: float
    consensus: Optional[float] = None
    comparison_vs_consensus: Literal["ABOVE", "IN_LINE", "BELOW", "UNTRACKED"] = "IN_LINE"
    verbatim_excerpt: str
    citation: CitationSpan

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class ManagementChangeRecord(BaseModel):
    symbol: str
    event_type: Literal["DEPARTURE", "APPOINTMENT", "PROMOTION", "RETIREMENT"]
    executive_name: str
    title: str
    effective_date: str
    filing_ref: str
    citation: CitationSpan

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class ModelCard(BaseModel):
    model_id: str
    name: str
    version: str
    task: str
    architecture: str
    context_window: int
    # HONESTY OVERHAUL (Phase 2): these were non-optional floats and every model
    # card supplied 100.0 and 0.00 as if measured. They are now optional; None
    # means no measurement exists, which is the true state.
    citation_resolution_pct: Optional[float] = None
    hallucination_rate_pct: Optional[float] = None
    cost_per_query_usd: float
    intended_use: str
    out_of_scope: str
    bias_considerations: str
    prompt_versions: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ==========================================
# PHASE 12: PRODUCTION SCALING & ENTITLEMENTS SCHEMAS
# ==========================================


class UserEntitlementRecord(BaseModel):
    user_id: str
    data_class: Literal["RETAIL_NON_PROFESSIONAL", "PROFESSIONAL_INSTITUTIONAL", "INTERNAL_SYSTEM"]
    jurisdiction: Literal["US", "CA", "GLOBAL"]
    entitled_venues: List[str]
    monthly_exchange_fee_usd: float
    status: Literal["ACTIVE", "SUSPENDED", "PENDING_VERIFICATION"] = "ACTIVE"
    last_attestation_date: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class ExchangeAuditDeclaration(BaseModel):
    reporting_period: str
    exchange_authority: Literal["TMX_DATALINX", "NASDAQ_BASIC", "NYSE_CTA"]
    non_pro_subscribers: int
    pro_subscribers: int
    total_payable_usd: float
    compliance_certification: str
    audit_status: Literal["VERIFIED", "SUBMITTED", "PENDING"] = "VERIFIED"

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class DisasterRecoveryDrillRecord(BaseModel):
    drill_id: str
    target_region: str
    scenario: str
    rto_target_minutes: float
    rto_actual_minutes: float
    rpo_target_minutes: float
    rpo_actual_minutes: float
    outcome: Literal["PASSED", "WARNING", "FAILED"] = "PASSED"
    executed_at: str
    validation_hash: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class TierUnitEconomics(BaseModel):
    tier_name: Literal["FREE_COMMUNITY", "PRO_RESEARCHER", "INSTITUTIONAL_DESK"]
    mrr_per_user_usd: float
    cogs_infra_usd: float
    cogs_data_licensing_usd: float
    cogs_ai_inference_usd: float
    gross_margin_pct: float
    concurrency_capacity_p95_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class SOC2ControlAudit(BaseModel):
    control_id: str
    title: str
    domain: Literal["SECURITY", "AVAILABILITY", "CONFIDENTIALITY", "PROCESSING_INTEGRITY"]
    status: Literal["COMPLIANT", "AUDITED", "NOT_APPLICABLE"] = "COMPLIANT"
    evidence_summary: str
    last_tested: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ==========================================
# PHASE 13: IDIOSYNCRATIC ASSET FINGERPRINTING & STATIONARITY SCHEMAS
# ==========================================

MicrostructureArchetype = Literal[
    "ARCHETYPE_A_TECH_GAMMA",
    "ARCHETYPE_B_COMMODITY_CYCLICAL",
    "ARCHETYPE_C_BANK_REGULATED",
    "ARCHETYPE_D_CROSS_BORDER_GROWTH",
    "ARCHETYPE_E_DEFENSIVE_YIELD",
]


class AssetFingerprint(BaseModel):
    symbol: str
    company_name: str
    market: Literal["US", "CA"]
    archetype: MicrostructureArchetype
    archetype_label: str
    hurst_exponent: float
    hurst_class: Literal["TRENDING", "RANDOM_WALK", "MEAN_REVERTING"]
    fractional_d_order: float
    memory_retention_pct: float
    fractal_dimension_index: float
    amihud_illiquidity: float
    dominant_cycle_bars: int
    gjr_garch_gamma: float
    last_updated: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ==========================================
# PHASE 14: ADAPTIVE CONFORMAL PREDICTION (ACI) SCHEMAS
# ==========================================


class AdaptiveConformalBounds(BaseModel):
    symbol: str
    nominal_coverage_pct: float
    realized_coverage_pct: float
    current_price: float
    conformal_lower_stop: float
    conformal_median_path: float
    conformal_upper_target: float
    stop_distance_pct: float
    target_distance_pct: float
    conformal_risk_reward_ratio: float
    bandwidth_atr_multiple: float
    adapted_alpha: float
    volatility_expansion_warning: bool
    invalidation_status: Literal["BOUNDS_INTACT", "LOWER_BREACH_STOPPED", "UPPER_EXHAUSTION_REACHED"] = "BOUNDS_INTACT"
    calibrated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ==========================================
# PHASE 15: DUAL-LISTED PARITY & BASIS SCHEMAS
# ==========================================


class DualListedParityRecord(BaseModel):
    tsx_symbol: str
    us_symbol: str
    us_exchange: str
    tsx_close_cad: float
    us_close_usd: float
    boc_fx_rate: float
    implied_cad_price: float
    basis_spread_pct: float
    basis_spread_bps: float
    basis_zscore_60d: float
    parity_state: Literal["PARITY_EQUILIBRIUM", "MILD_DISPARITY", "STATISTICAL_STRETCH"]
    cointegration_beta: float
    cointegration_alpha: float
    is_cointegrated: bool
    adf_t_stat: float
    adf_pvalue: float
    half_life_days: float
    volume_ratio_tsx_to_us: float
    primary_liquidity_center: Literal["TSX", "NYSE", "BALANCED"]
    actionable_arbitrage_friction: bool
    as_of_date: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class DualListedFeed(BaseModel):
    as_of_date: str
    boc_valet_fx_usdcad: float
    total_pairs_tracked: int
    cointegration_rate_pct: float
    average_basis_spread_bps: float
    pairs: List[DualListedParityRecord]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ==========================================
# PHASE 16: CPCV & BENJAMINI-HOCHBERG SCHEMAS
# ==========================================


class FDRGatingRecord(BaseModel):
    strategy_id: str
    strategy_name: str
    status: str
    total_trades: int
    mean_trade_return_pct: float
    sharpe_ratio: float
    t_statistic: float
    raw_p_value: float
    fdr_rank: int
    fdr_critical_threshold: float
    fdr_verdict: Literal["FDR_PASSED", "REJECTED_SELECTION_BIAS"]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class CPCVPathRecord(BaseModel):
    path_id: int
    test_blocks: List[int]
    best_is_strategy: str
    oos_rank: int
    oos_rank_percentile: float
    is_rank_inverted: bool

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class CPCVValidationSummary(BaseModel):
    total_strategies_evaluated: int
    total_cpcv_paths: int
    num_timeline_blocks: int
    embargo_days: int
    empirical_pbo: float
    # HONESTY OVERHAUL (Phase 1): NOT_INFORMATIVE_NO_STRATEGY_PROFITABLE_OOS is
    # emitted when no strategy is profitable out-of-sample. In that state a low
    # PBO is an artefact of a uniformly losing trial set rather than evidence of
    # sound research, so it must never be banded as LOW_OVERFITTING_RISK.
    pbo_evaluation: Literal[
        "LOW_OVERFITTING_RISK",
        "MODERATE_OVERFITTING_RISK",
        "HIGH_OVERFITTING_RISK",
        "NOT_INFORMATIVE_NO_STRATEGY_PROFITABLE_OOS",
    ]
    #: False when no strategy is profitable out-of-sample, i.e. when the PBO
    #: value above should not be read as a statement about overfitting risk.
    pbo_informative: bool = True
    profitable_strategies_oos: List[str] = []
    credible_profitable_strategies_oos: List[str] = []
    target_fdr_q: float
    fdr_passed_count: int
    fdr_rejected_count: int
    calibrated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class CPCVFeed(BaseModel):
    summary: CPCVValidationSummary
    fdr_gating_table: List[FDRGatingRecord]
    cpcv_paths: List[CPCVPathRecord]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ==========================================
# PHASE 17: LIGHTGBM & EXACT TREESHAP SCHEMAS
# ==========================================


class FeatureAttributionDetail(BaseModel):
    feature_name: str
    feature_label: str
    feature_value: float
    shap_contribution: float
    direction: Literal["POSITIVE", "NEGATIVE", "NEUTRAL"]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class SymbolSHAPAttribution(BaseModel):
    symbol: str
    base_value: float
    model_score: float
    top_drivers: List[FeatureAttributionDetail]
    top_detractors: List[FeatureAttributionDetail]
    all_attributions: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class GlobalFeatureImportance(BaseModel):
    feature_name: str
    feature_label: str
    mean_abs_shap: float
    relative_importance_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class SHAPValidationFeed(BaseModel):
    as_of_date: str
    model_type: str
    base_value: float
    total_securities_scored: int
    additivity_error_max: float
    global_feature_importance: List[GlobalFeatureImportance]
    symbol_attributions: List[SymbolSHAPAttribution]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ==========================================
# PHASE 18: IDIOSYNCRATIC RISK MATRIX SCHEMAS
# ==========================================


class IdiosyncraticRiskProfile(BaseModel):
    symbol: str
    risk_posture: Literal["NORMAL_EQUILIBRIUM", "ELEVATED_CAUTION", "DEFENSIVE_DE_RISK", "IMMEDIATE_INVALIDATION"]
    position_size_multiplier: float
    hurst_flip_alert: bool
    hurst_exponent: float
    conformal_stop_price: float
    conformal_ratchet_recommended: bool
    effective_stop_price: float
    volatility_expansion_alert: bool
    cross_border_parity_stretch: bool
    basis_spread_bps: Optional[float]
    basis_zscore: Optional[float]
    shap_detractor_drag_pts: float
    primary_risk_driver: str
    actionable_mitigation: str
    as_of_date: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class IdiosyncraticRiskMatrixFeed(BaseModel):
    as_of_date: str
    total_securities_monitored: int
    normal_equilibrium_count: int
    elevated_caution_count: int
    defensive_de_risk_count: int
    immediate_invalidation_count: int
    average_size_multiplier: float
    profiles: List[IdiosyncraticRiskProfile]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ==========================================
# PHASE 23: TRIPLE-BARRIER META-LABELING SCHEMAS
# ==========================================


class TripleBarrierRecord(BaseModel):
    event_id: str
    symbol: str
    signal_date: str
    entry_date: str
    entry_price: float
    upper_barrier: float
    lower_barrier: float
    exit_date: str
    exit_price: float
    exit_reason: Literal["UPPER_BARRIER", "LOWER_BARRIER", "TIME_BARRIER"]
    holding_days: int
    return_pct: float
    r_multiple: float
    label: int  # 1 for success, 0 for failure
    partition: Literal["TRAIN", "VALIDATION", "TEST"]
    features: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class MetaLabelDatasetSummary(BaseModel):
    as_of_date: str
    total_samples: int
    train_samples: int
    val_samples: int
    test_samples: int
    positive_samples: int
    negative_samples: int
    positive_rate_pct: float
    mean_holding_days: float
    mean_return_pct_positive: float
    mean_return_pct_negative: float
    feature_count: int
    feature_names: List[str]
    generated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class MetaLabelFeed(BaseModel):
    summary: MetaLabelDatasetSummary
    sample_records: List[TripleBarrierRecord]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ==========================================
# PHASE 23.2: META-LABEL CLASSIFIER & GATING SCHEMAS
# ==========================================


class FeatureImportanceItem(BaseModel):
    feature_name: str
    importance_weight: float
    directional_impact: Literal["POSITIVE", "NEGATIVE"]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class MetaGatingVerdict(BaseModel):
    symbol: str
    meta_probability: float
    action: Literal["HIGH_CONVICTION_PROCEED", "MODERATE_PROCEED", "CAUTION_THROTTLE", "GATED_EXCLUDE"]
    size_multiplier: float
    primary_driver: str
    calibrated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class MetaLabelModelMetrics(BaseModel):
    model_id: str
    model_architecture: str
    train_auc: float
    validation_auc: float
    test_auc: float
    brier_score: float
    total_training_samples: int
    top_features: List[FeatureImportanceItem]
    calibrated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class MetaLabelModelFeed(BaseModel):
    metrics: MetaLabelModelMetrics
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ==========================================
# PHASE 23.3: META-LABEL GATING BACKTEST COMPARISON SCHEMAS
# ==========================================


class GatedTradeAuditRecord(BaseModel):
    symbol: str
    signal_date: str
    entry_date: str
    meta_probability: float
    gating_action: str
    size_multiplier: float
    primary_driver: str
    baseline_exit_reason: str
    baseline_net_pnl_usd: float
    baseline_return_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class MetaBacktestComparison(BaseModel):
    baseline_strategy_id: str
    gated_strategy_id: str
    baseline_trades: int
    gated_trades: int
    gated_suppressed_trades: int
    baseline_return_pct: float
    gated_return_pct: float
    return_differential_pct: float
    baseline_sharpe: float
    gated_sharpe: float
    sharpe_differential: float
    baseline_max_drawdown_pct: float
    gated_max_drawdown_pct: float
    max_drawdown_reduction_pct: float
    baseline_win_rate_pct: float
    gated_win_rate_pct: float
    baseline_profit_factor: float
    gated_profit_factor: float
    gated_false_breakouts_avoided: int
    gated_trades_audit: List[GatedTradeAuditRecord]
    generated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class MetaLabelBacktestFeed(BaseModel):
    comparison: MetaBacktestComparison
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ==========================================
# PHASE 24: CROSS-ASSET MACRO REGIME & MARKOV TRANSITION SCHEMAS
# ==========================================


class RegimeTransitionRow(BaseModel):
    from_state: str
    probabilities: Dict[str, float]
    expected_duration_days: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class MarkovTransitionMatrix(BaseModel):
    market: Literal["US", "CA"]
    benchmark_symbol: str
    states: List[str]
    sample_sessions_count: int
    rows: List[RegimeTransitionRow]
    stationary_distribution: Dict[str, float]
    current_state: str
    current_filtered_probability: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class ForwardRegimeProjection(BaseModel):
    horizon_days: int
    projected_distribution: Dict[str, float]
    adverse_hazard_rate: float
    hazard_tier: Literal["LOW_HAZARD", "MODERATE_HAZARD", "ELEVATED_HAZARD", "SEVERE_HAZARD"]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class CrossBorderMacroDivergence(BaseModel):
    us_regime: str
    ca_regime: str
    us_yield_spread_10y_2y: float
    ca_yield_spread_10y_2y: float
    yield_spread_divergence_bps: float
    cad_usd_rate: float
    cad_usd_20d_velocity_pct: float
    regime_synchronization_score: float
    macro_divergence_posture: Literal[
        "SYNCHRONIZED_EXPANSION",
        "ASYMMETRIC_POLICY_CYCLE",
        "CANADIAN_MACRO_LAG",
        "US_OVERHEATING_DIVERGENCE",
        "CROSS_BORDER_STRESS",
    ]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class MacroRegimeFeed(BaseModel):
    as_of_date: str
    generated_at: str
    us_matrix: MarkovTransitionMatrix
    ca_matrix: MarkovTransitionMatrix
    us_forward_projections: List[ForwardRegimeProjection]
    ca_forward_projections: List[ForwardRegimeProjection]
    cross_border_divergence: CrossBorderMacroDivergence
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# =========================================================================
# PHASE 25: REAL-TIME WEBSOCKET STREAMING & TICK-LEVEL MICROSTRUCTURE SCHEMAS
# Lee-Ready (1991), Order Book Imbalance, CVD, Kyle's Lambda, & Liquidity Voids
# =========================================================================

class TickMessage(BaseModel):
    tick_id: str
    symbol: str
    timestamp: str
    price: float
    volume: int
    aggressor_side: Literal["BUY_AGGRESSOR", "SELL_AGGRESSOR", "UNKNOWN"]
    bid: float
    ask: float
    bid_size: int
    ask_size: int

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class OrderBookLevel(BaseModel):
    price: float
    size: int
    order_count: int
    side: Literal["BID", "ASK"]
    depth_tier: int

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class OrderBookSnapshot(BaseModel):
    symbol: str
    timestamp: str
    bids: List[OrderBookLevel]
    asks: List[OrderBookLevel]
    spread_dollars: float
    spread_bps: float
    order_book_imbalance: float
    mid_price: float
    microprice: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class MicrostructureMetrics(BaseModel):
    symbol: str
    timestamp: str
    cvd_total: int
    cvd_1m_delta: int
    cvd_5m_delta: int
    order_book_imbalance: float
    kyle_lambda: float
    rvol_1m: float
    absorption_signal: Literal["NONE", "BULLISH_ABSORPTION", "BEARISH_EXHAUSTION"]
    liquidity_state: Literal["NORMAL", "SPREAD_EXPANSION", "LIQUIDITY_VOID"]
    buyer_volume_pct: float
    seller_volume_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class SymbolMicrostructureDossier(BaseModel):
    symbol: str
    exchange: str
    country: Literal["US", "CA"]
    last_price: float
    order_book: OrderBookSnapshot
    metrics: MicrostructureMetrics
    recent_ticks: List[TickMessage]
    execution_profiles: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class MicrostructureSnapshotFeed(BaseModel):
    as_of_date: str
    generated_at: str
    symbols: Dict[str, SymbolMicrostructureDossier]
    market_summary: Dict[str, Any]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# Phase 25.3: Algorithmic Execution Simulator & Transaction Cost Analysis (TCA) Schemas

ExecutionStrategy = Literal["DIRECT_MARKET", "LIMIT_PASSIVE", "TWAP", "VWAP", "POV_10"]


class ChildOrderSlice(BaseModel):
    slice_idx: int
    offset_sec: int
    shares: int
    projected_price: float
    projected_impact_bps: float
    fee_or_rebate: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class ExecutionPlanResult(BaseModel):
    symbol: str
    strategy: str
    side: Literal["BUY", "SELL"]
    total_shares: int
    arrival_price: float
    expected_effective_price: float
    expected_slippage_per_share: float
    expected_slippage_bps: float
    market_impact_cost: float
    spread_cost: float
    exchange_fees: float
    total_execution_cost: float
    implementation_shortfall_bps: float
    fill_probability_pct: float
    recommended_strategy: str
    maker_taker_status: Literal["TAKER", "MAKER", "MIXED"]
    child_slices: List[ChildOrderSlice]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# Phase 26: Hierarchical Risk Parity (HRP) & Portfolio Optimization Schemas

class HrpAssetAllocation(BaseModel):
    symbol: str
    country: Literal["US", "CA"]
    weight: float
    dollar_allocation: float
    volatility_annualized: float
    marginal_risk_contribution: float
    risk_share_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class HrpAllocationResult(BaseModel):
    as_of_date: str
    generated_at: str
    universe_size: int
    total_capital: float
    allocations: Dict[str, HrpAssetAllocation]
    ordered_symbols: List[str]
    portfolio_volatility_annualized: float
    effective_constituents: float
    diversification_ratio: float
    benchmark_comparisons: Dict[str, Dict[str, float]]
    cluster_linkage: List[List[float]]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# Phase 26.2: Macroeconomic & Historical Scenario Stress-Testing Schemas

class ScenarioImpact(BaseModel):
    scenario_id: str
    name: str
    historical_period: str
    description: str
    macro_factor_shocks: Dict[str, float]
    asset_shocks: Dict[str, float]
    portfolio_pnl_dollars: float
    portfolio_return_pct: float
    benchmark_return_pct: float
    capital_preservation_delta: float
    worst_asset: str
    worst_asset_return_pct: float
    best_asset: str
    best_asset_return_pct: float
    # Provenance for the shock map. The scenario tables carry hand-written shocks for a
    # small set of names; everything else is modelled from its own market beta, and a
    # reader must be able to tell which is which.
    named_shock_count: Optional[int] = None
    modelled_shock_count: Optional[int] = None
    shock_provenance: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class PortfolioStressTestResult(BaseModel):
    as_of_date: str
    generated_at: str
    total_capital: float
    var_95_1d_pct: float
    var_95_1d_dollars: float
    var_99_1d_pct: float
    var_99_1d_dollars: float
    cvar_95_1d_pct: float
    cvar_95_1d_dollars: float
    cvar_99_1d_pct: float
    cvar_99_1d_dollars: float
    var_95_10d_pct: float
    var_95_10d_dollars: float
    cvar_99_10d_pct: float
    cvar_99_10d_dollars: float
    scenarios: Dict[str, ScenarioImpact]
    tail_risk_posture: Literal["LOW_TAIL_RISK", "MODERATE_TAIL_RISK", "ELEVATED_TAIL_RISK", "CRITICAL_TAIL_RISK"]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# Phase 26.3: QUANT INTEL Portfolio Orchestrator & Live Risk Sentinel Schemas

class OrchestratedPosition(BaseModel):
    symbol: str
    country: Literal["US", "CA"]
    conviction_grade: str
    hrp_base_weight: float
    conviction_scalar: float
    final_weight: float
    dollar_allocation: float
    target_shares: int
    arrival_price: float
    # HONESTY OVERHAUL (Phase 2 follow-up): with no fills and no order book there
    # is no measured execution price, slippage or strategy. `arrival_price` is the
    # only observed figure, and `effective_execution_price` falls back to it for
    # sizing. Slippage and strategy are Optional so a required float could not
    # force an invented value back into the feed.
    effective_execution_price: float
    expected_slippage_bps: Optional[float] = None
    execution_strategy: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class PortfolioOrchestrationResult(BaseModel):
    as_of_date: str
    generated_at: str
    total_capital: float
    active_positions_count: int
    deployed_capital: float
    deployed_pct: float
    cash_reserve: float
    cash_reserve_pct: float
    us_weight_pct: float
    ca_weight_pct: float
    positions: Dict[str, OrchestratedPosition]
    portfolio_alerts: List[Dict[str, Any]]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# =========================================================================
# Phase 27: Cross-Border Multi-Asset Factor Risk & Style Attribution Schemas
# =========================================================================

class FactorLoading(BaseModel):
    symbol: str
    market: Literal["US", "CA"]
    market_beta: float
    size_smb: float
    value_hml: float
    momentum_umd: float
    quality_rmw: float
    low_volatility_bab: float
    liquidity_illiq: float
    cad_usd_fx_beta: float
    crude_oil_beta: float
    yield_curve_beta: float
    specific_residual_variance: float
    r_squared: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class FactorRiskSummary(BaseModel):
    factor_name: str
    factor_variance: float
    portfolio_factor_exposure: float
    marginal_contribution_to_risk_pct: float
    percent_of_systematic_risk: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class PortfolioFactorRiskResult(BaseModel):
    as_of_date: str
    generated_at: str
    total_capital: float
    portfolio_annualized_volatility: float
    systematic_volatility: float
    specific_volatility: float
    systematic_risk_share_pct: float
    specific_risk_share_pct: float
    factor_loadings: Dict[str, FactorLoading]
    factor_covariance_matrix: Dict[str, Dict[str, float]]
    factor_risk_summaries: Dict[str, FactorRiskSummary]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# Phase 27.2: Active Style Tilts & Factor Return Attribution Schemas

class FactorTilt(BaseModel):
    factor_key: str
    factor_name: str
    portfolio_exposure: float
    benchmark_exposure: float
    active_tilt: float
    tilt_direction: Literal["OVERWEIGHT", "NEUTRAL", "UNDERWEIGHT"]
    factor_return_1y_pct: float
    pnl_contribution_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class BenchmarkAttribution(BaseModel):
    benchmark_name: str
    portfolio_return_pct: float
    benchmark_return_pct: float
    active_return_pct: float
    tracking_error_pct: float
    information_ratio: float
    factor_return_contribution_pct: float
    specific_alpha_pct: float
    factor_tilts: Dict[str, FactorTilt]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class PortfolioFactorAttributionResult(BaseModel):
    as_of_date: str
    generated_at: str
    total_capital: float
    evaluation_horizon: str
    benchmarks: Dict[str, BenchmarkAttribution]
    top_positive_factors: List[str]
    top_negative_factors: List[str]
    unintentional_biases: List[Dict[str, Any]]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# =============================================================================
# PHASE 28: BLACK-LITTERMAN BAYESIAN REBALANCER SCHEMAS
# =============================================================================

class BlackLittermanView(BaseModel):
    view_id: str
    symbol: str
    direction: Literal["BULLISH", "BEARISH", "OUTPERFORM", "UNDERPERFORM"]
    view_type: Literal["ABSOLUTE", "RELATIVE"]
    relative_symbol: Optional[str] = None
    view_return_pct: float
    confidence_pct: float
    implied_prior_return_pct: float
    posterior_expected_return_pct: float
    attribution_source: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class BayesianAssetAllocation(BaseModel):
    symbol: str
    market: Literal["US", "CA"]
    prior_weight: float
    unconstrained_weight: float
    constrained_weight: float
    target_capital: float
    prior_expected_return_pct: float
    posterior_expected_return_pct: float
    delta_weight_pct: float
    turnover_contribution_pct: float
    marginal_utility: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class TurnoverFrontierPoint(BaseModel):
    turnover_limit_pct: float
    portfolio_expected_return_pct: float
    portfolio_volatility_pct: float
    sharpe_ratio: float
    one_way_turnover_pct: float
    estimated_transaction_cost_bps: float
    active_share_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class PortfolioBayesianResult(BaseModel):
    as_of_date: str
    generated_at: str
    total_capital: float
    risk_aversion: float
    tau: float
    views_count: int
    views: List[BlackLittermanView]
    allocations: Dict[str, BayesianAssetAllocation]
    prior_portfolio_return_pct: float
    posterior_portfolio_return_pct: float
    prior_portfolio_volatility_pct: float
    posterior_portfolio_volatility_pct: float
    total_one_way_turnover_pct: float
    total_transaction_cost_bps: float
    total_transaction_cost_dollars: float
    estimation_error_trace_ratio: float
    turnover_frontier: List[TurnoverFrontierPoint]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# =============================================================================
# PHASE 29: CROSS-BORDER DUAL-CURRENCY & OPTIMAL FX HEDGING SCHEMAS
# =============================================================================

class CipForwardPoint(BaseModel):
    tenor: Literal["1M", "3M", "6M", "12M"]
    days: int
    boc_rate_pct: float
    fed_rate_pct: float
    interest_diff_bps: float
    spot_fx: float
    forward_fx: float
    forward_points_pips: float
    cip_basis_bps: float
    # The basis above is NOT measured. This platform observes no cross-currency basis
    # swap quotes; the figure is a standing modelling assumption (see the engine) and
    # travels with the value so no consumer can mistake it for an observation.
    cip_basis_is_modelled_assumption: bool = True
    cip_basis_assumption_note: str = (
        "Modelled assumption, not measured. This platform holds no cross-currency basis "
        "swap quotes. The value is a fixed -8.5 bps USD funding premium tilted by "
        "-3.5 bps per year of tenor, chosen as a plausible order of magnitude. Do not "
        "treat it as market data."
    )

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class OptimalHedgeRatioSummary(BaseModel):
    portfolio_base_currency: Literal["CAD", "USD"]
    unhedged_portfolio_volatility_pct: float
    fully_hedged_portfolio_volatility_pct: float
    optimal_hedge_ratio: float
    optimal_hedged_portfolio_volatility_pct: float
    risk_reduction_pct: float
    cross_asset_fx_correlation: float
    hedging_drag_bps: float
    hedging_posture: Literal["PARTIAL_NATURAL_HEDGE", "FULL_HEDGE_RECOMMENDED", "UNHEDGED_OPTIMAL"]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class DualListedArbitrageOpportunity(BaseModel):
    symbol: str
    us_symbol: str
    name: str
    tsx_price_cad: float
    nyse_price_usd: float
    fx_rate: float
    implied_parity_cad: float
    basis_spread_bps: float
    round_trip_friction_bps: float
    net_arbitrage_bps: float
    routing_recommendation: Literal["EXECUTE_TSX", "EXECUTE_NYSE", "PARITY_EFFICIENT"]
    liquidity_center: Literal["TSX_DOMINANT", "US_DOMINANT", "BALANCED"]
    volume_ratio_tsx_us: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class CrossBorderFxFeed(BaseModel):
    as_of_date: str
    generated_at: str
    # Dimensionally explicit on purpose. The previous names (spot_cad_usd /

    # spot_usd_cad) were backwards: spot_cad_usd held 1.4298, i.e. Canadian dollars

    # per US dollar, which the conventional reading of "CADUSD" inverts. Consumers

    # had to sniff the magnitude to work out which field was which.
    spot_cad_per_usd: Optional[float] = None
    spot_usd_per_cad: Optional[float] = None
    fx_source_status: str = "UNKNOWN"
    boc_policy_rate_pct: float
    fed_funds_rate_pct: float
    policy_rate_differential_bps: float
    forward_curve: List[CipForwardPoint]
    cad_base_hedging: OptimalHedgeRatioSummary
    usd_base_hedging: OptimalHedgeRatioSummary
    dual_listed_arbitrage: List[DualListedArbitrageOpportunity]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# =========================================================================
# PHASE 30: OPTIONS VOLATILITY SURFACE & GEX INTELLIGENCE SCHEMAS
# =========================================================================

class OptionStrikeGex(BaseModel):
    strike: float
    call_oi: int
    put_oi: int
    call_gamma: float
    put_gamma: float
    call_gex_millions: float
    put_gex_millions: float
    net_gex_millions: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class VolatilitySmilePoint(BaseModel):
    moneyness_pct: float
    strike: float
    implied_volatility_pct: float
    delta: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class TermVolatilitySurface(BaseModel):
    tenor_label: Literal["7D", "30D", "60D", "90D", "180D"]
    days_to_expiry: int
    atm_iv_pct: float
    skew_25d_pct: float
    butterfly_25d_pct: float
    smile_points: List[VolatilitySmilePoint]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class TickerOptionsDossier(BaseModel):
    symbol: str
    name: str
    exchange_market: Literal["US_CBOE", "CA_MX"]
    currency: Literal["USD", "CAD"]
    underlying_spot_price: float
    net_gex_millions: float
    gamma_regime: Literal["LONG_GAMMA", "SHORT_GAMMA", "TRANSITION_ZONE"]
    gamma_flip_strike: float
    distance_to_gamma_flip_pct: float
    max_pain_strike: float
    put_call_ratio_oi: float
    put_call_ratio_volume: float
    thirty_day_atm_iv_pct: float
    thirty_day_skew_pct: float
    skew_percentile_1y: float
    skew_zscore: float
    market_maker_posture: Literal["SUPPRESSING_VOLATILITY", "AMPLIFYING_VOLATILITY", "NEUTRAL_REBALANCING"]
    volatility_surface: List[TermVolatilitySurface]
    strike_gex_distribution: List[OptionStrikeGex]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class OptionsIntelligenceFeed(BaseModel):
    as_of_date: str
    generated_at: str
    us_cboe_aggregate_net_gex_millions: float
    ca_mx_aggregate_net_gex_millions: float
    symbols_monitored: List[str]
    dossiers: Dict[str, TickerOptionsDossier]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# =========================================================================
# PHASE 31: SOVEREIGN YIELD CURVE & TERM PREMIUM DECOMPOSITION SCHEMAS
# =========================================================================

class SovereignYieldPoint(BaseModel):
    tenor: Literal["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
    maturity_years: float
    ust_yield_pct: float
    goc_yield_pct: float
    spread_bps: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class NelsonSiegelParameters(BaseModel):
    beta0_level: float
    beta1_slope: float
    beta2_curvature: float
    tau: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class TermPremiumDecomposition(BaseModel):
    tenor: Literal["2Y", "5Y", "10Y", "30Y"]
    maturity_years: float
    nominal_yield_pct: float
    risk_neutral_rate_path_pct: float
    term_premium_pct: float
    term_premium_bps: float
    ten_day_change_bps: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class SovereignCurveProfile(BaseModel):
    jurisdiction: Literal["US", "CA"]
    currency: Literal["USD", "CAD"]
    slope_2y10y_bps: float
    slope_3m10y_bps: float
    slope_5y30y_bps: float
    curve_regime: Literal["BEAR_STEEPENER", "BULL_STEEPENER", "BEAR_FLATTENER", "BULL_FLATTENER", "INVERTED", "NORMAL"]
    nss_params: NelsonSiegelParameters
    term_premium_decompositions: List[TermPremiumDecomposition]
    yield_points: List[SovereignYieldPoint]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class SovereignYieldFeed(BaseModel):
    as_of_date: str
    generated_at: str
    us_profile: SovereignCurveProfile
    ca_profile: SovereignCurveProfile
    cross_border_yield_curve: List[SovereignYieldPoint]
    ten_year_spread_bps: float
    two_year_spread_bps: float
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()
























# ==========================================
# PHASE 32: DARK POOL, OFF-EXCHANGE LIQUIDITY & SHORT ACTIVITY SCHEMAS
#
# LICENSING DETERMINATIONS (locked 2026-10-01):
#   D1 -> (b) Short-sale metrics are gated behind a RESEARCH_ONLY / non-commercial
#             entitlement tier. FINRA Daily Short Sale Volume is expressly
#             "free for non-commercial use" and may not be commercially
#             redistributed, so short fields never enter commercial feeds unentitled.
#   D2 -> (b) ATS / dark-pool participation share is computed and displayed for
#             reference ONLY, and is excluded from every scoring path and every
#             sentinel predicate. It is never a scoring input.
# ==========================================


class OffExchangeVolumePoint(BaseModel):
    """Off-exchange (TRF / non-ATS) volume share with 60-day self-standardization."""

    symbol: str
    country: Literal["US", "CA"]
    consolidated_volume: int
    off_exchange_volume: int
    ovr_pct: float
    ovr_zscore_60d: float
    ovr_regime: Literal["NORMAL", "ELEVATED", "EXTREME"]
    # DECISION 2(b): informational only. Excluded from all scoring and sentinels.
    ats_share_pct_reference_only: Optional[float] = None
    ats_share_scoring_eligible: Literal[False] = False

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class BlockTradeCluster(BaseModel):
    """Institutional block clustering with signed accumulation/distribution impression."""

    block_count: int
    block_volume: int
    bti_pct: float
    bti_zscore_60d: float
    avg_block_shares: int
    signed_impression: Literal["ACCUMULATION", "DISTRIBUTION", "NEUTRAL"]
    price_vs_resistance_pct: float
    rangebound_near_resistance: bool

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class ShortActivityProfile(BaseModel):
    """
    Short activity triad (SVR z-score, short-interest ratio, days-to-cover).

    DECISION 1(b): This entire block is RESEARCH_ONLY / non-commercial. It is
    published only under a research-only entitlement and must never be carried
    in a commercially redistributable payload.
    """

    entitlement_required: Literal["RESEARCH_ONLY_NON_COMMERCIAL"] = "RESEARCH_ONLY_NON_COMMERCIAL"
    commercially_redistributable: Literal[False] = False
    svr_pct: float
    svr_zscore_60d: float
    short_interest_shares: int
    short_interest_ratio_pct: float
    days_to_cover: float
    delta_short_interest_z: float
    # Squeeze composite: multi-factor by construction, never a single-indicator trigger.
    squeeze_score: float
    squeeze_regime: Literal["DORMANT", "BUILDING", "ELEVATED", "CASCADE_RISK"]
    internalization_bias_note: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class LiquidityFragmentationProfile(BaseModel):
    """Venue-concentration Herfindahl index feeding Phase 25 slippage governance."""

    venue_count: int
    top_venue: str
    top_venue_share_pct: float
    venue_hhi: float
    liquidity_fragmentation_index: float
    fragmentation_regime: Literal["CONCENTRATED", "MODERATE", "FRAGMENTED"]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class DarkPoolLiquidityDossier(BaseModel):
    """Per-symbol off-exchange liquidity intelligence dossier."""

    symbol: str
    country: Literal["US", "CA"]
    sector: str
    market_cap_millions: float
    average_daily_volume: int
    off_exchange: OffExchangeVolumePoint
    block_cluster: BlockTradeCluster
    fragmentation: LiquidityFragmentationProfile
    # None unless the caller holds a research-only entitlement (DECISION 1(b)).
    short_activity: Optional[ShortActivityProfile] = None
    composite_stealth_liquidity_score: float
    primary_liquidity_concern: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class DataEntitlementGate(BaseModel):
    """
    Machine-readable licensing gate carried on every Phase 32 feed so that
    downstream consumers can enforce the commercial posture without re-deriving it.
    """

    short_metrics_license_class: Literal["RESEARCH_ONLY_NON_COMMERCIAL"] = "RESEARCH_ONLY_NON_COMMERCIAL"
    short_metrics_commercial_redistribution_permitted: Literal[False] = False
    short_metrics_source: str
    ats_share_excluded_from_scoring: Literal[True] = True
    ats_share_exclusion_reason: str
    attribution: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class DarkPoolIntelligenceFeed(BaseModel):
    as_of_date: str
    generated_at: str
    universe_count: int
    aggregate_us_off_exchange_share_pct: float
    aggregate_ca_off_exchange_share_pct: float
    aggregate_block_trade_intensity_pct: float
    dossiers: Dict[str, DarkPoolLiquidityDossier]
    entitlement_gate: DataEntitlementGate
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()
# ==========================================
# PHASE 33: MULTI-HORIZON VOLATILITY FORECASTING & VARIANCE RISK PREMIUM SCHEMAS
#
# LICENSING DETERMINATION (locked 2026-10-01):
#   Cboe VIX index levels are licensed commercial index data ("For Cboe Global
#   Indices Feed fees, please contact IndexData@cboe.com", Cboe Market Data
#   Policies effective July 1, 2026). This phase therefore computes the Variance
#   Risk Premium entirely from internally derived inputs -- Phase 30 BSM implied
#   volatility and platform-computed realized volatility from bar_1d OHLC -- and
#   carries no Cboe index value, name, or reference in any feed or UI.
# ==========================================


class RealizedVolatilityEstimates(BaseModel):
    """Four independent realized-volatility estimators computed on real bar_1d OHLC."""

    close_to_close_pct: float
    parkinson_pct: float
    garman_klass_pct: float
    yang_zhang_pct: float
    # Spread across estimators is itself a model-uncertainty signal.
    estimator_dispersion_pct: float
    most_efficient_estimator: Literal["CLOSE_TO_CLOSE", "PARKINSON", "GARMAN_KLASS", "YANG_ZHANG"]
    bars_used: int

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class GarchModelFit(BaseModel):
    """Maximum-likelihood fit of one GARCH-family variant."""

    variant: Literal["GARCH_1_1", "EGARCH_1_1", "GJR_GARCH_1_1"]
    omega: float
    alpha: float
    beta: float
    gamma: float
    # alpha + beta (+ gamma/2 for GJR) -- the volatility shock persistence.
    persistence: float
    half_life_days: Optional[float]
    log_likelihood: float
    aic: float
    converged: bool

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class VolatilityModelSelection(BaseModel):
    """AIC-based selection across the three GARCH-family variants."""

    best_variant: Literal["GARCH_1_1", "EGARCH_1_1", "GJR_GARCH_1_1"]
    best_aic: float
    aic_delta_to_runner_up: float
    # Asymmetry is economically meaningful only if the leverage term is material.
    asymmetry_material: bool
    fits: List[GarchModelFit]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class HarRvModel(BaseModel):
    """Corsi (2009) Heterogeneous Autoregressive Realized Volatility model."""

    beta_daily: float
    beta_weekly: float
    beta_monthly: float
    r_squared: float
    forecast_1d_pct: float
    forecast_5d_pct: float
    forecast_22d_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class VolatilityRegimeProfile(BaseModel):
    regime: Literal["LOW", "NORMAL", "ELEVATED", "CRISIS"]
    conditional_vol_pct: float
    baseline_20d_pct: float
    baseline_ratio: float
    vol_of_vol_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class VarianceRiskPremiumProfile(BaseModel):
    """
    VRP = IV^2 - RV^2. Available only for symbols with a Phase 30 options surface;
    the remaining universe receives RV and GARCH forecasts but no fabricated IV.
    """

    available: bool
    implied_vol_pct: Optional[float] = None
    realized_vol_pct: Optional[float] = None
    vrp_variance_pts: Optional[float] = None
    vrp_vol_pts: Optional[float] = None
    vrp_zscore_252d: Optional[float] = None
    seller_edge: Optional[Literal["FAVOURABLE", "NEUTRAL", "ADVERSE"]] = None
    unavailable_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class VolatilityForecastDossier(BaseModel):
    symbol: str
    country: Literal["US", "CA"]
    return_window_start: str
    return_window_end: str
    realized: RealizedVolatilityEstimates
    model_selection: VolatilityModelSelection
    har_rv: HarRvModel
    regime: VolatilityRegimeProfile
    vrp: VarianceRiskPremiumProfile
    primary_volatility_concern: str

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class VolatilityVrpFeed(BaseModel):
    as_of_date: str
    generated_at: str
    universe_count: int
    vrp_coverage_count: int
    median_realized_vol_pct: float
    median_vrp_variance_pts: Optional[float]
    # Machine-checkable licensing posture: no Cboe index reference anywhere.
    cboe_index_reference_free: Literal[True] = True
    dossiers: Dict[str, VolatilityForecastDossier]
    disclaimers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()
