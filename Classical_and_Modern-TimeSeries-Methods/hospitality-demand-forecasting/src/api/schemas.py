"""Pydantic request and response contracts for the REST API."""
from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelName = Literal["tft", "nhits", "xgboost", "mult_pickup", "ensemble"]


class TrajectoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    property_id: str = Field(examples=["PROP_URBAN_CONV"])
    market_segment: str = Field(examples=["Transient_BAR"])
    stay_date: date = Field(examples=["2026-11-18"])
    current_lead_time: int = Field(ge=1, le=90, examples=[30])
    current_otb_rooms: Optional[float] = Field(None, ge=0, description="Defaults to the stored snapshot")
    current_otb_revenue: Optional[float] = Field(None, ge=0, description="Defaults to the stored snapshot")
    published_bar: Optional[float] = Field(None, gt=0, le=5000)
    event_flag: Optional[int] = Field(None, ge=0, le=1)
    model_name: ModelName = "ensemble"
    include_bar_sweep: bool = False


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    property_id: str = Field(examples=["PROP_URBAN_CONV"])
    start_date: date = Field(examples=["2026-11-10"])
    n_days: int = Field(14, ge=1, le=31)
    market_segments: Optional[list[str]] = Field(None, min_length=1)
    current_lead_time: int = Field(14, ge=1, le=90)
    model_name: ModelName = "ensemble"
    reconciliation: Literal["mint", "bottom_up"] = "mint"


class FlowRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    property_id: str = Field(examples=["PROP_URBAN_CONV"])
    market_segment: str = Field(examples=["Transient_BAR"])
    stay_date: date = Field(examples=["2026-11-18"])
    current_lead_time: int = Field(30, ge=1, le=90)


class FlowResponse(BaseModel):
    property_id: str
    market_segment: str
    stay_date: date
    lead_time: int
    data: dict
    unconstraining: dict
    features: dict
    forecasts: list[dict]
    production_trajectory: list[dict]
    revenue: dict
    reconciliation: list[dict]
    stage_metrics: dict


class TrajectoryPoint(BaseModel):
    lead_time: int
    p10: float
    p50: float
    p90: float
    mult_pickup: float
    fourier: float
    actual: Optional[float] = None


class HistoryPoint(BaseModel):
    lead_time: int
    otb_rooms: float


class SweepPoint(BaseModel):
    published_bar: float
    final_rooms: float
    occupancy_pct: float
    marginal_adr: float
    total_revenue: float


class CompressionPoint(BaseModel):
    occupancy_pct: float
    adr: float


class TrajectoryResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    property_id: str
    market_segment: str
    stay_date: date
    current_lead_time: int
    model_name: str
    data_status: Literal["training", "calibration", "future"]
    capacity: int
    current_otb_rooms: float
    current_otb_revenue: float
    published_bar: float
    event_flag: int
    history: list[HistoryPoint]
    trajectory: list[TrajectoryPoint]
    unconstrained_demand_p50: float
    final_rooms: float
    pickup_rooms: float
    marginal_adr: float
    total_revenue: float
    property_occupancy_pct: float
    mult_pickup_final: float
    fourier_final: float
    actual_final: Optional[float] = None
    sold_out_lead: Optional[int] = None
    bar_sweep: Optional[list[SweepPoint]] = None
    compression_history: Optional[list[CompressionPoint]] = None


class BatchRow(BaseModel):
    stay_date: date
    market_segment: str
    otb_rooms: float
    base_rooms: float
    reconciled_rooms: float
    sellable_rooms: float
    marginal_adr: float
    total_revenue: float


class AggregateRow(BaseModel):
    stay_date: date
    level: Literal["property", "portfolio"]
    base_rooms: float
    bottom_up_rooms: float
    reconciled_rooms: float


class BatchResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    property_id: str
    capacity: int
    model_name: str
    reconciliation: str
    current_lead_time: int
    rows: list[BatchRow]
    aggregates: list[AggregateRow]


class HealthResponse(BaseModel):
    status: str
    version: str
    device: dict
    loaded_artifacts: list[str]


class _Meta(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def passthrough(cls, value):
        return value


class MetadataResponse(_Meta):
    properties: list[dict]
    market_segments: list[str]
    models: list[str]
    eval_leads: list[int]
    min_stay_date: date
    max_stay_date: date
    last_history_date: date
    scenarios: list[dict]
    flow_examples: list[dict]
    flow_min_date: date
    flow_max_date: date
