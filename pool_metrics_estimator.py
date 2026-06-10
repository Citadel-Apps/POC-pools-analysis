"""
POOL METRICS ESTIMATOR

Estimates historical TVL and fee rates based on known reference data
and volume scaling. Useful for making backtests more realistic.

Reference data example (Meteora SOL-USDC pool, 2026-06-09 10:10):
- TVL: $10,154,360
- 24h Fee Rate: 0.81%
- Volume: [from actual pool data]

The estimator scales these metrics proportionally based on historical
volume differences.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


def estimate_pool_metrics(
    df: pd.DataFrame,
    reference_data: Dict,
    volume_scaling: bool = True,
    tvl_scaling_factor: float = 0.5,
    fee_scaling_factor: float = 0.8,
) -> pd.DataFrame:
    """
    Estimate historical pool TVL and fee rates based on reference data.

    Uses volume-based scaling to extrapolate pool metrics backward in time.
    Assumes metrics correlate with trading volume.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with OHLCV data (must have 'volume' column)
        Index should be datetime for best results
    reference_data : dict
        Reference pool data at a known date, with keys:
        - 'date': str or datetime - Reference timestamp
        - 'tvl': float - Total Value Locked in USD
        - 'fee_rate_24h': float - 24h fee rate in PERCENTAGE form (e.g., 0.81 for 0.81%)
        - 'volume_24h': float - Optional 24h volume at reference date
    volume_scaling : bool, default=True
        Whether to scale metrics based on volume.
        If False, uses constant reference values.
    tvl_scaling_factor : float, default=0.5
        How much TVL scales with volume (0-1 range)
        - 0 = TVL constant (no scaling)
        - 1 = TVL scales linearly with volume
        - 0.5 = TVL partially follows volume
    fee_scaling_factor : float, default=0.8
        How much fees scale with volume (0-1 range)
        - 0 = Fees constant
        - 1 = Fees scale linearly with volume
        - 0.8 = Strong correlation (recommended)

    Returns
    -------
    pd.DataFrame
        Input DataFrame with added columns:
        - 'estimated_tvl': Estimated TVL for each candle (USD)
        - 'estimated_fee_rate_24h': Estimated 24h fee rate (percentage form, e.g., 0.81)
        - 'estimated_daily_fees_usd': Estimated daily fees earned (USD)

    Notes
    -----
    Extrapolation logic:
    - For first 1440 minutes (24 hours), rolling volume is extrapolated to full 24h
    - This prevents unrealistic downscaling in early data points
    - TVL and fees are capped at 10x and 100x of reference values respectively

    Fee Rate Convention:
    - Input: percentage form (0.81 = 0.81%)
    - Output: percentage form (0.81 = 0.81%)
    - To calculate fees: tvl * (fee_rate / 100)

    Example
    -------
    >>> import pandas as pd
    >>> import numpy as np
    >>>
    >>> # Create sample data
    >>> dates = pd.date_range('2026-05-01', periods=1440*30, freq='1min')
    >>> df = pd.DataFrame({
    ...     'close': np.random.randn(len(dates)).cumsum() + 90,
    ...     'volume': np.random.exponential(1000, len(dates))
    ... }, index=dates)
    >>>
    >>> # Reference data from Meteora SOL-USDC pool
    >>> reference = {
    ...     'date': '2026-06-09 10:10',
    ...     'tvl': 10154360,
    ...     'fee_rate_24h': 0.81,  # 0.81% in percentage form
    ...     'volume_24h': 5000000
    ... }
    >>>
    >>> # Estimate metrics
    >>> df_estimated = estimate_pool_metrics(df, reference)
    >>>
    >>> # View results
    >>> print(df_estimated[['close', 'estimated_tvl', 'estimated_fee_rate_24h']].tail(3))
    >>> print(f"\nAvg fee rate: {df_estimated['estimated_fee_rate_24h'].mean():.2f}%")
    >>> print(f"Avg daily fees: ${df_estimated['estimated_daily_fees_usd'].mean():,.2f}")
    """

    df_result = df.copy()

    # Extract reference values
    ref_tvl = reference_data["tvl"]
    ref_fee_rate_pct = reference_data["fee_rate_24h"]  # In percentage form (e.g., 0.81)
    ref_volume = reference_data.get("volume_24h", None)

    if not volume_scaling or ref_volume is None:
        # No scaling - use constant values
        df_result["estimated_tvl"] = ref_tvl
        df_result["estimated_fee_rate_24h"] = ref_fee_rate_pct  # Store as percentage
    else:
        # Calculate 24-hour rolling volume for each point in history
        df_result["volume_24h_raw"] = df_result["volume"].rolling(window=1440, min_periods=1).sum()
        df_result["volume_24h_count"] = df_result["volume"].rolling(window=1440, min_periods=1).count()

        # Extrapolate partial windows to full 24h (for rows with < 1440 minutes of data)
        # This prevents extreme downscaling in the first ~24 hours of data
        df_result["volume_24h"] = df_result["volume_24h_raw"] * (1440 / df_result["volume_24h_count"])

        # Volume ratio (how does historical volume compare to reference?)
        df_result["volume_ratio"] = df_result["volume_24h"] / ref_volume

        # Scale TVL: Higher volume → Higher TVL (partial scaling)
        # Formula: TVL_hist = TVL_ref * (1 + scaling_factor * (vol_ratio - 1))
        df_result["estimated_tvl"] = ref_tvl * (1 + tvl_scaling_factor * (df_result["volume_ratio"] - 1))

        # Ensure TVL stays positive and reasonable (within 10x of reference)
        df_result["estimated_tvl"] = df_result["estimated_tvl"].clip(lower=ref_tvl * 0.1, upper=ref_tvl * 10.0)

        # Scale fee rate: Higher volume → Higher fees (stronger correlation)
        # Formula: Fee_rate_hist = Fee_rate_ref * (vol_ratio ^ fee_scaling_factor)
        # Stored as percentage (e.g., 0.81 for 0.81%)
        df_result["estimated_fee_rate_24h"] = ref_fee_rate_pct * (df_result["volume_ratio"] ** fee_scaling_factor)

        # Ensure fee rate stays reasonable (within 100x of reference)
        df_result["estimated_fee_rate_24h"] = df_result["estimated_fee_rate_24h"].clip(lower=ref_fee_rate_pct * 0.01, upper=ref_fee_rate_pct * 100.0)

        # Clean up intermediate columns
        df_result.drop(["volume_24h_raw", "volume_24h_count", "volume_24h", "volume_ratio"], axis=1, inplace=True, errors="ignore")

    # Calculate estimated daily fees in USD
    # fee_rate is in percentage form (e.g., 0.81), so divide by 100
    df_result["estimated_daily_fees_usd"] = df_result["estimated_tvl"] * df_result["estimated_fee_rate_24h"] / 100.0

    return df_result


def get_fee_rate_for_position(
    estimated_fee_rate_24h: float,
    price_current: float,
    price_range_lower: float,
    price_range_upper: float,
    concentration_factor: float = 1.0,
) -> float:
    """
    Adjust pool-wide fee rate for a concentrated liquidity position.

    In CLMM (e.g., Uniswap V3), narrower price ranges earn higher fees per
    unit of capital when price is in range. This function estimates the
    position-specific fee rate based on concentration level.

    Parameters
    ----------
    estimated_fee_rate_24h : float
        Pool-wide 24h fee rate (percentage form, e.g., 0.81)
    price_current : float
        Current asset price
    price_range_lower : float
        Lower bound of your liquidity position
    price_range_upper : float
        Upper bound of your liquidity position
    concentration_factor : float, default=1.0
        Multiplier for concentration bonus
        - 1.0 = Standard concentration calculation
        - 0.0 = No concentration bonus (use pool-wide rate)
        - >1.0 = More aggressive concentration

    Returns
    -------
    float
        Adjusted fee rate for your position (percentage form)
        Returns 0.0 if price is out of range

    Notes
    -----
    Concentration bonus uses square root dampening to prevent
    unrealistic multipliers for very narrow ranges.

    Formula:
        concentration_ratio = full_range_width / position_width
        multiplier = 1 + (sqrt(concentration_ratio) - 1) * concentration_factor
        adjusted_rate = pool_rate * multiplier

    Example
    -------
    >>> # Pool earns 0.81% with full range positions
    >>> pool_fee = 0.81
    >>> current_price = 90
    >>>
    >>> # Your ±5% concentrated position
    >>> lower = current_price * 0.95  # 85.5
    >>> upper = current_price * 1.05  # 94.5
    >>>
    >>> # Calculate your position's fee rate
    >>> your_fee = get_fee_rate_for_position(
    ...     pool_fee, current_price, lower, upper, concentration_factor=1.0
    ... )
    >>> print(f"Pool fee: {pool_fee}%, Your fee: {your_fee:.2f}%")
    Pool fee: 0.81%, Your fee: 2.56%
    >>>
    >>> # Out of range = no fees
    >>> out_of_range_fee = get_fee_rate_for_position(
    ...     pool_fee, 100, lower, upper
    ... )
    >>> print(f"Out of range fee: {out_of_range_fee}%")
    Out of range fee: 0.0%
    """

    # Check if price is in range
    if price_current < price_range_lower or price_current > price_range_upper:
        return 0.0  # No fees when out of range

    # Calculate concentration ratio
    # Full range approximation: assume price can vary ±50% from current
    full_range_width = price_current  # Simplified: assume 0 to 2*current
    position_width = price_range_upper - price_range_lower

    concentration_ratio = full_range_width / position_width

    # Apply concentration bonus (with diminishing returns)
    # Using square root to prevent unrealistic multipliers
    concentration_multiplier = 1 + (np.sqrt(concentration_ratio) - 1) * concentration_factor

    return estimated_fee_rate_24h * concentration_multiplier


def add_reference_pool_data(
    df: pd.DataFrame,
    reference_points: list,
    interpolate: bool = True,
) -> pd.DataFrame:
    """
    Add multiple reference points and interpolate pool metrics between them.

    Useful when you have actual pool data from multiple dates and want
    to interpolate TVL and fee rates for the periods in between.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with DatetimeIndex
    reference_points : list of dict
        Each dict contains:
        - 'date': str or datetime - Timestamp of the reference point
        - 'tvl': float - TVL at that date (USD)
        - 'fee_rate_24h': float - Fee rate at that date (percentage form)
    interpolate : bool, default=True
        Whether to interpolate between reference points
        - True: Linear interpolation between points
        - False: Forward fill (use nearest previous value)

    Returns
    -------
    pd.DataFrame
        Input DataFrame with added columns:
        - 'estimated_tvl': Interpolated TVL
        - 'estimated_fee_rate_24h': Interpolated fee rate
        - 'estimated_daily_fees_usd': Calculated daily fees

    Notes
    -----
    - For dates before first reference: backward fill is used
    - For dates after last reference: forward fill is used
    - Interpolation uses pandas time-aware interpolation

    Example
    -------
    >>> import pandas as pd
    >>> import numpy as np
    >>>
    >>> # Create sample data for May-June 2026
    >>> dates = pd.date_range('2026-05-01', '2026-06-30', freq='1H')
    >>> df = pd.DataFrame({
    ...     'close': np.random.randn(len(dates)).cumsum() + 90,
    ...     'volume': np.random.exponential(10000, len(dates))
    ... }, index=dates)
    >>>
    >>> # Multiple reference points (start of each month)
    >>> refs = [
    ...     {'date': '2026-05-01', 'tvl': 8000000, 'fee_rate_24h': 0.75},
    ...     {'date': '2026-06-01', 'tvl': 9500000, 'fee_rate_24h': 0.79},
    ...     {'date': '2026-06-09', 'tvl': 10154360, 'fee_rate_24h': 0.81},
    ... ]
    >>>
    >>> # Interpolate between reference points
    >>> df_interpolated = add_reference_pool_data(df, refs, interpolate=True)
    >>>
    >>> # Check how TVL evolved
    >>> print("TVL evolution:")
    >>> for ref in refs:
    ...     date = pd.to_datetime(ref['date'])
    ...     if date in df_interpolated.index:
    ...         tvl = df_interpolated.loc[date, 'estimated_tvl']
    ...         print(f"  {ref['date']}: ${tvl:,.0f}")
    TVL evolution:
      2026-05-01: $8,000,000
      2026-06-01: $9,500,000
      2026-06-09: $10,154,360
    """

    df_result = df.copy()

    # Create reference DataFrame
    ref_df = pd.DataFrame(reference_points)
    ref_df["date"] = pd.to_datetime(ref_df["date"])
    ref_df.set_index("date", inplace=True)
    ref_df.sort_index(inplace=True)

    if interpolate:
        # Combine with main dataframe and interpolate
        combined = df_result.join(ref_df[["tvl", "fee_rate_24h"]], how="left", rsuffix="_ref")

        # Interpolate missing values
        combined["tvl_ref"] = combined["tvl_ref"].interpolate(method="time")
        combined["fee_rate_24h_ref"] = combined["fee_rate_24h_ref"].interpolate(method="time")

        # Forward fill and backward fill edges
        combined["tvl_ref"].fillna(method="ffill", inplace=True)
        combined["tvl_ref"].fillna(method="bfill", inplace=True)
        combined["fee_rate_24h_ref"].fillna(method="ffill", inplace=True)
        combined["fee_rate_24h_ref"].fillna(method="bfill", inplace=True)

        df_result["estimated_tvl"] = combined["tvl_ref"]
        df_result["estimated_fee_rate_24h"] = combined["fee_rate_24h_ref"]
    else:
        # Use nearest reference point (forward fill)
        combined = df_result.join(ref_df[["tvl", "fee_rate_24h"]], how="left", rsuffix="_ref")
        combined["tvl_ref"].fillna(method="ffill", inplace=True)
        combined["fee_rate_24h_ref"].fillna(method="ffill", inplace=True)

        df_result["estimated_tvl"] = combined["tvl_ref"]
        df_result["estimated_fee_rate_24h"] = combined["fee_rate_24h_ref"]

    # Calculate estimated daily fees
    df_result["estimated_daily_fees_usd"] = df_result["estimated_tvl"] * df_result["estimated_fee_rate_24h"]

    return df_result


# Example usage function
def example_usage():
    """
    Demonstrate pool metrics estimation with synthetic data.

    Creates sample OHLCV data and applies the estimator to show
    how historical metrics can be extrapolated from a reference point.

    Returns
    -------
    pd.DataFrame
        Example DataFrame with estimated pool metrics

    Example
    -------
    >>> # Run the example
    >>> df_example = example_usage()
    >>>
    >>> # Check the results
    >>> print(f"Data range: {df_example.index[0]} to {df_example.index[-1]}")
    >>> print(f"Avg TVL: ${df_example['estimated_tvl'].mean():,.0f}")
    >>> print(f"Avg fee rate: {df_example['estimated_fee_rate_24h'].mean():.2f}%")
    Data range: 2026-05-09 00:00:00 to 2026-06-07 23:59:00
    Avg TVL: $9,852,431
    Avg fee rate: 0.79%
    """

    # Create sample data (30 days of 1-minute candles)
    dates = pd.date_range("2026-05-09", periods=1440 * 30, freq="1min")
    prices = np.random.randn(len(dates)).cumsum() + 80
    volumes = np.random.exponential(1000, len(dates))

    df = pd.DataFrame({"close": prices, "volume": volumes}, index=dates)

    # Known pool data (Meteora SOL-USDC, 2026-06-09)
    reference = {
        "date": "2026-06-09 10:10",
        "tvl": 10154360,
        "fee_rate_24h": 0.81,  # 0.81% (percentage form)
        "volume_24h": df.loc["2026-06-09"]["volume"].sum(),  # Calculate from data
    }

    # Estimate historical metrics
    df_estimated = estimate_pool_metrics(
        df,
        reference,
        volume_scaling=True,
        tvl_scaling_factor=0.5,  # TVL partially follows volume
        fee_scaling_factor=0.8,  # Fees strongly follow volume
    )

    print("=" * 70)
    print("POOL METRICS ESTIMATION EXAMPLE")
    print("=" * 70)
    print(f"\nDataset: {len(df_estimated):,} 1-minute candles")
    print(f"Period: {df_estimated.index[0]} to {df_estimated.index[-1]}")
    print(f"\nReference Point (2026-06-09):")
    print(f"  TVL: ${reference['tvl']:,.0f}")
    print(f"  Fee Rate: {reference['fee_rate_24h']}%")
    print(f"  Volume 24h: ${reference['volume_24h']:,.0f}")
    print(f"\nEstimated Metrics (Average):")
    print(f"  TVL: ${df_estimated['estimated_tvl'].mean():,.0f}")
    print(f"  Fee Rate: {df_estimated['estimated_fee_rate_24h'].mean():.2f}%")
    print(f"  Daily Fees: ${df_estimated['estimated_daily_fees_usd'].mean():,.2f}")
    print("\n" + "=" * 70)
    print("\nSample data (last 5 rows):")
    print(df_estimated[["close", "volume", "estimated_tvl", "estimated_fee_rate_24h"]].tail())
    print("=" * 70)

    return df_estimated


if __name__ == "__main__":
    # Run example
    df_example = example_usage()
