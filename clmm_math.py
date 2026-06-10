"""
CLMM Math Module — Uniswap V3 Concentrated Liquidity Backtesting Engine.

Extracted from Backtester_UniswapV3_LiqCurve_.ipynb.
Implements the tau‑strategy for dynamic liquidity allocation across price buckets.
"""

import numpy as np
from scipy.ndimage import shift


def range_prices(pa_t: float, pb_t: float, N_t: int):
    """
    Generate price bucket boundaries for CLMM strategy.

    Creates N_t equal-sized price buckets between pa_t and pb_t.
    Used for tau-strategy liquidity allocation across discrete price ranges.

    Parameters
    ----------
    pa_t : float
        Lower price boundary
    pb_t : float
        Upper price boundary
    N_t : int
        Number of buckets to create

    Returns
    -------
    tuple
        (bs_Bi, as_Bi, pr_ranges)
        - bs_Bi: Upper bounds for each bucket
        - as_Bi: Lower bounds for each bucket
        - pr_ranges: All price boundaries combined

    Example
    -------
    >>> bs, as_, ranges = range_prices(80.0, 100.0, 5)
    >>> print(f"Bucket count: {len(bs)}, Range span: {ranges[-1]:.2f} to {ranges[0]:.2f}")
    Bucket count: 5, Range span: 80.00 to 100.00
    """
    bs_Bi = np.arange(pb_t, pa_t, -(pb_t - pa_t) / N_t)
    as_Bi = shift(bs_Bi, -1, cval=pa_t)
    pr_ranges = np.append(pb_t, as_Bi)
    return bs_Bi, as_Bi, pr_ranges


def z_list_t(tau: float, prices_c: np.ndarray, mu_bucket: int, ind_in_: np.ndarray):
    """
    Identify reallocation moments for tau-strategy.

    Determines when price has moved beyond tau buckets from the reference,
    triggering a liquidity reallocation.

    Parameters
    ----------
    tau : float
        Threshold constant (number of buckets before reallocation)
    prices_c : np.ndarray
        Array of historical prices
    mu_bucket : int
        Total number of price buckets
    ind_in_ : np.ndarray
        Digitized bucket indices for each price point

    Returns
    -------
    np.ndarray
        Array of indices where reallocation should occur

    Example
    -------
    >>> prices = np.array([90, 92, 95, 88, 86])
    >>> ranges = range_prices(80, 100, 10)
    >>> indices = np.digitize(prices, ranges[2])
    >>> z_moments = z_list_t(tau=2, prices_c=prices, mu_bucket=10, ind_in_=indices)
    >>> print(f"Reallocations at indices: {z_moments}")
    """
    z_list = []
    for i in range(len(prices_c)):
        if i == 0:
            z_list.append(i)
            z_ = i
        else:
            if abs(ind_in_[i] - ind_in_[z_]) > tau:
                z_list.append(i)
                z_ = i
    return np.asarray(z_list)


def x_Nd(tau: float, mu_bucket: int, p0: np.ndarray, range_prices_, a: float):
    """
    Calculate capital allocation shares across price buckets.

    Distributes capital according to tau-strategy: concentrated around
    current price (reference bucket), with decay to adjacent buckets.

    Parameters
    ----------
    tau : float
        Number of buckets on each side to allocate to
    mu_bucket : int
        Total number of price buckets
    p0 : np.ndarray
        Prices at reallocation moments
    range_prices_ : tuple
        Output from range_prices() function (bs_Bi, as_Bi, pr_ranges)
    a : float
        Share allocated to adjacent buckets (reference bucket gets 1-a)

    Returns
    -------
    np.ndarray
        2D array of capital shares for each bucket at each reallocation
        Shape: (len(p0), mu_bucket)

    Example
    -------
    >>> tau = 2
    >>> ranges = range_prices(80, 100, 10)
    >>> prices = np.array([90.0, 95.0])
    >>> shares = x_Nd(tau, 10, prices, ranges, a=0.2)
    >>> print(f"Share allocation shape: {shares.shape}")
    Share allocation shape: (2, 10)
    """
    x_ind_Z = np.digitize(p0, range_prices_[2], right=True) - 1
    xi_ar = np.where(
        ((np.tile(np.arange(mu_bucket), (len(p0), 1)) > x_ind_Z.reshape(-1, 1)) & (np.tile(np.arange(mu_bucket), (len(p0), 1)) < x_ind_Z.reshape(-1, 1) + tau + 1)),
        a / (2 * tau),
        np.where(
            (np.tile(np.arange(mu_bucket), (len(p0), 1)) < x_ind_Z.reshape(-1, 1)) & (np.tile(np.arange(mu_bucket), (len(p0), 1)) > x_ind_Z.reshape(-1, 1) - tau - 1),
            a / (2 * tau),
            0,
        ),
    )
    xi_ar[np.arange(len(p0)), x_ind_Z] = 1 - np.sum(xi_ar, axis=1)
    return xi_ar


def ratio_right(u_: np.ndarray, ar_a: np.ndarray):
    """
    Distribute capital shares to buckets on the right (above current price).

    Helper function for x_Nd_() that allocates capital to price buckets
    above the reference bucket with decreasing shares.

    Parameters
    ----------
    u_ : np.ndarray
        Indices of buckets to allocate to
    ar_a : np.ndarray
        Array of share parameters defining allocation decay

    Returns
    -------
    np.ndarray
        Shares allocated to each bucket on the right side

    Note
    ----
    Internal helper function. Users should call x_Nd_() instead.
    """
    k = 0
    for bucket_r in np.split(u_, (np.where(np.diff(u_) > 0)[0] + 1).tolist()):
        ar = ar_a[1 : len(bucket_r) + 1] / 2
        if k == 0:
            ar_T = ar
        else:
            ar_T = np.concatenate((ar_T, ar))
        k += 1
    return ar_T


def ratio_left(u_: np.ndarray, ar_a: np.ndarray):
    """
    Distribute capital shares to buckets on the left (below current price).

    Helper function for x_Nd_() that allocates capital to price buckets
    below the reference bucket with decreasing shares.

    Parameters
    ----------
    u_ : np.ndarray
        Indices of buckets to allocate to
    ar_a : np.ndarray
        Array of share parameters defining allocation decay

    Returns
    -------
    np.ndarray
        Shares allocated to each bucket on the left side

    Note
    ----
    Internal helper function. Users should call x_Nd_() instead.
    """
    k = 0
    for bucket_l in np.split(u_, (np.where(np.diff(u_) > 0)[0] + 1).tolist()):
        ar = np.flip(ar_a[1 : len(bucket_l) + 1]) / 2
        if k == 0:
            ar_T = ar
        else:
            ar_T = np.concatenate((ar_T, ar))
        k += 1
    return ar_T


def x_Nd_(
    tau: float,
    mu_bucket: int,
    p0: np.ndarray,
    range_prices_,
    ar_a: np.ndarray,
    flat_ratio: bool = False,
):
    """
    Determine the set of shares x_i for capital allocation (advanced, with arbitrary shares).

    Parameters
    ----------
    tau           : threshold
    mu_bucket     : number of buckets
    p0            : prices at allocation moments
    range_prices_ : output of range_prices()
    ar_a          : array of share parameters
    flat_ratio    : if True, use ar_a[0] for the reference bucket
    """
    x_ind_Z = np.digitize(p0, range_prices_[2], right=True) - 1
    xi_arange = np.tile(np.arange(mu_bucket), (len(p0), 1))
    xi_ar = np.tile(np.zeros(mu_bucket), (len(p0), 1))

    if tau != 0:
        u_r = np.where((xi_arange > x_ind_Z.reshape(-1, 1)) & (xi_arange < x_ind_Z.reshape(-1, 1) + tau + 1))[0]
        xi_ar[np.where((xi_arange > x_ind_Z.reshape(-1, 1)) & (xi_arange < x_ind_Z.reshape(-1, 1) + tau + 1))] = ratio_right(u_r, ar_a)

        u_l = np.where((xi_arange < x_ind_Z.reshape(-1, 1)) & (xi_arange > x_ind_Z.reshape(-1, 1) - tau - 1))[0]
        xi_ar[np.where((xi_arange < x_ind_Z.reshape(-1, 1)) & (xi_arange > x_ind_Z.reshape(-1, 1) - tau - 1))] = ratio_left(u_l, ar_a)

    if flat_ratio:
        xi_ar[np.where(xi_arange == x_ind_Z.reshape(-1, 1))] = ar_a[0]
    else:
        xi_ar[np.where(xi_arange == x_ind_Z.reshape(-1, 1))] = 1 - np.sum(xi_ar, axis=1)

    return xi_ar, ar_a


def V_init(mu_bucket: int, pa_Bi: np.ndarray, pb_Bi: np.ndarray):
    """
    Initialize CLMM contract state matrix.

    Creates the initial state representation for Uniswap V3-style concentrated
    liquidity with separate tracking per price bucket.

    Parameters
    ----------
    mu_bucket : int
        Number of price buckets
    pa_Bi : np.ndarray
        Upper price bounds for each bucket
    pb_Bi : np.ndarray
        Lower price bounds for each bucket

    Returns
    -------
    np.ndarray
        State matrix with shape (mu_bucket + 2, 6) and columns:
        - [0]: Real reserves of token X
        - [1]: Real reserves of token Y
        - [2]: Recorded liquidity L
        - [3]: Lower price bound
        - [4]: Upper price bound
        - [5]: Bucket number

    Example
    -------
    >>> ranges = range_prices(80, 100, 10)
    >>> state = V_init(10, ranges[1], ranges[0])
    >>> print(f"State shape: {state.shape}, Buckets: {int(state[-2, 5])}")
    State shape: (12, 6), Buckets: 10
    """
    V_Bi = np.zeros((mu_bucket + 2, 6))
    V_Bi[:, 5] = np.arange(0, mu_bucket + 2)
    V_Bi[1:-1, 4] = np.asarray(pa_Bi)  # upper limit
    V_Bi[1:-1, 3] = np.asarray(pb_Bi)  # lower limit
    V_Bi[1:-1, 2] = 0  # fixed liquidity
    return V_Bi


def V_2d(price: float, range_prices_, V_m: np.ndarray, L_cur: float):
    """
    Update CLMM contract state for a single price point.

    Recalculates token reserves in each bucket based on current price
    according to Uniswap V3 concentrated liquidity formulas.

    Parameters
    ----------
    price : float
        Current price of the asset
    range_prices_ : tuple
        Output from range_prices() containing bucket boundaries
    V_m : np.ndarray
        Initial contract state matrix from V_init()
    L_cur : float
        Current epoch liquidity constant

    Returns
    -------
    np.ndarray
        Updated contract state matrix with recalculated reserves

    Note
    ----
    Token distribution depends on price position:
    - Below range: 100% in token X
    - In range: Mixed tokens according to CLMM formula
    - Above range: 100% in token Y
    """
    ind_in_ = np.digitize(price, range_prices_, right=True)

    V_m[1:ind_in_, 1] = 0
    V_m[1:ind_in_, 0] = 1 / np.sqrt(V_m[1:ind_in_, 4]) - 1 / np.sqrt(V_m[1:ind_in_, 3])

    V_m[ind_in_ + 1 : -1, 1] = np.sqrt(V_m[ind_in_ + 1 : -1, 3]) - np.sqrt(V_m[ind_in_ + 1 : -1, 4])
    V_m[ind_in_ + 1 : -1, 0] = 0

    V_m[ind_in_, 1] = np.sqrt(price) - np.sqrt(V_m[ind_in_, 4])
    V_m[ind_in_, 0] = 1 / np.sqrt(price) - 1 / np.sqrt(V_m[ind_in_, 3])

    V_m[1:-1, 2] = L_cur
    V_m[:, :2] *= V_m[:, 2].reshape(-1, 1)
    return V_m


def V_3d(prices: np.ndarray, range_prices_, V_m: np.ndarray, L_cur: float):
    """
    Build 3D contract state array for price trajectory in an epoch.

    Creates a time-series of contract states showing how reserves
    evolve as price changes within an epoch.

    Parameters
    ----------
    prices : np.ndarray
        Array of prices throughout the epoch
    range_prices_ : tuple
        Output from range_prices() containing bucket boundaries
    V_m : np.ndarray
        Initial contract state matrix from V_init()
    L_cur : float
        Liquidity constant for this epoch

    Returns
    -------
    np.ndarray
        3D array with shape (len(prices), mu_bucket+2, 6)
        Each "sheet" represents contract state at one price point

    Example
    -------
    >>> prices = np.linspace(85, 95, 100)  # 100 price points
    >>> ranges = range_prices(80, 100, 10)
    >>> state_init = V_init(10, ranges[1], ranges[0])
    >>> states_3d = V_3d(prices, ranges, state_init, L_cur=1000)
    >>> print(f"States shape: {states_3d.shape}")
    States shape: (100, 12, 6)
    """
    ind_in = np.digitize(prices, range_prices_, right=True)
    V_Bi2 = np.repeat(V_m[np.newaxis, :, :], len(ind_in), axis=0)

    ind_up_ = V_Bi2[:, :, 5] < ind_in.reshape(-1, 1)
    ind_dwn_ = V_Bi2[:, :, 5] > ind_in.reshape(-1, 1)
    ind_in_ = V_Bi2[:, :, 5] == ind_in.reshape(-1, 1)

    V_Bi2[:, :, 1][ind_up_] = 0
    V_Bi2[:, :, 0][ind_up_] = 1 / np.sqrt(V_Bi2[:, :, 4][ind_up_]) - 1 / np.sqrt(V_Bi2[:, :, 3][ind_up_])

    V_Bi2[:, :, 1][ind_dwn_] = np.sqrt(V_Bi2[:, :, 3][ind_dwn_]) - np.sqrt(V_Bi2[:, :, 4][ind_dwn_])
    V_Bi2[:, :, 0][ind_dwn_] = 0

    V_Bi2[:, :, 1][ind_in_] = np.sqrt(prices) - np.sqrt(V_Bi2[:, :, 4][ind_in_])
    V_Bi2[:, :, 0][ind_in_] = 1 / np.sqrt(prices) - 1 / np.sqrt(V_Bi2[:, :, 3][ind_in_])

    V_Bi2[:, 1:-1, 2] = L_cur
    V_Bi2[:, :, :2] *= V_Bi2[:, :, 2].reshape(-1, len(V_Bi2[0]), 1)
    return V_Bi2


def ret_AB_(
    V_3d_m: np.ndarray,
    g: float,
    cur_pr: float,
    lim_dict: dict,
    W_start: float,
    i_: int,
    LIM_LIQ: bool = False,
    MCoef_adv: bool = False,
):
    """
    Calculate reward base (fees) during an epoch.

    Returns per-layer changes in token reserves (positive only).
    """
    ret_ep = np.diff(V_3d_m[:, :, :2], axis=0)
    ret_ep = np.where(ret_ep > 0, ret_ep, 0)

    if LIM_LIQ:
        ret_ep_ = np.sum(np.sum(ret_ep, axis=0), axis=0)
        vol_coef = (ret_ep_[0] * cur_pr + ret_ep_[1]) / (W_start * len(V_3d_m))
        if vol_coef > lim_dict[g]:
            ret_ep = ret_ep * (lim_dict[g] / vol_coef)

    if MCoef_adv:
        ret_ep_ = np.sum(np.sum(ret_ep, axis=0), axis=0)
        vol_coef = (ret_ep_[0] * cur_pr + ret_ep_[1]) / (W_start * len(V_3d_m))
        if vol_coef > lim_dict[i_]:
            ret_ep = ret_ep * (lim_dict[i_] / vol_coef)

    return ret_ep


def ret_AB(
    V_3d_m: np.ndarray,
    g: float,
    cur_pr: float,
    lim_dict: dict,
    W_start: float,
    i_: int,
    LIM_LIQ: bool = False,
    MCoef_adv: bool = False,
):
    """
    Calculate total fees earned in an epoch.

    Returns (reward_base, total_fees_vector).
    """
    ret_ep = np.diff(V_3d_m[:, :, :2], axis=0)
    ret_ep = np.where(ret_ep > 0, ret_ep, 0)
    ret_ep = np.sum(ret_ep, axis=0)

    if LIM_LIQ:
        ret_ep_ = np.sum(ret_ep, axis=0)
        vol_coef = (ret_ep_[0] * cur_pr + ret_ep_[1]) / (W_start * len(V_3d_m))
        if vol_coef > lim_dict[g]:
            ret_ep = ret_ep * (lim_dict[g] / vol_coef)

    if MCoef_adv:
        ret_ep_ = np.sum(ret_ep, axis=0)
        vol_coef = (ret_ep_[0] * cur_pr + ret_ep_[1]) / (W_start * len(V_3d_m))
        if vol_coef > lim_dict[i_]:
            ret_ep = ret_ep * (lim_dict[i_] / vol_coef)

    return ret_ep, np.sum(ret_ep, axis=0) * g


def Li_Ei(
    price_upd: float,
    W: float,
    xi_array: np.ndarray,
    ind_in: np.ndarray,
    z_moment: int,
    V_1: np.ndarray,
):
    """
    Calculate liquidity distribution across price buckets.

    Converts capital shares (xi_array) into actual liquidity amounts
    for each bucket, accounting for current price position.

    Parameters
    ----------
    price_upd : float
        Current price at reallocation moment
    W : float
        Total capital available for allocation
    xi_array : np.ndarray
        Capital share for each bucket (sums to 1)
    ind_in : np.ndarray
        Bucket index for each price in the series
    z_moment : int
        Index of current reallocation moment in price series
    V_1 : np.ndarray
        Initial contract state from V_init()

    Returns
    -------
    np.ndarray
        Liquidity L for each bucket

    Note
    ----
    Liquidity calculation differs above/below current price:
    - Above: L = y / (sqrt(Pb) - sqrt(Pa))
    - Below: L = x * sqrt(Pa*Pb) / (sqrt(Pa) - sqrt(Pb))
    """
    L_ar = np.zeros(len(xi_array))
    Wx = W * xi_array
    p_up = price_upd
    ind_up = ind_in[z_moment] - 1

    L_ar[:ind_up] = Wx[:ind_up] / p_up * np.sqrt(V_1[:, 4][1 : ind_up + 1] * V_1[:, 3][1 : ind_up + 1]) / (np.sqrt(V_1[:, 3][1 : ind_up + 1]) - np.sqrt(V_1[:, 4][1 : ind_up + 1]))
    L_ar[ind_up:] = Wx[ind_up:] / (np.sqrt(V_1[:, 3][ind_up + 1 : -1]) - np.sqrt(V_1[:, 4][ind_up + 1 : -1]))

    if p_up != V_1[:, 3][ind_up + 1]:
        x_ = (np.sqrt(V_1[:, 3][ind_up + 1]) * np.sqrt(p_up)) / (np.sqrt(V_1[:, 3][ind_up + 1]) - np.sqrt(p_up))
        y_ = 1 / (np.sqrt(p_up) - np.sqrt(V_1[:, 4][ind_up + 1]))
        L_ar[ind_up] = Wx[ind_up] / (p_up + x_ / y_) * x_

    return L_ar


def v3_model(
    W_init: float,
    ret_reloc: bool,
    gas_price: float,
    t_epoch: int,
    z_moments_time: np.ndarray,
    price_set: np.ndarray,
    xi_array: np.ndarray,
    range_prices_func,
    ind_in_func: np.ndarray,
    tau: float,
    low_memory: bool = False,
    NO_cost: bool = False,
    LIQ_fix: bool = False,
    MCoef_adv: bool = False,
    ConstW: bool = False,
):
    """
    Main backtesting model.

    Iterates over epochs, computes contract states, fees, costs, and final capital.

    Returns
    -------
    tuple
        (final_W, W_ep_start, V3_total, Li_total, ret_tab_total,
         final_returns, fee_ep, final_costs, cost_ep, ret_ep_st, bh_str)
    """
    final_returns = 0.0
    final_costs = 0.0
    W_ep_start = np.zeros(t_epoch + 1)
    cost_ep = np.zeros(t_epoch + 1)
    fee_ep = np.zeros(t_epoch)
    bh_str = np.zeros(t_epoch)
    ret_ep_st = []
    gamma = 0.003
    fee_liq_dict = {0.003: 0.0002, 0.0005: 0.0014}

    for i in range(t_epoch - 1):
        if i == 0:
            W_ = W_init
            if NO_cost:
                cost = 0.0
            else:
                cost = 2 * 215000 * gas_price * 1e-9 * price_set[z_moments_time[i]] * (2 * tau + 1)
            W_ -= cost
        else:
            if NO_cost:
                cost = 0.0
            else:
                dW_ep = W_ * xi_array[i] - W_ep_start[i - 1] * xi_array[i - 1]
                cost_Base_pos = np.sum(np.where(dW_ep[dW_ep > 0], 1, 0))
                cost_Base_neg = np.sum(np.where(dW_ep[dW_ep < 0], 1, 0))
                cost = 215000 * gas_price * 1e-9 * price_set[z_moments_time[i]] * (2 * cost_Base_pos + cost_Base_neg)
            W_ -= cost

        if W_ < 0:
            W_ = 0
        if ConstW:
            W_ = W_init

        final_costs += cost
        cost_ep[i] = cost
        W_ep_start[i] = W_

        V_2d_ep = V_2d(
            price_set[z_moments_time[i]],
            range_prices_func[2],
            V_init(
                len(xi_array[0]),
                range_prices_func[1],
                range_prices_func[0],
            ),
            1,
        )
        Li_ep = Li_Ei(
            price_set[z_moments_time[i]],
            W_,
            xi_array[i],
            ind_in_func,
            z_moments_time[i],
            V_2d_ep,
        )
        V_3d_ep = V_3d(
            price_set[z_moments_time[i] : z_moments_time[i + 1] + 1],
            range_prices_func[2],
            V_init(
                len(xi_array[0]),
                range_prices_func[1],
                range_prices_func[0],
            ),
            Li_ep,
        )
        ret_ep = ret_AB(
            V_3d_ep,
            gamma,
            price_set[z_moments_time[i + 1]],
            fee_liq_dict,
            W_,
            i,
            LIQ_fix,
            MCoef_adv,
        )
        ret_ep_dW = ret_ep[1][0] * price_set[z_moments_time[i + 1]] + ret_ep[1][1]
        final_returns += ret_ep_dW
        fee_ep[i] = ret_ep_dW

        W_end_ep = np.sum(V_3d_ep[-1, 1:-1, :2], axis=0)
        W_end_ep = W_end_ep[0] * price_set[z_moments_time[i + 1]] + W_end_ep[1]
        W_ = W_end_ep

        W_end_ep_bh = np.sum(V_3d_ep[0, 1:-1, :2], axis=0)
        bh_str[i] = (W_end_ep_bh[0] * price_set[z_moments_time[i + 1]] + W_end_ep_bh[1]) / (W_end_ep_bh[0] * price_set[z_moments_time[i]] + W_end_ep_bh[1]) - 1

        if i == 0:
            if low_memory:
                V3_total = np.stack([V_3d_ep[0], V_3d_ep[-1]], axis=0)
            else:
                V3_total = V_3d_ep
            Li_total = Li_ep
            ret_tab_total = ret_ep[0]
        else:
            if low_memory:
                V3_total = np.concatenate((V3_total, np.stack([V_3d_ep[0], V_3d_ep[-1]], axis=0)), axis=0)
            else:
                V3_total = np.concatenate((V3_total, V_3d_ep), axis=0)
            Li_total = np.concatenate((Li_total, Li_ep), axis=0)
            ret_tab_total = np.concatenate((ret_tab_total, ret_ep[0]), axis=0)

        if not low_memory:
            ret_ep_st.append(
                ret_AB_(
                    V_3d_ep,
                    gamma,
                    price_set[z_moments_time[i + 1]],
                    fee_liq_dict,
                    W_,
                    i,
                    LIQ_fix,
                    MCoef_adv,
                )
            )

        if ret_reloc:
            W_ += ret_ep_dW

    # Handle the last epoch
    if t_epoch > 1:
        # allocation costs for moving into the last epoch
        if NO_cost:
            cost = 0.0
        else:
            dW_ep = W_ * xi_array[i + 1] - W_ep_start[i] * xi_array[i]
            cost_Base_pos = np.sum(np.where(dW_ep[dW_ep > 0], 1, 0))
            cost_Base_neg = np.sum(np.where(dW_ep[dW_ep < 0], 1, 0))
            cost = 215000 * gas_price * 1e-9 * price_set[z_moments_time[i + 1]] * (2 * cost_Base_pos + cost_Base_neg)
        cost_ep[i + 1] = cost
        final_costs += cost
        W_ -= cost
        if W_ < 0:
            W_ = 0
        if ConstW:
            W_ = W_init
        W_ep_start[i + 1] = W_

        V_2d_ep = V_2d(
            price_set[z_moments_time[i + 1]],
            range_prices_func[2],
            V_init(len(xi_array[0]), range_prices_func[1], range_prices_func[0]),
            1,
        )
        Li_ep = Li_Ei(
            price_set[z_moments_time[i + 1]],
            W_,
            xi_array[i + 1],
            ind_in_func,
            z_moments_time[i + 1],
            V_2d_ep,
        )
        V_3d_ep = V_3d(
            price_set[z_moments_time[i + 1] :],
            range_prices_func[2],
            V_init(len(xi_array[0]), range_prices_func[1], range_prices_func[0]),
            Li_ep,
        )
        ret_ep = ret_AB(
            V_3d_ep,
            gamma,
            price_set[-1],
            fee_liq_dict,
            W_,
            i + 1,
            LIQ_fix,
            MCoef_adv,
        )
        ret_ep_dW = ret_ep[1][0] * price_set[-1] + ret_ep[1][1]
        final_returns += ret_ep_dW

        W_end_ep = np.sum(V_3d_ep[-1, 1:-1, :2], axis=0)
        W_end_ep = W_end_ep[0] * price_set[-1] + W_end_ep[1]
        W_ = W_end_ep

        W_end_ep_bh = np.sum(V_3d_ep[0, 1:-1, :2], axis=0)
        bh_str[i + 1] = (W_end_ep_bh[0] * price_set[-1] + W_end_ep_bh[1]) / (W_end_ep_bh[0] * price_set[z_moments_time[i + 1]] + W_end_ep_bh[1]) - 1

        if not low_memory:
            ret_ep_st.append(
                ret_AB_(
                    V_3d_ep,
                    gamma,
                    price_set[-1],
                    fee_liq_dict,
                    W_,
                    i + 1,
                    LIQ_fix,
                    MCoef_adv,
                )
            )

        if NO_cost:
            cost = 0.0
        else:
            cost = 215000 * gas_price * 1e-9 * price_set[-1] * (2 * tau + 1)
        cost_ep[i + 2] = cost
        final_costs += cost
        W_ -= cost
        if W_ < 0:
            W_ = 0
        if ret_reloc:
            W_ += ret_ep_dW
        W_ep_start[i + 2] = W_
        fee_ep[i + 1] = ret_ep_dW

        if low_memory:
            V3_total = np.concatenate((V3_total, np.stack([V_3d_ep[0], V_3d_ep[-1]], axis=0)), axis=0)
        else:
            V3_total = np.concatenate((V3_total, V_3d_ep), axis=0)
        Li_total = np.concatenate((Li_total, Li_ep), axis=0)
        Li_total = np.array(np.split(Li_total, t_epoch, axis=0))
        ret_tab_total = np.concatenate((ret_tab_total, ret_ep[0]), axis=0)
        ret_tab_total = np.array(np.split(ret_tab_total, t_epoch, axis=0))

    else:
        # Single epoch case
        i = 0
        W_ = W_init
        if NO_cost:
            cost = 0.0
        else:
            cost = 2 * 215000 * gas_price * 1e-9 * price_set[z_moments_time[i]] * (2 * tau + 1)
        W_ -= cost
        final_costs += cost
        cost_ep[i] = cost
        W_ep_start[i] = W_
        V_2d_ep = V_2d(
            price_set[z_moments_time[i]],
            range_prices_func[2],
            V_init(len(xi_array[0]), range_prices_func[1], range_prices_func[0]),
            1,
        )
        Li_ep = Li_Ei(
            price_set[z_moments_time[i]],
            W_,
            xi_array[i],
            ind_in_func,
            z_moments_time[i],
            V_2d_ep,
        )
        V_3d_ep = V_3d(
            price_set[z_moments_time[i] :],
            range_prices_func[2],
            V_init(len(xi_array[0]), range_prices_func[1], range_prices_func[0]),
            Li_ep,
        )
        ret_ep = ret_AB(
            V_3d_ep,
            gamma,
            price_set[-1],
            fee_liq_dict,
            W_,
            i,
            LIQ_fix,
            MCoef_adv,
        )
        ret_ep_st.append(
            ret_AB_(
                V_3d_ep,
                gamma,
                price_set[-1],
                fee_liq_dict,
                W_,
                i,
                LIQ_fix,
                MCoef_adv,
            )
        )
        ret_ep_dW = ret_ep[1][0] * price_set[-1] + ret_ep[1][1]
        final_returns += ret_ep_dW
        W_end_ep = np.sum(V_3d_ep[-1, 1:-1, :2], axis=0)
        W_end_ep = W_end_ep[0] * price_set[-1] + W_end_ep[1]
        W_ = W_end_ep
        W_end_ep_bh = np.sum(V_3d_ep[0, 1:-1, :2], axis=0)
        bh_str[i] = (W_end_ep_bh[0] * price_set[-1] + W_end_ep_bh[1]) / (W_end_ep_bh[0] * price_set[z_moments_time[i]] + W_end_ep_bh[1]) - 1

        if NO_cost:
            cost = 0.0
        else:
            cost = 215000 * gas_price * 1e-9 * price_set[-1] * (2 * tau + 1)
        cost_ep[i + 1] = cost
        final_costs += cost
        W_ -= cost
        if W_ < 0:
            W_ = 0
        if ret_reloc:
            W_ += ret_ep_dW
        W_ep_start[i + 1] = W_
        fee_ep[i] = ret_ep_dW
        V3_total = V_3d_ep
        Li_total = Li_ep
        ret_tab_total = ret_ep[0]

    return (
        W_,
        W_ep_start,
        V3_total,
        Li_total,
        ret_tab_total,
        final_returns,
        fee_ep,
        final_costs,
        cost_ep,
        ret_ep_st,
        bh_str,
    )


# ==============================================================================
# CLMM Position Analysis Functions
# ==============================================================================


def clmm_avg_price(price_min, price_max):
    """
    Calculate average execution price in a CLMM range using geometric mean.

    Parameters
    ----------
    price_min : float
        Minimum price in the trading range
    price_max : float
        Maximum price in the trading range

    Returns
    -------
    float
        Average execution price (geometric mean)

    Example
    -------
    >>> clmm_avg_price(87.4, 96.6)
    91.88
    """
    return np.sqrt(price_min * price_max)


def clmm_impermanent_loss(initial_token0, initial_token1, initial_price, current_token0, current_token1, current_price):
    """
    Calculate impermanent loss for a CLMM position.

    Parameters
    ----------
    initial_token0 : float
        Initial amount of token0
    initial_token1 : float
        Initial amount of token1
    initial_price : float
        Initial price (token1/token0)
    current_token0 : float
        Current amount of token0
    current_token1 : float
        Current amount of token1
    current_price : float
        Current price (token1/token0)

    Returns
    -------
    dict
        - il_usd: Impermanent loss in USD
        - il_pct: Impermanent loss as percentage of initial value
        - lp_value: Current LP position value
        - hold_value: Value if tokens were held separately

    Example
    -------
    >>> clmm_impermanent_loss(5.434, 500, 92, 10.749, 0, 87.39)
    {'il_usd': -35.61, 'il_pct': -3.56, 'lp_value': 939.33, 'hold_value': 974.95}
    """
    initial_value = initial_token0 * initial_price + initial_token1
    hold_value = initial_token0 * current_price + initial_token1
    lp_value = current_token0 * current_price + current_token1
    il_usd = lp_value - hold_value
    il_pct = (il_usd / initial_value) * 100 if initial_value > 0 else 0

    return {"il_usd": il_usd, "il_pct": il_pct, "lp_value": lp_value, "hold_value": hold_value}


def clmm_token_amounts(liquidity, sqrt_price, sqrt_price_lower, sqrt_price_upper):
    """
    Calculate token amounts in a CLMM position given liquidity and price.

    Parameters
    ----------
    liquidity : float
        Liquidity constant L
    sqrt_price : float
        Square root of current price
    sqrt_price_lower : float
        Square root of lower price bound
    sqrt_price_upper : float
        Square root of upper price bound

    Returns
    -------
    tuple
        (token0_amount, token1_amount)

    Example
    -------
    >>> L = 500 / (np.sqrt(92) - np.sqrt(87.4))
    >>> amounts = clmm_token_amounts(L, np.sqrt(87.39), np.sqrt(87.4), np.sqrt(96.6))
    >>> print(f"Token0: {amounts[0]:.3f}, Token1: {amounts[1]:.2f}")
    """
    price = sqrt_price**2
    price_lower = sqrt_price_lower**2
    price_upper = sqrt_price_upper**2

    if price < price_lower:
        # Below range: 100% in token0
        token0 = liquidity * (1 / sqrt_price_lower - 1 / sqrt_price_upper)
        token1 = 0
    elif price > price_upper:
        # Above range: 100% in token1
        token0 = 0
        token1 = liquidity * (sqrt_price_upper - sqrt_price_lower)
    else:
        # In range: mixed
        token0 = liquidity * (1 / sqrt_price - 1 / sqrt_price_upper)
        token1 = liquidity * (sqrt_price - sqrt_price_lower)

    return (token0, token1)


def clmm_liquidity_from_amounts(token0, token1, sqrt_price, sqrt_price_lower, sqrt_price_upper):
    """
    Calculate liquidity L from token amounts.

    Parameters
    ----------
    token0 : float
        Amount of token0
    token1 : float
        Amount of token1
    sqrt_price : float
        Square root of current price
    sqrt_price_lower : float
        Square root of lower price bound
    sqrt_price_upper : float
        Square root of upper price bound

    Returns
    -------
    float
        Liquidity constant L
    """
    # Use token1 formula: L = y / (sqrt(P) - sqrt(Pa))
    if sqrt_price > sqrt_price_lower:
        return token1 / (sqrt_price - sqrt_price_lower)
    # Use token0 formula: L = x / (1/sqrt(P) - 1/sqrt(Pb))
    elif sqrt_price < sqrt_price_upper:
        return token0 / (1 / sqrt_price - 1 / sqrt_price_upper)
    else:
        # Average of both
        L0 = token0 / (1 / sqrt_price - 1 / sqrt_price_upper)
        L1 = token1 / (sqrt_price - sqrt_price_lower)
        return (L0 + L1) / 2


def calculate_clmm_position_value(initial_usd, initial_sol, price_entry, price_lower, price_upper, price_current):
    """
    Calculate current CLMM position value with token amounts and IL.

    Parameters
    ----------
    initial_usd : float
        Initial USD (token1) deposited
    initial_sol : float
        Initial SOL (token0) deposited
    price_entry : float
        Entry price
    price_lower : float
        Lower price bound
    price_upper : float
        Upper price bound
    price_current : float
        Current price

    Returns
    -------
    dict
        - total_value_usd: Current position value
        - token0_amount: Current token0 amount
        - token1_amount: Current token1 amount
        - in_range: Boolean
        - impermanent_loss_usd: IL in USD
        - impermanent_loss_pct: IL percentage
    """
    sqrt_entry = np.sqrt(price_entry)
    sqrt_lower = np.sqrt(price_lower)
    sqrt_upper = np.sqrt(price_upper)
    sqrt_current = np.sqrt(price_current)

    # Calculate liquidity from initial position
    L = clmm_liquidity_from_amounts(initial_sol, initial_usd, sqrt_entry, sqrt_lower, sqrt_upper)

    # Get current token amounts
    token0, token1 = clmm_token_amounts(L, sqrt_current, sqrt_lower, sqrt_upper)

    # Calculate values
    total_value = token0 * price_current + token1
    in_range = (price_current >= price_lower) and (price_current <= price_upper)

    # Calculate IL
    il_result = clmm_impermanent_loss(initial_sol, initial_usd, price_entry, token0, token1, price_current)

    return {"total_value_usd": total_value, "token0_amount": token0, "token1_amount": token1, "in_range": in_range, "impermanent_loss_usd": il_result["il_usd"], "impermanent_loss_pct": il_result["il_pct"]}
