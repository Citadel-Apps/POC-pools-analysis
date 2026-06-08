"""
CLMM Math Module — Uniswap V3 Concentrated Liquidity Backtesting Engine.

Extracted from Backtester_UniswapV3_LiqCurve_.ipynb.
Implements the tau‑strategy for dynamic liquidity allocation across price buckets.
"""

import numpy as np
from scipy.ndimage import shift


def range_prices(pa_t: float, pb_t: float, N_t: int):
    """
    Return a set of upper and lower bucket bounds + a set of all bounds.

    Parameters
    ----------
    pa_t : lower price boundary
    pb_t : upper price boundary
    N_t  : number of buckets
    """
    bs_Bi = np.arange(pb_t, pa_t, -(pb_t - pa_t) / N_t)
    as_Bi = shift(bs_Bi, -1, cval=pa_t)
    pr_ranges = np.append(pb_t, as_Bi)
    return bs_Bi, as_Bi, pr_ranges


def z_list_t(tau: float, prices_c: np.ndarray, mu_bucket: int, ind_in_: np.ndarray):
    """
    Determine the price-instants (indices) at which the reference bucket Z(s) is redefined.

    Parameters
    ----------
    tau       : threshold constant
    prices_c  : array of prices
    mu_bucket : number of buckets
    ind_in_   : digitized bucket indices for each price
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
    Determine the set of shares x_i for capital allocation based on the reference bucket.

    Parameters
    ----------
    tau           : threshold constant
    mu_bucket     : number of buckets
    p0            : prices at allocation moments
    range_prices_ : output of range_prices()
    a             : reference bucket share parameter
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
    """Helper for x_Nd_. Distribute shares on the right side of the reference bucket."""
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
    """Helper for x_Nd_. Distribute shares on the left side of the reference bucket."""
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
    Initialise the contract state matrix.

    Columns: [0]=real reserves token x, [1]=real reserves token y,
             [2]=recorded liquidity, [3-4]=upper/lower bucket bounds,
             [5]=bucket number
    """
    V_Bi = np.zeros((mu_bucket + 2, 6))
    V_Bi[:, 5] = np.arange(0, mu_bucket + 2)
    V_Bi[1:-1, 4] = np.asarray(pa_Bi)  # upper limit
    V_Bi[1:-1, 3] = np.asarray(pb_Bi)  # lower limit
    V_Bi[1:-1, 2] = 0  # fixed liquidity
    return V_Bi


def V_2d(price: float, range_prices_, V_m: np.ndarray, L_cur: float):
    """
    Update the contract state for a single price.

    Parameters
    ----------
    price         : current price
    range_prices_ : output of range_prices()
    V_m           : initial contract state (from V_init)
    L_cur         : current epoch liquidity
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
    Build a 3D contract state array for a set of prices in an epoch.

    Each sheet corresponds to the state at a specific price.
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
    Compute liquidity distribution for capital allocation across buckets.

    Parameters
    ----------
    price_upd : current price at allocation
    W         : current capital
    xi_array  : share vector
    ind_in    : digitised bucket indices for all prices
    z_moment  : index of the allocation moment in the price series
    V_1       : initial contract state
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
