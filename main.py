from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import pandas as pd
import numpy as np
import clmm_math as cm

app = FastAPI(title="Meteora CLMM Backtest API")

# 1. Описываем структуру одной свечи с Meteora
class Candle(BaseModel):
    timestamp: str # или int, если приходит unix time
    open: float
    high: float
    low: float
    close: float
    volume: float

# 2. Обновляем конфиг: теперь он принимает массив свечей вместо имени файла
class StrategyConfig(BaseModel):
    initial_capital: float = 10000.0
    tau: float = 1.0
    mu_bucket: int = 20
    range_lower: float = 50.0  # Нижняя граница
    range_upper: float = 80.0  # Верхняя граница
    candles: List[Candle]      # <--- ДИНАМИЧЕСКИЕ ДАННЫЕ ЗДЕСЬ

@app.post("/simulate")
async def simulate_strategy(config: StrategyConfig):
    # 1. Мгновенно превращаем JSON-массив свечей обратно в Pandas DataFrame
    # Это работает в оперативной памяти и занимает миллисекунды
    df = pd.DataFrame([candle.model_dump() for candle in config.candles])
    
    # Забираем массив цен закрытия для математического движка
    prices = df['close'].values 
    
    # 2. Рассчитываем границы корзин
    bs_Bi, as_Bi, pr_ranges = cm.range_prices(config.range_lower, config.range_upper, config.mu_bucket)
    
    # 3. Индексируем цены
    ind_in_ = np.digitize(prices, pr_ranges, right=True)
    
    # 4. Определяем моменты ребалансировки
    z_moments_time = cm.z_list_t(config.tau, prices, config.mu_bucket, ind_in_)
    p0 = prices[z_moments_time] 
    
    # 5. Считаем распределение долей капитала
    xi_array = cm.x_Nd(config.tau, config.mu_bucket, p0, pr_ranges, 1.0)
    
    # 6. ЗАПУСК ДВИЖКА (v3_model)
    results = cm.v3_model(
        W_init=config.initial_capital,
        ret_reloc=True,
        gas_price=30.0,
        t_epoch=len(z_moments_time),
        z_moments_time=z_moments_time,
        price_set=prices,
        xi_array=xi_array,
        range_prices_func=(bs_Bi, as_Bi, pr_ranges),
        ind_in_func=ind_in_,
        tau=config.tau,
        low_memory=True
    )
    
    final_capital = results[0]
    total_fees = results[5]
    final_costs = results[7]
    
    return {
        "final_capital": round(final_capital, 2),
        "total_fees_earned": round(total_fees, 2),
        "gas_costs": round(final_costs, 2),
        "rebalance_count": len(z_moments_time) - 1,
        "processed_candles": len(df)
    }