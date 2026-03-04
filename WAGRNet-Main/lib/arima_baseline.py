import os
import warnings
import numpy as np
import pandas as pd
import torch
from statsmodels.tsa.arima.model import ARIMA
from lib.metrics import All_Metrics
from lib.logger import get_logger
from lib.exp_paths import get_stats_exp_dir, get_metrics_path
warnings.filterwarnings("ignore")

def _load_series_from_csv(args, logger=None):
    project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    name = args.dataset.lower()
    if name == "warmseason":
        data_path = os.path.join(project_root, "data", "Plateau", "WarmSeason.csv")
    elif name == "rainseason":
        data_path = os.path.join(project_root, "data", "Plateau", "RainSeason.csv")
    else:
        data_path = os.path.join(project_root, "data", args.dataset, f"{args.dataset}.csv")

    if not os.path.exists(data_path):
        msg = f"[ARIMA] Dataset not found at {data_path}"
        if logger is not None:
            logger.error(msg)
        else:
            print(msg)
        raise FileNotFoundError(msg)

    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    df = df.select_dtypes(include=np.number)
    if df.empty:
        msg = f"[ARIMA] No numerical columns in {data_path}"
        if logger is not None:
            logger.error(msg)
        else:
            print(msg)
        raise ValueError(msg)

    data = df.values.astype(float)  # (T, N)

    msg = f"[ARIMA] Loaded {args.dataset} from {data_path}, shape={data.shape}"
    if logger is not None:
        logger.info(msg)
    else:
        print(msg)

    return data


def _fit_arima_and_forecast(train_series, n_forecast, order=(1, 0, 0)):
    model = ARIMA(train_series, order=order)
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=n_forecast)
    return np.asarray(forecast)


def run_arima_baseline(args):
    project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    model_tag = f"ARIMA_{args.lag}_{args.horizon}"
    stats_dir = os.path.join(project_root, "experiments_stats", args.dataset, model_tag)
    os.makedirs(stats_dir, exist_ok=True)

    debug_flag = getattr(args, "debug", False)
    logger = get_logger(stats_dir, name="ARIMA", debug=debug_flag)

    logger.info("=" * 80)
    logger.info("ARIMA baseline experiment")
    logger.info("Dataset: %s", args.dataset)
    logger.info("Args: %r", args)
    logger.info("Log directory: %s", stats_dir)
    logger.info("=" * 80)

    data = _load_series_from_csv(args, logger=logger)
    T, N = data.shape
    lag = args.lag
    horizon = args.horizon
    val_ratio = args.val_ratio
    test_ratio = args.test_ratio

    logger.info(
        "[ARIMA] Config - lag=%d, horizon=%d, val_ratio=%.3f, test_ratio=%.3f",
        lag, horizon, val_ratio, test_ratio,
    )

    n_test = int(T * test_ratio)
    n_val = int(T * val_ratio)
    n_train = T - n_val - n_test

    train_end = n_train
    val_end = n_train + n_val
    test_start = val_end

    logger.info(
        "[ARIMA] Split: train=%d, val=%d, test=%d, total=%d",
        n_train, n_val, n_test, T,
    )

    train_val = data[:test_start, :]
    test_data = data[test_start:, :]

    all_forecasts = np.zeros_like(test_data)
    logger.info("[ARIMA] Fitting ARIMA(1,0,0) for each of %d variables...", N)

    for j in range(N):
        series = train_val[:, j]
        try:
            fc = _fit_arima_and_forecast(series, n_forecast=n_test, order=(1, 0, 0))
        except Exception as e:
            logger.warning(
                "[ARIMA] Variable %d failed (%s), fallback to last-value.", j + 1, str(e)
            )
            fc = np.full(shape=(n_test,), fill_value=series[-1], dtype=float)

        all_forecasts[:, j] = fc
        logger.info("[ARIMA]   Variable %d/%d done.", j + 1, N)

    pred = all_forecasts
    truth = test_data

    if n_test < horizon:
        msg = f"[ARIMA] test length {n_test} < horizon {horizon}, cannot build windows."
        logger.error(msg)
        raise ValueError(msg)

    S = n_test - horizon + 1
    pred_windows = np.zeros((S, horizon, N))
    true_windows = np.zeros((S, horizon, N))

    for s in range(S):
        for h in range(horizon):
            t_idx = s + h
            pred_windows[s, h, :] = pred[t_idx, :]
            true_windows[s, h, :] = truth[t_idx, :]

    logger.info(
        "[ARIMA] Windowed arrays: pred_windows=%s, true_windows=%s",
        pred_windows.shape, true_windows.shape
    )

    mae_list, rmse_list, mape_list, mse_list = [], [], [], []

    logger.info("")
    logger.info("[ARIMA] ===== Horizon-wise metrics =====")
    for h in range(horizon):
        y_pred_h = torch.from_numpy(pred_windows[:, h, :]).float()
        y_true_h = torch.from_numpy(true_windows[:, h, :]).float()

        mae, rmse, mape, _, pcc = All_Metrics(
            y_pred_h, y_true_h, args.mae_thresh, args.mape_thresh
        )
        mse = rmse ** 2

        mae_list.append(mae)
        rmse_list.append(rmse)
        mape_list.append(mape)
        mse_list.append(mse)

        logger.info(
            "Horizon %02d: MAE=%.4f, RMSE=%.4f, MSE=%.4f, MAPE=%.4f",
            h + 1, mae, rmse, mse, mape
        )

    mae_avg = float(np.mean(mae_list))
    rmse_avg = float(np.mean(rmse_list))
    mape_avg = float(np.mean(mape_list))
    mse_avg = float(np.mean(mse_list))

    logger.info("")
    logger.info("[ARIMA] ===== Average over all horizons =====")
    logger.info("Average MAE:  %.4f", mae_avg)
    logger.info("Average RMSE: %.4f", rmse_avg)
    logger.info("Average MSE:  %.4f", mse_avg)
    logger.info("Average MAPE: %.4f", mape_avg)

    metrics_path = os.path.join(stats_dir, "metrics_ARIMA.csv")

    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("horizon,MAE,RMSE,MSE,MAPE\n")
        for h, (mae, rmse, mse, mape) in enumerate(
            zip(mae_list, rmse_list, mse_list, mape_list), start=1
        ):
            f.write(f"{h},{mae:.6f},{rmse:.6f},{mse:.6f},{mape:.6f}\n")

        f.write(f"avg,{mae_avg:.6f},{rmse_avg:.6f},{mse_avg:.6f},{mape_avg:.6f}\n")

    logger.info("[ARIMA] Metrics CSV saved to: %s", metrics_path)
    print(f"[ARIMA] Log & metrics saved under: {stats_dir}")
