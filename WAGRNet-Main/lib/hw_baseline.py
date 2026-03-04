import os
import warnings
import numpy as np
import torch
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from lib.metrics import All_Metrics
from lib.logger import get_logger
from lib.arima_baseline import _load_series_from_csv

warnings.filterwarnings("ignore")


def run_holtwinters_baseline(args):
    project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    model_tag = f"HoltWinters_{args.lag}_{args.horizon}"
    log_dir = os.path.join(project_root, "experiments_stats", args.dataset, model_tag)
    os.makedirs(log_dir, exist_ok=True)

    debug_flag = getattr(args, "debug", False)
    logger = get_logger(log_dir, name="HoltWinters", debug=debug_flag)
    logger.info("Experiment log path in: %s", log_dir)
    logger.info("Running Holt-Winters baseline on dataset=%s", args.dataset)

    data = _load_series_from_csv(args, logger=logger)
    T, N = data.shape
    lag = args.lag
    horizon = args.horizon
    val_ratio = args.val_ratio
    test_ratio = args.test_ratio

    logger.info(
        "Config: lag=%d, horizon=%d, val_ratio=%.3f, test_ratio=%.3f",
        lag, horizon, val_ratio, test_ratio,
    )

    n_test = int(T * test_ratio)
    n_val = int(T * val_ratio)
    n_train = T - n_val - n_test

    train_end = n_train
    val_end = n_train + n_val
    test_start = val_end

    logger.info(
        "Split: train=%d, val=%d, test=%d, total=%d",
        n_train, n_val, n_test, T
    )

    train_val = data[:test_start, :]   # (T_trainval, N)
    test_data = data[test_start:, :]   # (n_test, N)

    all_forecasts = np.zeros_like(test_data)  # (n_test, N)

    seasonal_periods = getattr(args, "steps_per_day", 24)
    logger.info("Using seasonal_periods=%d for Holt-Winters", seasonal_periods)

    from pandas import Series

    logger.info("Fitting Holt-Winters models for each of %d variables...", N)
    for j in range(N):
        series = train_val[:, j]

        s = Series(series)
        mask_missing = s <= -9000
        if mask_missing.any():
            mean_val = s[~mask_missing].mean()
            s[mask_missing] = mean_val

        series_clean = s.values

        try:
            model = ExponentialSmoothing(
                series_clean,
                trend="add",
                seasonal="add",
                seasonal_periods=seasonal_periods,
            )
            model_fit = model.fit(optimized=True)
            fc = model_fit.forecast(steps=n_test)
        except Exception as e:

            logger.warning(
                "Holt-Winters failed for variable %d, fallback to naive last-value: %s",
                j, str(e)
            )
            last_val = series_clean[-1]
            fc = np.full(shape=(n_test,), fill_value=last_val, dtype=float)

        all_forecasts[:, j] = fc
        logger.info("  Variable %d/%d done.", j + 1, N)

    pred = all_forecasts   # (n_test, N)
    truth = test_data      # (n_test, N)

    if n_test < horizon:
        raise ValueError(
            f"[HoltWinters] test length {n_test} < horizon {horizon}, cannot build windows."
        )

    S = n_test - horizon + 1
    pred_windows = np.zeros((S, horizon, N))
    true_windows = np.zeros((S, horizon, N))

    for s_idx in range(S):
        for h_idx in range(horizon):
            t_idx = s_idx + h_idx
            pred_windows[s_idx, h_idx, :] = pred[t_idx, :]
            true_windows[s_idx, h_idx, :] = truth[t_idx, :]

    logger.info(
        "Windowed arrays: pred_windows=%s, true_windows=%s",
        pred_windows.shape, true_windows.shape
    )

    mae_thresh = args.mae_thresh
    mape_thresh = args.mape_thresh

    mae_list, rmse_list, mape_list = [], [], []

    logger.info("===== Holt-Winters Horizon-wise metrics =====")
    for h_idx in range(horizon):
        y_pred_h = torch.from_numpy(pred_windows[:, h_idx, :]).float()
        y_true_h = torch.from_numpy(true_windows[:, h_idx, :]).float()

        mae, rmse, mape, _, pcc = All_Metrics(
            y_pred_h, y_true_h, mae_thresh, mape_thresh
        )
        mae_list.append(mae)
        rmse_list.append(rmse)
        mape_list.append(mape)

        logger.info(
            "Horizon %02d: MAE=%.4f, RMSE=%.4f, MAPE=%.4f",
            h_idx + 1, mae, rmse, mape
        )

    mae_avg = float(np.mean(mae_list))
    rmse_avg = float(np.mean(rmse_list))
    mape_avg = float(np.mean(mape_list))

    logger.info("===== Holt-Winters Average over all horizons =====")
    logger.info("Average MAE:  %.4f", mae_avg)
    logger.info("Average RMSE: %.4f", rmse_avg)
    logger.info("Average MAPE: %.4f", mape_avg)

    print(f"[HoltWinters] Log saved to: {log_dir}")
