import os
import warnings
import numpy as np
import torch
from lib.metrics import All_Metrics
from lib.logger import get_logger
from lib.arima_baseline import _load_series_from_csv
warnings.filterwarnings("ignore")


def _split_series(args, logger, data):
    T, N = data.shape
    val_ratio = args.val_ratio
    test_ratio = args.test_ratio
    horizon = args.horizon

    n_test = int(T * test_ratio)
    n_val = int(T * val_ratio)
    n_train = T - n_val - n_test

    train_end = n_train
    val_end = n_train + n_val
    test_start = val_end

    logger.info(
        "[NaiveBaseline] Split: train=%d, val=%d, test=%d, total=%d",
        n_train, n_val, n_test, T,
    )

    if n_test < horizon:
        raise ValueError(
            f"[NaiveBaseline] test length {n_test} < horizon {horizon}"
        )

    train_val = data[:test_start, :]   # (T_trainval, N)
    test_data = data[test_start:, :]   # (n_test, N)

    return train_val, test_data, test_start


def _make_windows(pred, truth, horizon):
    n_test, N = truth.shape
    S = n_test - horizon + 1
    pred_windows = np.zeros((S, horizon, N))
    true_windows = np.zeros((S, horizon, N))

    for s in range(S):
        for h in range(horizon):
            t_idx = s + h
            pred_windows[s, h, :] = pred[t_idx, :]
            true_windows[s, h, :] = truth[t_idx, :]

    return pred_windows, true_windows


def _eval_and_save(logger, args, stats_dir, model_name, pred_windows, true_windows):
    mae_thresh = args.mae_thresh
    mape_thresh = args.mape_thresh
    _, horizon, _ = pred_windows.shape

    mae_list, rmse_list, mape_list, mse_list = [], [], [], []

    logger.info("")
    logger.info("[%s] ===== Horizon-wise metrics =====", model_name)
    for h in range(horizon):
        y_pred_h = torch.from_numpy(pred_windows[:, h, :]).float()
        y_true_h = torch.from_numpy(true_windows[:, h, :]).float()

        mae, rmse, mape, _, pcc = All_Metrics(
            y_pred_h, y_true_h, mae_thresh, mape_thresh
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
    logger.info("[%s] ===== Average over all horizons =====", model_name)
    logger.info("Average MAE:  %.4f", mae_avg)
    logger.info("Average RMSE: %.4f", rmse_avg)
    logger.info("Average MSE:  %.4f", mse_avg)
    logger.info("Average MAPE: %.4f", mape_avg)

    metrics_path = os.path.join(stats_dir, f"metrics_{model_name}.csv")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("horizon,MAE,RMSE,MSE,MAPE\n")
        for h, (mae, rmse, mse, mape) in enumerate(
            zip(mae_list, rmse_list, mse_list, mape_list),
            start=1
        ):
            f.write(f"{h},{mae:.6f},{rmse:.6f},{mse:.6f},{mape:.6f}\n")
        f.write(f"avg,{mae_avg:.6f},{rmse_avg:.6f},{mse_avg:.6f},{mape_avg:.6f}\n")

    logger.info("[%s] Metrics CSV saved to: %s", model_name, metrics_path)
    print(f"[{model_name}] Log & metrics saved under: {stats_dir}")
def run_naive_last_baseline(args):
    project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    model_tag = f"NaiveLast_{args.lag}_{args.horizon}"
    stats_dir = os.path.join(project_root, "experiments_stats", args.dataset, model_tag)
    os.makedirs(stats_dir, exist_ok=True)

    debug_flag = getattr(args, "debug", False)
    logger = get_logger(stats_dir, name="NaiveLast", debug=debug_flag)

    logger.info("=" * 80)
    logger.info("NaiveLast baseline experiment")
    logger.info("Dataset: %s", args.dataset)
    logger.info("Args: %r", args)
    logger.info("Log directory: %s", stats_dir)
    logger.info("=" * 80)
    data = _load_series_from_csv(args, logger=logger)   # (T, N)
    train_val, test_data, test_start = _split_series(args, logger, data)

    T, N = data.shape
    n_test = test_data.shape[0]
    horizon = args.horizon

    logger.info("[NaiveLast] Full data shape: %s", (T, N))
    logger.info("[NaiveLast] test_data shape: %s", test_data.shape)
    pred = np.zeros_like(test_data)  # (n_test, N)
    for idx in range(n_test):
        global_t = test_start + idx
        prev_t = global_t - 1
        if prev_t < 0:
            prev_t = 0
        pred[idx, :] = data[prev_t, :]
    pred_windows, true_windows = _make_windows(pred, test_data, horizon)
    _eval_and_save(logger, args, stats_dir, "NaiveLast", pred_windows, true_windows)

def run_seasonal_naive_baseline(args):
    project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    model_tag = f"SeasonalNaive_{args.lag}_{args.horizon}"
    stats_dir = os.path.join(project_root, "experiments_stats", args.dataset, model_tag)
    os.makedirs(stats_dir, exist_ok=True)

    debug_flag = getattr(args, "debug", False)
    logger = get_logger(stats_dir, name="SeasonalNaive", debug=debug_flag)

    logger.info("=" * 80)
    logger.info("SeasonalNaive baseline experiment")
    logger.info("Dataset: %s", args.dataset)
    logger.info("Args: %r", args)
    logger.info("Log directory: %s", stats_dir)
    logger.info("=" * 80)
    data = _load_series_from_csv(args, logger=logger)   # (T, N)
    train_val, test_data, test_start = _split_series(args, logger, data)

    T, N = data.shape
    n_test = test_data.shape[0]
    horizon = args.horizon
    season = getattr(args, "steps_per_day", 1)

    logger.info("[SeasonalNaive] Full data shape: %s", (T, N))
    logger.info("[SeasonalNaive] test_data shape: %s", test_data.shape)
    logger.info("[SeasonalNaive] season (steps_per_day): %d", season)

    pred = np.zeros_like(test_data)  # (n_test, N)
    for idx in range(n_test):
        global_t = test_start + idx
        prev_t = global_t - season

        if prev_t < 0:
            prev_t = global_t - 1
            if prev_t < 0:
                prev_t = 0

        pred[idx, :] = data[prev_t, :]
    pred_windows, true_windows = _make_windows(pred, test_data, horizon)
    _eval_and_save(logger, args, stats_dir, "SeasonalNaive", pred_windows, true_windows)
