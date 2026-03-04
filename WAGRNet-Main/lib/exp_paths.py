import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

def _get_history_pred(args):
    history_len = getattr(args, "lag", None)
    pred_len = getattr(args, "horizon", None)
    return history_len, pred_len


def _exp_name(args):
    history_len, pred_len = _get_history_pred(args)
    return f"{args.model}_{history_len}_{pred_len}"


def get_deep_exp_dir(args):
    exp_name = _exp_name(args)
    exp_dir = os.path.join(PROJECT_ROOT, "experiments", args.dataset, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir


def get_stats_exp_dir(args):
    exp_name = _exp_name(args)
    exp_dir = os.path.join(PROJECT_ROOT, "experiments_stats", args.dataset, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir


def get_metrics_path(args, is_stats=True, suffix=None):
    if is_stats:
        exp_dir = get_stats_exp_dir(args)
    else:
        exp_dir = get_deep_exp_dir(args)

    filename = f"metrics_{args.model}"
    if suffix:
        filename += f"_{suffix}"
    filename += ".csv"
    return os.path.join(exp_dir, filename)
