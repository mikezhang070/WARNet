import os
import numpy as np
import pandas as pd

# Dataset-scoped defaults (non-model hyperparameters) so Plateau runs
# without relying on a dedicated config file for data/train/test/log.
_DATASET_DEFAULTS = {
    'WarmSeason': {
        # [data]
        'num_nodes': 6,
        'lag': 12,
        'horizon': 12,
        'val_ratio': 0.2,
        'test_ratio': 0.2,
        'tod': False,
        'normalizer': 'std',
        'column_wise': False,
        'default_graph': True,
        'steps_per_day': 144,
        'days_per_week': 7,
        # [train]
        'loss_func': 'mae',
        'seed': 10,
        'batch_size': 64,
        'epochs': 50,
        'lr_init': 0.003,
        'weight_decay': 0.0,
        'lr_decay': False,
        'lr_decay_rate': 0.3,
        'lr_decay_step': '5,20,40,70',
        'early_stop': True,
        'early_stop_patience': 15,
        'grad_norm': False,
        'max_grad_norm': 5,
        'real_value': True,
        # [test]
        'mae_thresh': None,
        'mape_thresh': 0.0,
        # [log]
        'log_step': 10000,
        'plot': True,
    }
    ,
    'RainSeason': {
        # [data]
        'num_nodes': 7,
        'lag': 9,
        'horizon': 9,
        'val_ratio': 0.2,
        'test_ratio': 0.2,
        'tod': False,
        'normalizer': 'std',
        'column_wise': False,
        'default_graph': True,
        'steps_per_day': 144,
        'days_per_week': 7,
        # [train]
        'loss_func': 'mae',
        'seed': 10,
        'batch_size': 64,
        'epochs': 50,
        'lr_init': 0.003,
        'weight_decay': 0.0,
        'lr_decay': False,
        'lr_decay_rate': 0.3,
        'lr_decay_step': '5,20,40,70',
        'early_stop': True,
        'early_stop_patience': 15,
        'grad_norm': False,
        'max_grad_norm': 5,
        'real_value': True,
        # [test]
        'mae_thresh': None,
        'mape_thresh': 0.0,
        # [log]
        'log_step': 10000,
        'plot': True,
    }
}


def get_dataset_defaults(dataset: str):
    """
    Return non-model defaults for a dataset; currently used to keep
    Plateau values close to the data-loading stack instead of .conf files.
    """
    if not dataset:
        return {}
    if dataset in _DATASET_DEFAULTS:
        return _DATASET_DEFAULTS[dataset]

    dataset_key = str(dataset).strip().casefold()
    for key, value in _DATASET_DEFAULTS.items():
        if key.casefold() == dataset_key:
            return value
    return {}

def load_st_dataset(dataset):
    # output B, N, D (TimeSteps, Num_Nodes, Features)
    if dataset == 'PEMSD3':
        data_path = os.path.join('./data/PeMS03/PEMS03.npz')
        data = np.load(data_path)['data'][:, :, 0]  # only the first dimension, traffic flow data

    elif dataset == 'PEMSD4':
        data_path = os.path.join('./data/PeMS04/PEMS04.npz')
        data = np.load(data_path)['data'][:, :, 0]

    elif dataset == 'PEMSD7':
        data_path = os.path.join('./data/PeMS07/PEMS07.npz')
        data = np.load(data_path)['data'][:, :, 0]

    elif dataset == 'PEMSD8':
        data_path = os.path.join('./data/PeMS08/PEMS08.npz')
        data = np.load(data_path)['data'][:, :, 0]

    elif dataset == 'PEMSD7(L)':
        data_path = os.path.join('./data/PEMS07(L)/PEMS07L.npz')
        data = np.load(data_path)['data'][:, :, 0]

    elif dataset == 'PEMSD7(M)':
        data_path = os.path.join('./data/PEMS07(M)/V_228.csv')
        data = np.array(pd.read_csv(data_path, header=None))

    elif dataset == 'METR-LA':
        data_path = os.path.join('./data/METR-LA/METR.h5')
        data = pd.read_hdf(data_path)

    elif dataset == 'BJ':
        data_path = os.path.join('./data/BJ/BJ500.csv')
        data = np.array(pd.read_csv(data_path, header=0, index_col=0))

    elif dataset == 'weather':
        data_path = os.path.join('./data/weather/weather.csv')
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Weather dataset not found at {data_path}. Please ensure the file exists."
            )
        df = pd.read_csv(data_path, index_col=0, parse_dates=True)
        df = df.select_dtypes(include=np.number)
        if df.empty:
            raise ValueError(
                f"No numerical columns found in {data_path}. Please check your CSV file."
            )

        # df.shape = (T, num_features)，比如 (52696, 21)
        data = df.values.astype(float)  # (T, 21)
        data = np.expand_dims(data, axis=-1)

        print(
            f"Loaded weather.csv. Original DataFrame shape: {df.shape}. "
            f"Processed numpy shape: {data.shape}"
        )
    elif dataset == 'WarmSeason':
        data_path = os.path.join('./data/Plateau/WarmSeason.csv')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Dataset not found at {data_path}")

        df = pd.read_csv(data_path, index_col=0, parse_dates=True)
        df = df.select_dtypes(include=np.number)
        if df.empty:
            raise ValueError(f"No numerical columns found in {data_path}")

        data = df.values.astype(float)      # (T, 6)
        data = np.expand_dims(data, axis=-1)  # (T, 6, 1)

        print(
            f"Loaded SiChuan_Plateau.csv. "
            f"Original DataFrame shape: {df.shape}. "
            f"Processed numpy shape: {data.shape}"
        )

    elif dataset == 'RainSeason':
        data_path = os.path.join('./data/Plateau/RainSeason.csv')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Dataset not found at {data_path}")

        df = pd.read_csv(data_path, index_col=0, parse_dates=True)
        df = df.select_dtypes(include=np.number)
        if df.empty:
            raise ValueError(f"No numerical columns found in {data_path}")

        data = df.values.astype(float)      # (T, 6)
        data = np.expand_dims(data, axis=-1)  # (T, 6, 1)

        print(
            f"Loaded SiChuan_Plateau.csv. "
            f"Original DataFrame shape: {df.shape}. "
            f"Processed numpy shape: {data.shape}"
        )

    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    if len(data.shape) == 2:
        # (TimeSteps, Num_Nodes) -> (TimeSteps, Num_Nodes, 1)
        data = np.expand_dims(data, axis=-1)

    print(
        'Load %s Dataset shaped: ' % dataset,
        data.shape,
        data.max(),
        data.min(),
        data.mean(),
        np.median(data),
    )
    return data