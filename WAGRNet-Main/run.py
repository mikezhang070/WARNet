import os
import sys
file_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print("Project root:", file_dir)
sys.path.append(file_dir)

import torch
import numpy as np
import torch.nn as nn
import argparse
import configparser
from datetime import datetime

from model.DDGCRN import DDGCRN
from model.LSTM_baseline import LSTM_Baseline
from model.TCN_baseline import TCN_Baseline
from model.Transformer_baseline import Transformer_Baseline
from model.GRU_baseline import GRU_Baseline
from model.DLinear_baseline import DLinear_Baseline
from model.WAGRNet import WAGRNet

from model.BasicTrainer import Trainer
from lib.arima_baseline import run_arima_baseline
from lib.hw_baseline import run_holtwinters_baseline
from lib.naive_baseline import run_naive_last_baseline, run_seasonal_naive_baseline

from lib.TrainInits import init_seed
from lib.dataloader import get_dataloader
from lib.TrainInits import print_model_parameters
from lib.metrics import MAE_torch
from lib.exp_paths import get_deep_exp_dir
from lib.load_dataset import get_dataset_defaults
import warnings
warnings.filterwarnings('ignore')


def masked_mae_loss(scaler, mask_value):
    def loss(preds, labels):
        if scaler:
            preds = scaler.inverse_transform(preds)
            labels = scaler.inverse_transform(labels)
        mae = MAE_torch(pred=preds, true=labels, mask_value=mask_value)
        return mae
    return loss


def build_fallback_config(dataset, model_name):
    dataset_defaults = get_dataset_defaults(dataset)
    if not dataset_defaults:
        return None
    model_defaults = {
        'input_dim': 1,
        'output_dim': 1,
        'embed_dim': 12,
        'rnn_units': 64,
        'num_layers': 1,
        'cheb_order': 2,
        'use_day': True,
        'use_week': False,
        'lifting_kernel_size': 4,
        'regu_details': 0.1,
        'regu_approx': 0.1,
    }
    if 'lag' in dataset_defaults:
        model_defaults['seq_len'] = dataset_defaults['lag']

    def _to_str(v):
        if isinstance(v, bool):
            return 'True' if v else 'False'
        return str(v)

    cfg = configparser.ConfigParser()
    cfg['data'] = {k: _to_str(v) for k, v in dataset_defaults.items() if k in [
        'num_nodes', 'lag', 'horizon', 'val_ratio', 'test_ratio', 'tod',
        'normalizer', 'column_wise', 'default_graph', 'steps_per_day', 'days_per_week'
    ]}
    cfg['model'] = {k: _to_str(v) for k, v in model_defaults.items()}
    cfg['train'] = {k: _to_str(v) for k, v in dataset_defaults.items() if k in [
        'loss_func', 'seed', 'batch_size', 'epochs', 'lr_init', 'weight_decay',
        'lr_decay', 'lr_decay_rate', 'lr_decay_step', 'early_stop',
        'early_stop_patience', 'grad_norm', 'max_grad_norm', 'real_value'
    ]}
    cfg['test'] = {k: _to_str(v) for k, v in dataset_defaults.items() if k in [
        'mae_thresh', 'mape_thresh'
    ]}
    cfg['log'] = {k: _to_str(v) for k, v in dataset_defaults.items() if k in [
        'log_step', 'plot'
    ]}
    return cfg


def load_config(dataset, model_name, config_path=None):
    config = configparser.ConfigParser()
    dataset_defaults = get_dataset_defaults(dataset)
    prefer_fallback = dataset_defaults and config_path is None

    current_dir = os.path.dirname(os.path.realpath(__file__))
    config_file = config_path or os.path.join(current_dir, "config_file", f"{dataset}_{model_name}.conf")

    if prefer_fallback:
        fallback_cfg = build_fallback_config(dataset, model_name)
        if fallback_cfg is not None:
            print(f"Config file skipped. Using built-in defaults for {dataset} + {model_name}.")
            return fallback_cfg

    if os.path.exists(config_file):
        read_files = config.read(config_file, encoding="utf-8")
        if not read_files:
            raise RuntimeError(
                f"configparser 未能成功读取配置文件：{config_file}\n"
                f"请检查文件编码（建议 UTF-8）以及文件格式是否正确。"
            )

        required_sections = ["data", "model", "train", "test", "log"]
        missing = [s for s in required_sections if s not in config]
        if missing:
            raise KeyError(
                f"配置文件 {config_file} 缺少 section：{missing}\n"
                f"请确认第一行是否是 [data]，以及各 section 名是否拼写正确。"
            )

        print(f"Loaded config from: {config_file}")
        return config

    fallback_cfg = build_fallback_config(dataset, model_name)
    if fallback_cfg is not None:
        print(f"Config file not found. Using built-in defaults for {dataset} + {model_name}.")
        return fallback_cfg

    raise FileNotFoundError(
        f"配置文件不存在：{config_file}\n"
        f"请确认：\n"
        f"  1) 文件名是否为 {dataset}_{model_name}.conf\n"
        f"  2) 文件放在 config_file 目录下，或者使用 --config 手动指定路径"
    )


def parse_args():
    parser = argparse.ArgumentParser(description='DDGCRN arguments')
    parser.add_argument('--dataset', default='PEMSD4', type=str,
                        help='Dataset name, e.g., PEMSd3, PEMSd4, weather, etc.')
    parser.add_argument('--mode', default='train', type=str, choices=['train', 'test'],
                        help='train or test')
    parser.add_argument('--device', default='cuda:0', type=str,
                        help='Device string, e.g., "cuda:0" or "cpu"')
    parser.add_argument('--debug', default='False', type=eval)
    parser.add_argument('--model', default='DDGCRN', type=str)
    parser.add_argument('--cuda', default=True, type=bool)
    parser.add_argument('--config', default=None, type=str,
                        help='Optional path to config file. If not set, use ./config_file/{dataset}_{model}.conf')
    basic_args, _ = parser.parse_known_args()
    config = load_config(basic_args.dataset, basic_args.model, basic_args.config)

    # ----- data -----
    parser.add_argument('--val_ratio', default=config['data']['val_ratio'], type=float)
    parser.add_argument('--test_ratio', default=config['data']['test_ratio'], type=float)
    parser.add_argument('--lag', default=config['data']['lag'], type=int)
    parser.add_argument('--horizon', default=config['data']['horizon'], type=int)
    parser.add_argument('--num_nodes', default=config['data']['num_nodes'], type=int)
    parser.add_argument('--tod', default=config['data']['tod'], type=eval)
    parser.add_argument('--normalizer', default=config['data']['normalizer'], type=str)
    parser.add_argument('--column_wise', default=config['data']['column_wise'], type=eval)
    parser.add_argument('--default_graph', default=config['data']['default_graph'], type=eval)
    parser.add_argument('--steps_per_day', default=config['data']['steps_per_day'], type=int)
    parser.add_argument('--days_per_week', default=config['data']['days_per_week'], type=int)

    # ----- model -----
    parser.add_argument('--input_dim', default=config['model'].get('input_dim', 1), type=int)
    parser.add_argument('--output_dim', default=config['model'].get('output_dim', 1), type=int)
    parser.add_argument('--embed_dim', default=config['model'].get('embed_dim', 12), type=int)
    parser.add_argument('--rnn_units', default=config['model'].get('rnn_units', 64), type=int)
    parser.add_argument('--num_layers', default=config['model'].get('num_layers', 1), type=int)
    parser.add_argument('--cheb_k', default=config['model'].get('cheb_order', 2), type=int)
    parser.add_argument('--use_day', default=config['model'].get('use_day', True), type=eval)
    parser.add_argument('--use_week', default=config['model'].get('use_week', False), type=eval)
    parser.add_argument('--seq_len', default=config['data'].get('lag', 12), type=int)
    parser.add_argument('--lifting_kernel_size', default=config['model'].get('lifting_kernel_size', 4), type=int)
    parser.add_argument('--regu_details', default=config['model'].get('regu_details', 0.1), type=float)
    parser.add_argument('--regu_approx', default=config['model'].get('regu_approx', 0.1), type=float)

    # ----- train -----
    parser.add_argument('--loss_func', default=config['train']['loss_func'], type=str)
    parser.add_argument('--seed', default=config['train']['seed'], type=int)
    parser.add_argument('--batch_size', default=config['train']['batch_size'], type=int)
    parser.add_argument('--epochs', default=config['train']['epochs'], type=int)
    parser.add_argument('--lr_init', default=config['train']['lr_init'], type=float)
    parser.add_argument('--weight_decay', default=config['train']['weight_decay'], type=float)
    parser.add_argument('--lr_decay', default=config['train']['lr_decay'], type=eval)
    parser.add_argument('--lr_decay_rate', default=config['train']['lr_decay_rate'], type=float)
    parser.add_argument('--lr_decay_step', default=config['train']['lr_decay_step'], type=str)
    parser.add_argument('--early_stop', default=config['train']['early_stop'], type=eval)
    parser.add_argument('--early_stop_patience', default=config['train']['early_stop_patience'], type=int)
    parser.add_argument('--grad_norm', default=config['train']['grad_norm'], type=eval)
    parser.add_argument('--max_grad_norm', default=config['train']['max_grad_norm'], type=int)
    parser.add_argument('--teacher_forcing', default=False, type=bool)
    parser.add_argument('--real_value', default=config['train']['real_value'], type=eval,
                        help='use real value for loss calculation')

    # ----- test -----
    parser.add_argument('--mae_thresh', default=config['test']['mae_thresh'], type=eval)
    parser.add_argument('--mape_thresh', default=config['test']['mape_thresh'], type=float)

    # ----- log -----
    parser.add_argument('--log_dir', default='./', type=str)
    parser.add_argument('--log_step', default=config['log']['log_step'], type=int)
    parser.add_argument('--plot', default=config['log']['plot'], type=eval)

    args = parser.parse_args()
    return args


def setup_device(args):
    if torch.cuda.is_available() and 'cuda' in args.device:
        try:
            device_index = int(str(args.device).split(':')[-1])
            torch.cuda.set_device(device_index)
            device = f"cuda:{device_index}"
        except Exception:
            device = "cuda:0"
            torch.cuda.set_device(0)
    else:
        device = "cpu"

    args.device = device
    print("Using device:", args.device)
    return args


def main():
    args = parse_args()
    print("Parsed args:", args)
    args = setup_device(args)
    init_seed(args.seed)

    model_name = args.model.lower()
    if model_name == 'arima':
        print("[MAIN] Running ARIMA baseline...")
        run_arima_baseline(args)
        return
    if model_name in ['holtwinters', 'holt-winters', 'hw']:
        print("[MAIN] Running Holt-Winters baseline...")
        run_holtwinters_baseline(args)
        return
    if model_name in ['seasonalnaive', 'seasonal_naive', 'snaive']:
        print("[MAIN] Running SeasonalNaive baseline...")
        run_seasonal_naive_baseline(args)
        return
    if model_name in ['naivelast', 'naive_last', 'last']:
        print("[MAIN] Running NaiveLast baseline...")
        run_naive_last_baseline(args)
        return

    if model_name == 'lstm':
        print("[MAIN] Using LSTM_Baseline as model.")
        model = LSTM_Baseline(args)
    elif model_name == 'ddgcrn':
        print("[MAIN] Using DDGCRN as model.")
        model = DDGCRN(args)
    elif model_name == 'tcn':
        print("[MAIN] Using TCN_Baseline as model.")
        model = TCN_Baseline(args)
    elif model_name == 'transformer':
        print("[MAIN] Using Transformer_Baseline as model.")
        model = Transformer_Baseline(args)
    elif model_name == 'gru':
        print("[MAIN] Using GRU_Baseline as model.")
        model = GRU_Baseline(args)
    elif model_name == 'dlinear':
        print("[MAIN] Using DLinear_Baseline as model.")
        model = DLinear_Baseline(args)
    elif model_name in ['plawgru', 'wagrnet']:
        print("[MAIN] Using WAGRNet as model.")
        model = WAGRNet(args)
    else:
        raise ValueError(f"Unsupported model: {args.model}")

    model = model.to(args.device)
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.uniform_(p)
    print_model_parameters(model, only_num=False)

    is_weather = args.dataset.lower() == 'weather'
    train_loader, val_loader, test_loader, scaler = get_dataloader(
        args,
        normalizer=args.normalizer,
        tod=args.tod,
        dow=False,
        weather=is_weather,
        single=False
    )

    if args.loss_func == 'mask_mae':
        loss = masked_mae_loss(scaler, mask_value=0.0)
    elif args.loss_func == 'mae':
        loss = torch.nn.L1Loss().to(args.device)
    elif args.loss_func == 'mse':
        loss = torch.nn.MSELoss().to(args.device)
    else:
        raise ValueError(f"Unsupported loss_func: {args.loss_func}")

    optimizer = torch.optim.Adam(
        params=model.parameters(),
        lr=args.lr_init,
        eps=1.0e-8,
        weight_decay=args.weight_decay,
        amsgrad=False
    )

    lr_scheduler = None
    if args.lr_decay:
        print('Applying learning rate decay.')
        lr_decay_steps = [int(i) for i in list(args.lr_decay_step.split(','))]
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer=optimizer,
            milestones=lr_decay_steps,
            gamma=args.lr_decay_rate
        )

    args.log_dir = get_deep_exp_dir(args)
    print("Deep model log dir:", args.log_dir)

    trainer = Trainer(
        model, loss, optimizer,
        train_loader, val_loader, test_loader,
        scaler, args, lr_scheduler=lr_scheduler
    )

    if args.mode == 'train':
        trainer.train()
    elif args.mode == 'test':
        model_path = os.path.join(current_dir, 'pre-trained', f'{args.dataset}.pth')
        model.load_state_dict(torch.load(model_path, map_location=args.device))
        print(f"Load saved model from: {model_path}")
        trainer.test(model, trainer.args, test_loader, scaler, trainer.logger)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == '__main__':
    main()
