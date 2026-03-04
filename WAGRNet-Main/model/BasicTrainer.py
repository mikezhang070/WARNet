import torch
import math
import os
import time
import copy
import numpy as np
# import pynvml
from lib.logger import get_logger
from lib.metrics import All_Metrics
# pynvml.nvmlInit()
# handle = pynvml.nvmlDeviceGetHandleByIndex(0)

class Trainer(object):
    def __init__(self, model, loss, optimizer, train_loader, val_loader, test_loader,
                 scaler, args, lr_scheduler=None):
        super(Trainer, self).__init__()
        self.model = model
        self.loss = loss
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.scaler = scaler
        self.args = args
        self.lr_scheduler = lr_scheduler
        self.train_per_epoch = len(train_loader)
        if val_loader is not None: # Changed from != None to is not None for consistency
            self.val_per_epoch = len(val_loader)
        self.best_path = os.path.join(self.args.log_dir, 'best_model.pth')
        self.best_test_path = os.path.join(self.args.log_dir, 'best_test_model.pth')
        self.loss_figure_path = os.path.join(self.args.log_dir, 'loss.png')
        # log
        if os.path.isdir(args.log_dir) == False and not args.debug:
            os.makedirs(args.log_dir, exist_ok=True)
        self.logger = get_logger(args.log_dir, name=args.model, debug=args.debug)

        # ===== 实验头信息，参考 MDGNet 风格 =====
        self.logger.info("=" * 80)
        self.logger.info("Args in experiment:")
        self.logger.info("%r", args)
        self.logger.info("Use device: %s", args.device)

        exp_name = f"{args.dataset}_{args.model}"
        if hasattr(args, "model_id"):
            exp_name = f"{exp_name}_{args.model_id}"
        self.exp_name = exp_name
        self.logger.info("Experiment name: %s", self.exp_name)
        self.logger.info("-" * 80)

        def _loader_size(loader):
            if loader is None:
                return 0
            if hasattr(loader, "dataset"):
                try:
                    return len(loader.dataset)
                except Exception:
                    pass
            try:
                return len(loader) * self.args.batch_size
            except Exception:
                return len(loader)

        train_size = _loader_size(self.train_loader)
        val_size = _loader_size(self.val_loader)
        test_size = _loader_size(self.test_loader)

        self.logger.info("train %d", train_size)
        self.logger.info("val   %d", val_size)
        self.logger.info("test  %d", test_size)
        self.logger.info("=" * 80)
        self.logger.info("Experiment log path in: %s", args.log_dir)


    def val_epoch(self, epoch, val_dataloader, i=2):
        self.model.eval()
        total_val_loss = 0
        epoch_time = time.time()
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(val_dataloader):
                data = data.to(self.args.device) # 确保数据在正确设备
                label = target[..., :self.args.output_dim].to(self.args.device) # 确保标签在正确设备

                # ==================================================================
                # 修改点：解包模型输出
                # ==================================================================
                model_output = self.model(data, i)
                
                # 检查模型是否返回了 (预测, 正则化损失) 元组
                if isinstance(model_output, tuple) and len(model_output) == 2:
                    output_preds, wavelet_regularization_loss = model_output
                    # 确保正则化损失是张量，如果为None则设为0
                    if wavelet_regularization_loss is None:
                        wavelet_regularization_loss = torch.tensor(0.0, device=self.args.device)
                    else:
                        wavelet_regularization_loss = wavelet_regularization_loss.to(self.args.device)
                else:
                    # 对于不返回正则化损失的模型，直接使用其输出
                    output_preds = model_output
                    wavelet_regularization_loss = torch.tensor(0.0, device=self.args.device) # 设为0，不影响总损失
                # ==================================================================

                if self.args.real_value:
                    output_preds = self.scaler.inverse_transform(output_preds)
                    # label = self.scaler.inverse_transform(label) # 根据你的注释，这里不反归一化label

                main_loss = self.loss(output_preds, label) # 使用 output_preds
                total_batch_loss = main_loss + wavelet_regularization_loss # 添加正则化损失

                if not torch.isnan(total_batch_loss): # 检查总损失
                    total_val_loss += total_batch_loss.item()
        val_loss = total_val_loss / len(val_dataloader)
        self.logger.info(
            '***********Val Epoch {} (stage {}): average Loss: {:.6f}, eval time: {:.2f} s'.format(
                epoch, i, val_loss, time.time() - epoch_time
            )
        )
        return val_loss

    def test_epoch(self, epoch, test_dataloader, i=2):
        self.model.eval()
        total_test_loss = 0
        epoch_time = time.time()
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(test_dataloader):
                data = data.to(self.args.device) # 确保数据在正确设备
                label = target[..., :self.args.output_dim].to(self.args.device) # 确保标签在正确设备

                # ==================================================================
                # 修改点：解包模型输出
                # ==================================================================
                model_output = self.model(data, i)
                if isinstance(model_output, tuple) and len(model_output) == 2:
                    output_preds, wavelet_regularization_loss = model_output
                    if wavelet_regularization_loss is None:
                        wavelet_regularization_loss = torch.tensor(0.0, device=self.args.device)
                    else:
                        wavelet_regularization_loss = wavelet_regularization_loss.to(self.args.device)
                else:
                    output_preds = model_output
                    wavelet_regularization_loss = torch.tensor(0.0, device=self.args.device)
                # ==================================================================

                if self.args.real_value:
                    output_preds = self.scaler.inverse_transform(output_preds)
                    # label = self.scaler.inverse_transform(label)

                main_loss = self.loss(output_preds, label) # 使用 output_preds
                total_batch_loss = main_loss + wavelet_regularization_loss # 添加正则化损失

                if not torch.isnan(total_batch_loss): # 检查总损失
                    total_test_loss += total_batch_loss.item()
        test_loss = total_test_loss / len(test_dataloader)
        self.logger.info(
            '**********Test Epoch {} (stage {}): average Loss: {:.6f}, eval time: {:.2f} s'.format(
                epoch, i, test_loss, time.time() - epoch_time
            )
        )
        return test_loss

    def train_epoch(self, epoch, i=2):
        """
        i: 阶段标记，1 = 第一层训练，2 = 两层训练
        """
        self.model.train()
        total_loss = 0.0
        epoch_start = time.time()

        for batch_idx, (data, target) in enumerate(self.train_loader):
            data = data.to(self.args.device) # 确保数据在正确设备
            label = target[..., :self.args.output_dim].to(self.args.device) # 确保标签在正确设备
            self.optimizer.zero_grad()

            # ==================================================================
            # 修改点：解包模型输出
            # ==================================================================
            model_output = self.model(data, i)
            if isinstance(model_output, tuple) and len(model_output) == 2:
                output_preds, wavelet_regularization_loss = model_output
                if wavelet_regularization_loss is None:
                    wavelet_regularization_loss = torch.tensor(0.0, device=self.args.device)
                else:
                    wavelet_regularization_loss = wavelet_regularization_loss.to(self.args.device)
            else:
                output_preds = model_output
                wavelet_regularization_loss = torch.tensor(0.0, device=self.args.device)
            # ==================================================================

            if self.args.real_value:
                output_preds = self.scaler.inverse_transform(output_preds)
                # label = self.scaler.inverse_transform(label) # 根据你的注释，这里不反归一化label

            main_loss = self.loss(output_preds, label) # 使用 output_preds
            total_batch_loss = main_loss + wavelet_regularization_loss # 添加正则化损失

            total_batch_loss.backward() # 对总损失进行反向传播

            # add max grad clipping
            if self.args.grad_norm:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
            self.optimizer.step()
            total_loss += total_batch_loss.item() # 累加总损失

            if (batch_idx + 1) % self.args.log_step == 0 or (batch_idx + 1) == self.train_per_epoch:
                self.logger.info(
                    '[Stage {}] Train Epoch {}/{} - Step {}/{} - Batch Loss: {:.6f}'.format(
                        i,
                        epoch,
                        self.args.epochs,
                        batch_idx + 1,
                        self.train_per_epoch,
                        total_batch_loss.item() # 打印总损失
                    )
                )

        train_epoch_loss = total_loss / self.train_per_epoch
        epoch_time = time.time() - epoch_start

        self.logger.info(
            '********[Stage {}] Train Epoch {}/{}: averaged Loss: {:.6f}, epoch time: {:.2f} s'.format(
                i, epoch, self.args.epochs, train_epoch_loss, epoch_time
            )
        )

        if self.args.lr_decay:
            self.lr_scheduler.step()
        return train_epoch_loss

    def train(self):
        self.logger.info(
            ">>>>>>> start training : {} (model={}) >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>".format(
                getattr(self, "exp_name", f"{self.args.dataset}_{self.args.model}"),
                self.args.model
            )
        )

        best_model = None
        best_test_model = None
        not_improved_count = 0
        best_loss = float('inf')
        best_test_loss = float('inf')
        vaild_loss = []
        test_loss = []
        train_time = []
        train_M = []

        # ========== 第一阶段训练（目前 range(1, 0) 实际不会进入，可按需要自行改 epochs） ==========
        self.logger.info("第一层训练")
        for epoch in range(1, 0): # 默认不进入，如果需要训练第一层，请修改 0 为 self.args.epochs + 1
            epoch_start = time.time()
            train_epoch_loss = self.train_epoch(epoch, 1)
            epoch_time = time.time() - epoch_start
            self.logger.info(
                '[Stage 1] Epoch {}/{} finished. Train Loss: {:.6f}, epoch time: {:.2f} s'.format(
                    epoch, self.args.epochs, train_epoch_loss, epoch_time
                )
            )

            if self.val_loader is None: # Changed from == None
                val_dataloader = self.test_loader
            else:
                val_dataloader = self.val_loader
            test_dataloader = self.test_loader

            val_epoch_loss = self.val_epoch(epoch, val_dataloader, 1)
            vaild_loss.append(val_epoch_loss)

            test_epoch_loss = self.test_epoch(epoch, test_dataloader, 1)

            if train_epoch_loss > 1e6:
                self.logger.warning('Gradient explosion detected. Ending...')
                break

            if val_epoch_loss < best_loss:
                best_loss = val_epoch_loss
                not_improved_count = 0
                best_state = True
            else:
                not_improved_count += 1
                best_state = False
            # early stop
            if self.args.early_stop:
                if not_improved_count == self.args.early_stop_patience:
                    self.logger.info(
                        "Validation performance didn\'t improve for {} epochs. Training stops.".format(
                            self.args.early_stop_patience
                        )
                    )
                    break
            # save the best state
            if best_state:
                self.logger.info('*********************************Current best model (stage 1) saved!')
                best_model = copy.deepcopy(self.model.state_dict())

            if test_epoch_loss < best_test_loss:
                best_test_loss = test_epoch_loss
                best_test_model = copy.deepcopy(self.model.state_dict())

        # ========== 第二阶段（两层训练） ==========
        self.logger.info("两层训练")
        for epoch in range(1, self.args.epochs + 1):
            epoch_start = time.time()
            train_epoch_loss = self.train_epoch(epoch, 2)   # stage = 2
            epoch_time = time.time() - epoch_start
            self.logger.info(
                '[Stage 2] Epoch {}/{} finished. Train Loss: {:.6f}, epoch time: {:.2f} s'.format(
                    epoch, self.args.epochs, train_epoch_loss, epoch_time
                )
            )

            if self.val_loader is None: # Changed from == None
                val_dataloader = self.test_loader
            else:
                val_dataloader = self.val_loader
            test_dataloader = self.test_loader

            val_epoch_loss = self.val_epoch(epoch, val_dataloader, 2)
            vaild_loss.append(val_epoch_loss)

            test_epoch_loss = self.test_epoch(epoch, test_dataloader, 2)

            if train_epoch_loss > 1e6:
                self.logger.warning('Gradient explosion detected. Ending...')
                break

            if val_epoch_loss < best_loss:
                best_loss = val_epoch_loss
                not_improved_count = 0
                best_state = True
            else:
                not_improved_count += 1
                best_state = False

            # early stop
            if self.args.early_stop:
                if not_improved_count == self.args.early_stop_patience:
                    self.logger.info(
                        "Validation performance didn\'t improve for {} epochs. Training stops.".format(
                            self.args.early_stop_patience
                        )
                    )
                    break
            # save the best state
            if best_state:
                self.logger.info('*********************************Current best model (stage 2) saved!')
                best_model = copy.deepcopy(self.model.state_dict())

            if test_epoch_loss < best_test_loss:
                best_test_loss = test_epoch_loss
                best_test_model = copy.deepcopy(self.model.state_dict())

        # save the best model to file
        if not self.args.debug:
            torch.save(best_model, self.best_path)
            self.logger.info("Saving current best model to " + self.best_path)
            torch.save(best_test_model, self.best_test_path)
            self.logger.info("Saving current best model to " + self.best_test_path)

        # test: best on val
        self.model.load_state_dict(best_model)
        self.test(self.model, self.args, self.test_loader, self.scaler, self.logger)

        # test: best on test
        self.logger.info("This is best_test_model")
        self.model.load_state_dict(best_test_model)
        self.test(self.model, self.args, self.test_loader, self.scaler, self.logger)

    def save_checkpoint(self):
        state = {
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'config': self.args
        }
        torch.save(state, self.best_path)
        self.logger.info("Saving current best model to " + self.best_path)

    @staticmethod
    def test(model, args, data_loader, scaler, logger, path=None):
        if path is not None: # Changed from != None
            check_point = torch.load(path)
            state_dict = check_point['state_dict']
            # args = check_point['config'] # 避免覆盖当前 args，通常使用传入的 args
            model.load_state_dict(state_dict)
            model.to(args.device)
        model.eval()
        y_pred = []
        y_true = []
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(data_loader):
                data = data.to(args.device) # 确保数据在正确设备
                label = target[..., :args.output_dim].to(args.device) # 确保标签在正确设备

                # ==================================================================
                # 修改点：解包模型输出 (测试时通常不需要正则化损失)
                # 假设测试时使用 stage 2，如果模型 forward 需要 'i' 参数
                # ==================================================================
                model_output = model(data, i=2) # 假设 WeaWGRU 的 forward 方法需要 i 参数
                if isinstance(model_output, tuple) and len(model_output) == 2:
                    output_preds, _ = model_output # 忽略正则化损失
                else:
                    output_preds = model_output
                # ==================================================================

                y_true.append(label.cpu()) # 收集到 CPU
                y_pred.append(output_preds.cpu()) # 收集到 CPU

        if getattr(args, "plot", False):
            for batch_idx, (label, pred) in enumerate(zip(y_true, y_pred)):
                Trainer._plot_batch_predictions(args, scaler, label, pred, logger, batch_idx)

        if args.real_value:
            y_pred = scaler.inverse_transform(torch.cat(y_pred, dim=0))
            y_true = torch.cat(y_true, dim=0)
        else:
            y_pred = torch.cat(y_pred, dim=0)
            y_true = torch.cat(y_true, dim=0)

        for t in range(y_true.shape[1]):
            mae, rmse, mape, _, pcc = All_Metrics(
                y_pred[:, t, ...], y_true[:, t, ...],
                args.mae_thresh, args.mape_thresh
            )
            logger.info(
                "Horizon {:02d}, MAE: {:.4f}, RMSE: {:.4f}, MAPE: {:.4f}".format(
                    t + 1, mae, rmse, mape
                )
            )
        mae, rmse, mape, _, pcc = All_Metrics(
            y_pred, y_true, args.mae_thresh, args.mape_thresh
        )
        logger.info(
            "Average Horizon, MAE: {:.4f}, RMSE: {:.4f}, MAPE: {:.4f}".format(
                mae, rmse, mape
            )
        )

        mse = rmse ** 2
        logger.info("Summary => mse: %.6f, mae: %.6f", mse, mae)
        # per-batch plots are generated earlier when plot is enabled

    @staticmethod
    def _plot_predictions(args, y_true, y_pred, logger):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:
            logger.warning("Plot skipped: matplotlib not available (%s)", exc)
            return

        if y_true.ndim < 3 or y_pred.ndim < 3:
            logger.warning("Plot skipped: unexpected tensor shape y_true=%s y_pred=%s",
                           getattr(y_true, "shape", None), getattr(y_pred, "shape", None))
            return

        node = 0
        horizon = 0
        feature = 0

        max_h = y_true.shape[1] - 1
        max_n = y_true.shape[2] - 1
        max_f = y_true.shape[3] - 1 if y_true.ndim > 3 else 0

        horizon = max(0, min(horizon, max_h))
        node = max(0, min(node, max_n))
        feature = max(0, min(feature, max_f))

        if y_true.ndim > 3:
            true_series = y_true[:, horizon, node, feature].detach().cpu().numpy()
            pred_series = y_pred[:, horizon, node, feature].detach().cpu().numpy()
        else:
            true_series = y_true[:, horizon, node].detach().cpu().numpy()
            pred_series = y_pred[:, horizon, node].detach().cpu().numpy()

        total_len = len(true_series)
        if total_len == 0:
            logger.warning("Plot skipped: empty series")
            return

        true_plot = true_series.astype(float, copy=True)
        pred_plot = pred_series.astype(float, copy=True)

        plt.figure()
        plt.plot(true_plot, label="GroundTruth", linewidth=2)
        plt.plot(pred_plot, label="Prediction", linewidth=2)
        plt.legend()
        save_name = "test.pdf"
        save_path = os.path.join(args.log_dir, save_name)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        logger.info("Saved prediction plot to %s", save_path)

    @staticmethod
    def _plot_batch_predictions(args, scaler, label, pred, logger, batch_idx):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:
            logger.warning("Plot skipped: matplotlib not available (%s)", exc)
            return

        if label is None or pred is None:
            logger.warning("Plot skipped: missing batch tensors")
            return

        label = label.detach().cpu()
        pred = pred.detach().cpu()
        if args.real_value:
            try:
                pred = scaler.inverse_transform(pred)
            except Exception:
                pass

        if label.ndim < 3 or pred.ndim < 3:
            logger.warning("Plot skipped: unexpected batch shape label=%s pred=%s",
                           getattr(label, "shape", None), getattr(pred, "shape", None))
            return

        node = 0
        horizon = 0
        feature = 0

        max_h = label.shape[1] - 1
        max_n = label.shape[2] - 1
        max_f = label.shape[3] - 1 if label.ndim > 3 else 0

        horizon = max(0, min(horizon, max_h))
        node = max(0, min(node, max_n))
        feature = max(0, min(feature, max_f))

        if label.ndim > 3:
            true_series = label[:, horizon, node, feature].numpy()
            pred_series = pred[:, horizon, node, feature].numpy()
        else:
            true_series = label[:, horizon, node].numpy()
            pred_series = pred[:, horizon, node].numpy()

        plt.figure()
        plt.plot(true_series, label="GroundTruth", linewidth=2)
        plt.plot(pred_series, label="Prediction", linewidth=2)
        plt.legend()
        save_name = f"test_batch_{batch_idx:04d}.pdf"
        save_path = os.path.join(args.log_dir, save_name)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()

    @staticmethod
    def _compute_sampling_threshold(global_step, k):
        """
        Computes the sampling probability for scheduled sampling using inverse sigmoid.
        :param global_step:
        :param k:
        :return:
        """
        return k / (k + math.exp(global_step / k))
