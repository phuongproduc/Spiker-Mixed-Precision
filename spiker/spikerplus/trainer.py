import os, time, logging, math
import torch
import torch.nn as nn
import torch.nn.functional as fn
from tqdm import tqdm

def round_pow2(x):
    if x <= 0:
        return 0.0
    return 2.0 ** round(math.log2(x))

class Trainer:
    def __init__(self, net, readout_type="mem", optimizer=None,
                 loss_fn=None, dead_zone_range=(0.01, 0.03),
                 threshold_reg_weight=0.0, threshold_target=0.6,
                 decay_reg_weight=0.0, grad_clip_norm=5.0, device=None):
        self.net = net
        self.readout_type = readout_type
        self.dead_zone_min, self.dead_zone_max = dead_zone_range
        self.threshold_reg_weight = threshold_reg_weight
        self.threshold_target = threshold_target
        self.decay_reg_weight = decay_reg_weight
        self.grad_clip_norm = grad_clip_norm
        self.sparsity_weight = 0.0
        self.current_epoch = 0

        # Early-stopping state (theo dõi val_loss, mode='min')
        self.best_val_loss = float('inf')
        self.epochs_no_improve = 0
        self.patience = 20

        self.optimizer = optimizer if optimizer is not None else torch.optim.Adam(
            self.net.parameters(), lr=5e-4, betas=(0.9, 0.999), weight_decay=1e-4
        )
        self.loss_fn = loss_fn if loss_fn is not None else nn.CrossEntropyLoss()
        # device: truyền tường minh (vd "cpu") hoặc tự chọn cuda nếu có
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net.to(self.device)

    def set_sparsity_weight(self, w):
        self.sparsity_weight = w

    def _prepare_inputs(self, data):
        if data.dim() == 3 and data.shape[1] == self.net.n_cycles:
            data = data.permute(1, 0, 2)
        return data.to(self.device)

    def train_one_epoch(self, dataloader, epoch=None):
        if epoch is not None:
            self.current_epoch = epoch
        self.net.train()
        accuracy = 0
        total_loss = 0.0
        pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc="Training", colour="green")
        for batch_idx, (data, labels) in pbar:
            data = self._prepare_inputs(data)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            self.net(data)

            out_rec, targets = self.readout(labels)
            loss_val = self.loss_fn(out_rec, targets)

            # Sparsity (dead‑zone)
            if self.sparsity_weight > 0 and self.net.spk_rec:
                hidden_spk = list(self.net.spk_rec.values())[0]
                rate = hidden_spk.mean()
                if rate < self.dead_zone_min:
                    penalty = (rate - self.dead_zone_min) ** 2
                elif rate > self.dead_zone_max:
                    penalty = (rate - self.dead_zone_max) ** 2
                else:
                    penalty = 0.0
                loss_val += self.sparsity_weight * penalty

            # Threshold regularization
            if self.threshold_reg_weight > 0:
                th_penalty = 0.0
                for layer in self.net.layers.values():
                    if hasattr(layer, 'threshold'):
                        th_penalty += (layer.threshold - self.threshold_target) ** 2
                loss_val += self.threshold_reg_weight * th_penalty

            # Decay regularization (power‑of‑two)
            if self.decay_reg_weight > 0:
                decay_penalty = 0.0
                for name, param in self.net.named_parameters():
                    if 'beta' in name or 'alpha' in name:
                        rounded_decay = round_pow2(1.0 - param.item())  # round_pow2(0.1) = 0.125
                        rounded_beta  = 1.0 - rounded_decay              # 1 - 0.125 = 0.875
                        decay_penalty += (param - rounded_beta)**2
                loss_val += self.decay_reg_weight * decay_penalty

            loss_val.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip_norm)
            self.optimizer.step()

            accuracy += self.compute_accuracy(labels)
            total_loss += loss_val.item()
            pbar.set_postfix({"Loss": f"{loss_val.item():.4f}"})

        return total_loss / (batch_idx + 1), accuracy.item() / (batch_idx + 1)

    def evaluate(self, dataloader):
        self.net.eval()
        accuracy = 0
        total_loss = 0.0
        pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc="Validation", colour="green")
        with torch.no_grad():
            for batch_idx, (data, labels) in pbar:
                data = self._prepare_inputs(data)
                labels = labels.to(self.device)
                self.net(data)
                out_rec, targets = self.readout(labels)
                loss_val = self.loss_fn(out_rec, targets)
                accuracy += self.compute_accuracy(labels)
                total_loss += loss_val.item()
                pbar.set_postfix({"Loss": f"{loss_val.item():.4f}"})
        return total_loss / (batch_idx + 1), accuracy.item() / (batch_idx + 1)

    def readout(self, labels):
        if "mem" in self.readout_type:
            _, out_rec = list(self.net.mem_rec.items())[-1]
            if self.readout_type == "mem_max":
                out_rec, _ = torch.max(out_rec, dim=0, keepdim=True)
            elif self.readout_type == "mem_avg":
                out_rec = torch.mean(out_rec, dim=0, keepdim=True)
            elif self.readout_type == "mem_softmax":
                out_rec = fn.softmax(out_rec, dim=-1)
        else:
            _, out_rec = list(self.net.spk_rec.items())[-1]
            if self.readout_type == "spk_count":
                out_rec = torch.sum(out_rec, dim=0, keepdim=True)
        return out_rec.reshape(-1, out_rec.shape[-1]), labels.repeat(out_rec.shape[0])

    def compute_accuracy(self, labels):
        if "mem" in self.readout_type:
            _, out_rec = list(self.net.mem_rec.items())[-1]
            _, idx = torch.mean(out_rec, dim=0).max(dim=1)
        else:
            _, out_rec = list(self.net.spk_rec.items())[-1]
            _, idx = torch.sum(out_rec, dim=0).max(dim=1)
        return torch.mean((labels == idx).float().detach().cpu())

    def log(self, epoch, train_loss, val_loss, train_acc, val_acc, start_time=None):
        log_msg = f"Epoch {epoch}"
        if start_time:
            log_msg += f" [{time.time()-start_time:.1f}s]"
        log_msg += f" train_loss={train_loss:.4f} val_loss={val_loss:.4f}"
        log_msg += f" train_acc={train_acc*100:.2f}% val_acc={val_acc*100:.2f}%"
        logging.info(log_msg)

    def should_stop(self, val_loss, patience=20):
        """Early stopping theo val_loss (mode='min').

        Cập nhật self.best_val_loss và đếm số epoch không cải thiện.
        Trả về True nếu đã đủ `patience` epoch liên tiếp không giảm val_loss.
        """
        if patience is not None:
            self.patience = patience
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.epochs_no_improve = 0
        else:
            self.epochs_no_improve += 1
        return self.epochs_no_improve >= self.patience

    def store(self, out_dir, out_file=None):
        os.makedirs(out_dir, exist_ok=True)
        if out_file is None:
            out_file = "trained_state_dict.pt"
        torch.save(self.net.state_dict(), os.path.join(out_dir, out_file))
