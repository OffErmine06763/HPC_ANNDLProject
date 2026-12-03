import copy, time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import torch

from ann.environment import environment


class LivePlot:
    def __init__(self, history, max_epochs=None):
        titles = {
            'loss': 'Loss',
            'accuracy': 'Accuracy',
            'f1': 'F1 score (weighted)'
        }

        self.metrics = [
            key.removeprefix('train_')
            for key in history
            if key.startswith('train_')
        ]

        plt.ion()  # Enable interactive mode

        self.fig, self.axes = plt.subplots(
            1, len(self.metrics), figsize=(13, 3.5)
        )

        self.axes = np.atleast_1d(self.axes)
        self.max_epochs = max_epochs

        self.lines = {}

        for ax, metric in zip(self.axes, self.metrics):
            train_line, = ax.plot(
                [], [], color=environment.palette[0], label='Training'
            )
            val_line, = ax.plot(
                [], [], color=environment.palette[1], label='Validation'
            )

            best_line = ax.axvline(
                0, color='#898781', linestyle='--',
                linewidth=1, label='Best epoch'
            )
            best_line.set_visible(False)

            self.lines[metric] = (train_line, val_line, best_line)

            ax.set(
                title=titles.get(metric, metric),
                xlabel='Epoch',
                xlim=(1, max_epochs or 10)
            )
            ax.legend()

        self.fig.tight_layout()
        self.fig.show()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def update(self, history):
        epochs = range(1, len(history['train_loss']) + 1)

        for metric, (train_line, val_line, best_line) in self.lines.items():
            train_line.set_data(epochs, history[f'train_{metric}'])
            val_line.set_data(epochs, history[f'val_{metric}'])

            if history.get('best_epoch', 0):
                best_line.set_xdata([history['best_epoch']] * 2)
                best_line.set_visible(True)

        for ax in self.axes:
            ax.relim()
            ax.autoscale_view(scalex=False, scaley=True)
            ax.set_xlim(1, self.max_epochs or len(history['train_loss']))

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        plt.pause(0.001)



def score(y_true, y_pred, metric):
    """Monitored metric: 'accuracy', or 'f1' for the F1 score averaged over the classes (weighted)."""
    if metric == 'accuracy':
        return accuracy_score(y_true, y_pred)
    return f1_score(y_true, y_pred, average='weighted', zero_division=0)


def print_metrics(y_true, y_pred):
    """Print accuracy, the macro precision, recall and F1 score, and the weighted F1 score."""
    print(f"Accuracy:            {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision (macro):   {precision_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    print(f"Recall (macro):      {recall_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    print(f"F1 score (macro):    {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    print(f"F1 score (weighted): {f1_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, metric):
    """Run one training epoch with mixed precision; return mean loss and the metric."""
    model.train()
    total_loss, targets, preds = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)

        # Forward pass in mixed precision (on the GPU only)
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            logits = model(x)
            loss = criterion(logits, y)

        # Backward pass on the scaled loss; the scaler unscales the gradients before the update
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * x.size(0)
        targets.append(y.cpu())
        preds.append(logits.argmax(dim=1).cpu())
    return total_loss / len(loader.dataset), score(torch.cat(targets), torch.cat(preds), metric)


def evaluate(model, loader, criterion, device, metric):
    """Return mean loss and the metric on a loader, without updating the weights."""
    model.eval()
    total_loss, targets, preds = 0.0, [], []
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += criterion(logits, y).item() * x.size(0)
            targets.append(y.cpu())
            preds.append(logits.argmax(dim=1).cpu())
    return total_loss / len(loader.dataset), score(torch.cat(targets), torch.cat(preds), metric)


def fit(model, train_loader, val_loader, criterion, optimizer, device, epochs, metric='accuracy',
        patience=0, verbose=10, live=0, callback=None):
    """Train for up to `epochs` epochs with mixed precision and return the history.

    With patience > 0, stop after `patience` epochs without improvement of the validation
    metric and restore the weights of the best epoch. A log line every `verbose` epochs and live
    plots every `live` epochs (0 switches them off); `callback(model, epoch)` after every epoch.
    """
    history = {'train_loss': [], 'val_loss': [], f'train_{metric}': [], f'val_{metric}': [], 'best_epoch': 0}
    best_score, best_state, wait = -np.inf, None, 0
    log, start = [], time.time()

    # Gradient scaler for mixed precision, active only on the GPU
    scaler = torch.amp.GradScaler(enabled=device.type == 'cuda')

    live_plot = LivePlot(history, max_epochs=epochs) if live else None

    for epoch in range(1, epochs + 1):
        train_loss, train_score = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, metric)
        val_loss, val_score = evaluate(model, val_loader, criterion, device, metric)
        for key, value in zip(history, [train_loss, val_loss, train_score, val_score]):
            history[key].append(value)
        if callback is not None:
            callback(model, epoch)

        # Keep a copy of the best weights seen so far
        if val_score > best_score:
            best_score, wait = val_score, 0
            history['best_epoch'] = epoch
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        stop = patience > 0 and wait >= patience

        # A log line and the live plots are due on the first and the last epoch, and every `verbose` and `live` epochs
        due = lambda every: every > 0 and (epoch == 1 or epoch % every == 0 or epoch == epochs or stop)
        if due(verbose):
            log.append(f"Epoch {epoch:3d}/{epochs} | Train: loss {train_loss:.4f}, {metric} {train_score:.4f} | "
                       f"Val: loss {val_loss:.4f}, {metric} {val_score:.4f}")
            print(log[-1])
        if due(live):
            live_plot.update(history)
        if stop:
            if verbose:
                print(f"Early stopping at epoch {epoch}")
            break

    # With early stopping, go back to the weights of the best epoch
    if patience > 0:
        model.load_state_dict(best_state)
    history['seconds'] = time.time() - start
    if verbose:
        kept = 'weights restored' if patience > 0 else 'weights of the last epoch kept'
        print(f"Best epoch {history['best_epoch']} | val {metric} {best_score:.4f} ({kept})")
    return history
