from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch import nn
from tqdm import tqdm
from functools import partial

from rnn_clinical_time_series.utils.seed import set_seed, DEFAULT_SEED
from rnn_clinical_time_series.utils.training_utils import get_device, make_run_name, save_checkpoint
from rnn_clinical_time_series.training.metrics import metrics_from_predictions
from rnn_clinical_time_series.data.ecg_recording_loader import load_labels, LABEL_TO_ID
from rnn_clinical_time_series.data.ecg_dataset import ECGDataset, collate_fn
from rnn_clinical_time_series.utils.split import stratified_split, save_ids
from rnn_clinical_time_series.models.vanilla_rnn import VanillaRNN
from rnn_clinical_time_series.models.lstm import LSTMClassifier
from rnn_clinical_time_series.models.lstm_mean_pooling import MeanPoolingLSTMClassifier

##-- Main --##

def main() -> None:
    torch.set_num_threads(8)
    seed = DEFAULT_SEED
    generator = set_seed(seed)
    device = get_device()

    labels = load_labels()
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(labels)
    save_ids("split_train.txt", X_train)
    save_ids("split_val.txt", X_val)
    save_ids("split_test.txt", X_test)

    DOWNSAMPLE_FACTOR = 3 # 300 Hz -> 100 Hz: 3x less compute, QRS still ~10 samples wide
    MAX_LEN = 1000        # samples at 100 Hz = 10 s of signal kept per recording
    batch_size = 64
    train_loader = DataLoader(ECGDataset(X_train, labels, downsample_factor=DOWNSAMPLE_FACTOR), batch_size=batch_size, shuffle=True, collate_fn=partial(collate_fn, max_len=MAX_LEN), generator=generator)
    val_loader = DataLoader(ECGDataset(X_val, labels, downsample_factor=DOWNSAMPLE_FACTOR), batch_size=batch_size, shuffle=False, collate_fn=partial(collate_fn, max_len=MAX_LEN))

    train_targets = torch.tensor([LABEL_TO_ID[labels[record_id]] for record_id in X_train])
    counts = torch.bincount(train_targets, minlength=4).float()
    # Current inverse-frequency weighting
    full_weights = counts.sum() / (4.0 * counts.clamp(min=1))
    # 0 = uniform weights, 1 = current full weighting
    alpha = 0.5
    class_weights = full_weights.pow(alpha)
    loss = nn.CrossEntropyLoss(weight=class_weights.to(device))

    model_class = MeanPoolingLSTMClassifier  # Use VanillaRNN for the baseline
    model = model_class(hidden_size=32, num_layers=1)
    epochs = 20
    lr = 3e-4
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    run_name = make_run_name(model_name=model.name, hidden_size=model.hidden_size, num_layers=model.num_layers,
                             lr=optimizer.param_groups[0]["lr"], seed=seed)
    train(model, train_loader, val_loader, epochs=epochs, run_name=run_name, log_dir="runs/comparaison", device=device, loss=loss, optimizer=optimizer)

##-- Train --##

def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    epochs,
    run_name: str,
    log_dir="runs",
    checkpoint_dir="checkpoints",
    device=None,
    eval_every=1,
    checkpoint_every=20,
    loss = nn.CrossEntropyLoss
):

# Initiating run and metrics logged during the training
    writer = SummaryWriter(log_dir=str(Path(log_dir) / run_name))
    history = {
        "train_loss": [], "train_f1_macro": [], "train_bal_acc": [],
        "val_epoch": [], "val_loss": [], "val_f1_macro": [], "val_bal_acc": [],
    }
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    best_f1 = 0.0

    model.to(device)

    for epoch in tqdm(range(start_epoch, epochs)):
    # --- Training phase ---
        model.train()
        cumloss, count = 0, 0
        preds, targets = [], []
        for signals, labels, lengths in train_loader:
            signals, labels = signals.to(device), labels.to(device)
            optimizer.zero_grad()
            output = model(signals, lengths)
            l = loss(output, labels)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # Clipping to avoid exploding gradient
            optimizer.step()
            cumloss += l.item() * len(signals)
            preds.append(output.argmax(dim=1))
            targets.append(labels)
            count += len(signals)

        train_loss = (cumloss / count)
        m = metrics_from_predictions(torch.cat(preds), torch.cat(targets))
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("F1Macro/train", m["f1_macro"], epoch)
        writer.add_scalar("BalancedAccuracy/train", m["balanced_accuracy"], epoch)
        history["train_loss"].append(train_loss)
        history["train_f1_macro"].append(m["f1_macro"])
        history["train_bal_acc"].append(m["balanced_accuracy"])


    # --- Periodic evaluation on the validation set ---
        if epoch % eval_every == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                cumloss, count = 0, 0
                preds, targets = [], []
                for signals, labels, lengths in val_loader:
                    signals, labels = signals.to(device), labels.to(device)
                    output = model(signals, lengths)
                    l = loss(output, labels)
                    cumloss += l.item() * len(signals)
                    preds.append(output.argmax(dim=1))
                    targets.append(labels)
                    count += len(signals)

            val_loss = (cumloss / count)
            m = metrics_from_predictions(torch.cat(preds), torch.cat(targets))
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("F1Macro/val", m["f1_macro"], epoch)
            writer.add_scalar("BalancedAccuracy/val", m["balanced_accuracy"], epoch)
            history["val_epoch"].append(epoch)
            history["val_loss"].append(val_loss)
            history["val_f1_macro"].append(m["f1_macro"])
            history["val_bal_acc"].append(m["balanced_accuracy"])

            # Best model so far (validation f1 macro)
            if m["f1_macro"] > best_f1:
                best_f1 = m["f1_macro"]
                save_checkpoint(Path(checkpoint_dir) / f"{run_name}" / "best.pt", model, optimizer, epoch, history, run_name, best_f1)

        # --- Periodic checkpoint ---
        if epoch % checkpoint_every == 0 or epoch == epochs - 1:
            save_checkpoint(Path(checkpoint_dir) / f"{run_name}" / "last.pt", model, optimizer, epoch, history, run_name, best_f1)

    writer.close()
    history["run_name"] = run_name

    return history

if __name__ == "__main__":
    main()
