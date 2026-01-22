import time
import torch
import argparse
from tqdm import tqdm
from torch.utils.data import DataLoader
from model import Model
from dataset import MultimodalDataset
import numpy as np

def anomaly_window_mse(preds, targets):
    error = (preds - targets) ** 2
    scores = error.mean(dim=(1,2,3,4))
    return scores

# config
RESULT_DIR = "./anomaly_result/"

if __name__ == "__main__":

    # args
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_index", "--g", type=int, default=0, help="GPU index")
    parser.add_argument("--model", "--m", type=str, default="tcn", help="Model setting")
    parser.add_argument("--window_size", "--w", type=int, default=4, help="Window size of sliding window")
    parser.add_argument("--epoch", "--e", type=int, default=10, help="Number of epoch")

    parser.add_argument("--learning_rate", "--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--batch_size", "--b", type=int, default=16, help="Batch size")
    
    parser.add_argument("--checkpoint", "--c", type=str, default=None, help="Existing checkpoint")
    
    args = parser.parse_args()
    MODEL_NAME = args.model.lower()
    EPOCH = args.epoch
    WINDOW_SIZE = args.window_size
    LR = args.learning_rate
    BATCH_SIZE = args.batch_size
    INDEX = args.gpu_index
    CHECKPOINT = args.checkpoint

    # device
    if torch.cuda.is_available() and INDEX < torch.cuda.device_count():
        torch.cuda.set_device(INDEX)
        device = torch.device(f"cuda:{INDEX}")

    else:
        device = torch.device("cpu")

    print(device)

    # model
    model = Model(H=32, W=32, C=1, T=WINDOW_SIZE).to(device)

    print(MODEL_NAME)

    if CHECKPOINT != None and CHECKPOINT.endswith(".ckpt"):
        checkpoint = torch.load(f"{RESULT_DIR}{CHECKPOINT}", map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint['epoch']
    else:
        start_epoch = 0

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    # setup
    temp_data = np.load("data_multi/germany_Temp_24.npy")
    T_Total = temp_data.shape[0]
    assert T_Total == 169, f"Expected 169 Timesteps, got {T_Total}" # We expect 169 timesteps

    TRAIN_START = 0
    TRAIN_END = 120     # Days 1-5

    VAL_START = 120
    VAL_END = 144       # Day 6

    TEST_START = 144
    TEST_END = 168      # Day 7

    # dataset
    val_dataset = MultimodalDataset(t_path="data_multi/germany_Temp_24.npy", h_path="data_multi/germany_Humidity_24.npy", p_path="data_multi/germany_Pressure_24.npy", input_len=4, pred_len=4, start_idx=VAL_START, end_idx=VAL_END)
    test_dataset = MultimodalDataset(t_path="data_multi/germany_Temp_24.npy", h_path="data_multi/germany_Humidity_24.npy", p_path="data_multi/germany_Pressure_24.npy", input_len=4, pred_len=4, start_idx=TEST_START, end_idx=TEST_END)


    # dataloader
    val_loader = DataLoader(val_dataset, batch_size=1, num_workers=2, shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=1, num_workers=2, shuffle=False, pin_memory=True)

    torch.cuda.empty_cache()

    anomaly_scores_val = []
    anomaly_scores_test = []

    with torch.no_grad():
        for frames, targets in val_loader:
            frames = frames.to(device)
            targets = targets.to(device)

            preds = model(frames)
            target_temp = targets[:, :, 0:1, :, :]

            scores = anomaly_window_mse(preds, target_temp)
            anomaly_scores_val.extend(scores.cpu().tolist())
    
    with torch.no_grad():
        for frames, targets in test_loader:
            frames = frames.to(device)
            targets = targets.to(device)

            preds = model(frames)
            target_temp = targets[:, :, 0:1, :, :]

            scores = anomaly_window_mse(preds, target_temp)
            anomaly_scores_test.extend(scores.cpu().tolist())
    
    print("Validation Anomaly (First 10 Scores) :", anomaly_scores_val[:10])
    print("Testing Anomaly (First 10 Scores) :", anomaly_scores_test[:10])

    val_scores = np.array(anomaly_scores_val)
    test_scores = np.array(anomaly_scores_test)

    val_mean = val_scores.mean()
    val_std = val_scores.std()

    val_scores_normalized = (val_scores - val_mean) / val_std
    test_scores_normalized = (test_scores - val_mean) / val_std

    with open(f"{RESULT_DIR}val_anomaly_scores_{MODEL_NAME}_{WINDOW_SIZE}.csv", 'w') as f:
        f.write("Index,Anomaly Score\n")
        for i, s in enumerate(val_scores_normalized):
            f.write(f"{i},{s:.4f}\n")

    with open(f"{RESULT_DIR}test_anomaly_scores_{MODEL_NAME}_{WINDOW_SIZE}.csv", 'w') as f:
        f.write("Index,Anomaly Score\n")
        for i, s in enumerate(test_scores_normalized):
            f.write(f"{i},{s:.4f}\n")

