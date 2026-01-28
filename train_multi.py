import time
import torch
import argparse
from tqdm import tqdm
from torch.utils.data import DataLoader
from model import Model
from dataset import MultimodalDataset
import numpy as np

# config
RESULT_DIR = "./result_multi/"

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
    model = Model(H=32, W=32, C=3, T=WINDOW_SIZE).to(device) # Multimodal Change

    print(MODEL_NAME)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    if CHECKPOINT != None and CHECKPOINT.endswith(".ckpt"):
        checkpoint = torch.load(f"{RESULT_DIR}{CHECKPOINT}", map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
    else:
        start_epoch = 0

    # setup
    temp_data = np.load("Weatherdataset/temperatureNormalized.npy")
    T_Total = temp_data.shape[0]
    assert T_Total == 1005, f"Expected 1005 Timesteps, got {T_Total}" # We expect 1005 timesteps

    TRAIN_START = 0
    TRAIN_END = 720     # Days 1-5

    VAL_START = 720
    VAL_END = 864       # Day 6

    TEST_START = 864
    TEST_END = 1005      # Day 7

    # dataset
    train_dataset = MultimodalDataset(t_path="Weatherdataset/temperatureNormalized.npy", h_path="Weatherdataset/humidityNormalized.npy", p_path="Weatherdataset/pressureNormalized.npy", input_len=4, pred_len=4, start_idx=TRAIN_START, end_idx=TRAIN_END)
    val_dataset = MultimodalDataset(t_path="Weatherdataset/temperatureNormalized.npy", h_path="Weatherdataset/humidityNormalized.npy", p_path="Weatherdataset/pressureNormalized.npy", input_len=4, pred_len=4, start_idx=VAL_START, end_idx=VAL_END)
    test_dataset = MultimodalDataset(t_path="Weatherdataset/temperatureNormalized.npy", h_path="Weatherdataset/humidityNormalized.npy", p_path="Weatherdataset/pressureNormalized.npy", input_len=4, pred_len=4, start_idx=TEST_START, end_idx=TEST_END)


    # dataloader
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, num_workers=2, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1, num_workers=2, shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=1, num_workers=2, shuffle=False, pin_memory=True)
    
    print(len(train_dataset), len(val_dataset), len(test_dataset))
    print(len(train_loader), len(val_loader), len(test_loader))


    torch.cuda.empty_cache()

    # train & test

    train_mse = []
    val_mse = []
    test_mse = []

    val_mae = []
    test_mae = []

    train_time = []
    val_time = []

    MSE = torch.nn.MSELoss()
    MAE = torch.nn.L1Loss()

    torch.cuda.reset_peak_memory_stats()
    torch.backends.cudnn.benchmark = False

    frames, targets = next(iter(train_loader))
    print(frames.shape)
    print(targets.shape)

    # early stopping init
    best_val_mse = float("inf")
    overfit_max = 3
    overfit_cnt = 0
    last = -1
    # end

    for epoch in range(EPOCH):
        # training
        model.train()
        total_mse = 0
        start_time = time.time()  # Start timer

        count = 0

        for (frames, targets) in train_loader:
            optimizer.zero_grad()

            frames = frames.to(device)
            targets = targets.to(device)

            preds = model(frames)
            pred_temp = preds[:, :, 0:1, :, :]
            target_temp = targets[:, :, 0:1, :, :]
            loss = MSE(pred_temp, target_temp)
            loss.backward()
            optimizer.step()

            total_mse += loss.item()

        train_duration = time.time() - start_time
        train_avg_mse = total_mse / len(train_loader)
        print(f"Training, Epoch {start_epoch + epoch + 1}, MSE: {train_avg_mse:.4f}, Time: {train_duration:.2f}")
        train_mse.append(train_avg_mse)
        train_time.append(train_duration)

        # validation
        
        model.eval()
        total_mse = 0
        total_mae = 0
        start_time = time.time()  # Start timer

        with torch.no_grad():
            for (frames, targets) in val_loader:
                frames = frames.to(device)
                targets = targets.to(device)

                preds = model(frames)
                pred_temp = preds[:, :, 0:1, :, :]
                target_temp = targets[:, :, 0:1, :, :]
                mse = MSE(pred_temp, target_temp) # Multimodal Change
                mae = MAE(pred_temp, target_temp) # Multimodal Change

                total_mse += mse.item()
                total_mae += mae.item()
        
        val_duration = time.time() - start_time
        val_avg_mse = total_mse / len(val_loader)
        val_avg_mae = total_mae / len(val_loader)

        # early stop patch
        if val_avg_mse < best_val_mse:
            best_val_mse = val_avg_mse
            overfit_cnt = 0
        else:
            overfit_cnt += 1
        if overfit_cnt == overfit_max:
            print("Overfitting, stopping training/validation.")
            break
        else:
            last = epoch + 1
        # end

        print(f"Validation, Epoch {start_epoch + epoch + 1}, MSE: {val_avg_mse:.4f}, MAE: {val_avg_mae:.4f}, Time: {val_duration:.2f}")
        val_mse.append(val_avg_mse)
        val_mae.append(val_avg_mae)
        val_time.append(val_duration)

    # Testing
    model.eval()
    total_mse = 0
    total_mae = 0
    with torch.no_grad():
        for (frames, targets) in test_loader:
            frames = frames.to(device)
            targets = targets.to(device)

            preds = model(frames)
            pred_temp = preds[:, :, 0:1, :, :]
            target_temp = targets[:, :, 0:1, :, :]
            mse = MSE(pred_temp, target_temp) # Multimodal Change
            mae = MAE(pred_temp, target_temp) # Multimodal Change

            total_mse += mse.item()
            total_mae += mae.item()
    test_avg_mse = total_mse / len(test_loader)
    test_avg_mae = total_mae / len(test_loader)

    print(f"Testing, MSE: {test_avg_mse:.4f}, MAE: {test_avg_mae:.4f}")

    avg_train_time = sum(train_time) / len(train_time)

    GPU_Usage = torch.cuda.max_memory_allocated() / (1024 ** 2) # bytes to megabytes
    print(f"Peak GPU Usage: {GPU_Usage:.4f} MB")
        
    # save
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': start_epoch + EPOCH
    }, f'{RESULT_DIR}checkpoint_{MODEL_NAME}_{start_epoch + EPOCH}_{WINDOW_SIZE}.ckpt')

    with open(f"{RESULT_DIR}train_time_{MODEL_NAME}_{start_epoch + EPOCH}_{WINDOW_SIZE}.csv", 'w') as f:
        f.write("Epoch,Train Time (Multi - T+H+P)\n")
        for epoch in range(last):
            f.write(f"{start_epoch + epoch + 1},{train_time[epoch]:.4f}\n")
    
    with open(f"{RESULT_DIR}train_mse_{MODEL_NAME}_{start_epoch + EPOCH}_{WINDOW_SIZE}.csv", 'w') as f:
        f.write("Epoch,Train MSE (Multi - T+H+P)\n")
        for epoch in range(last):
            f.write(f"{start_epoch + epoch + 1},{train_mse[epoch]:.4f}\n")

    with open(f"{RESULT_DIR}val_time_{MODEL_NAME}_{start_epoch + EPOCH}_{WINDOW_SIZE}.csv", 'w') as f:
        f.write("Epoch,Val Time (Multi - T+H+P)\n")
        for epoch in range(last):
            f.write(f"{start_epoch + epoch + 1},{val_time[epoch]:.4f}\n")

    with open(f"{RESULT_DIR}val_mse_{MODEL_NAME}_{start_epoch + EPOCH}_{WINDOW_SIZE}.csv", 'w') as f:
        f.write("Epoch,Validation MSE (Multi - T+H+P)\n")
        for epoch in range(last):
            f.write(f"{start_epoch + epoch + 1},{val_mse[epoch]:.4f}\n")

    with open(f"{RESULT_DIR}val_mae_{MODEL_NAME}_{start_epoch + EPOCH}_{WINDOW_SIZE}.csv", 'w') as f:
        f.write("Epoch,Validation MAE (Multi - T+H+P)\n")
        for epoch in range(last):
            f.write(f"{start_epoch + epoch + 1},{val_mae[epoch]:.4f}\n")

    with open(f"{RESULT_DIR}Final_Result_{MODEL_NAME}_{start_epoch + EPOCH}_{WINDOW_SIZE}.csv", 'w') as f:
        f.write("Metric,Value\n")
        f.write(f"Peak GPU Usage (MB),{GPU_Usage:.4f}\n")
        f.write(f"Average Training Time (s),{avg_train_time:.4f}\n")
        f.write(f"Validation MSE, {val_avg_mse:.4f}\n")
        f.write(f"Validation MAE, {val_avg_mae:.4f}\n")
        f.write(f"Test MSE, {test_avg_mse:.4f}\n")
        f.write(f"Test MAE, {test_avg_mae:.4f}\n")