import argparse
import datetime as dt
import os
from pathlib import Path

from matplotlib import pyplot as plt

from models.tools.trainingConfig import TrainingConfig
import torch
from torch import nn
from torch_lr_finder import LRFinder, TrainDataLoaderIter, ValDataLoaderIter
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from models.iSLRBiLSTM import ISLRBiLSTM
from data_loading.dataset import ISLRDataset

DATETIME_FORMAT = '%Y-%m-%d_%H-%M-%S'

class customTrainDataLoaderIter(TrainDataLoaderIter):
    def inputs_labels_from_batch(self, batch_data):
        inputs, lengths, labels = batch_data
        return (inputs, lengths), labels

class customValDataLoaderIter(ValDataLoaderIter):
    def inputs_labels_from_batch(self, batch_data):
        inputs, lengths, labels = batch_data
        return (inputs, lengths), labels

class customModelWrapper(nn.Module):
    def __init__(self, model):
        super(customModelWrapper, self).__init__()
        self.model = model

    def forward(self, inputs):
        x, lengths = inputs
        return self.model(x=x, lengths=lengths)
    
def parse_arguments():
    """Parse command-line arguments for training configuration."""
    arg_parser = argparse.ArgumentParser(
        description="Launch training."
    )
    arg_parser.add_argument(
        "--model_name",
        help="Name of the model to train. Used for output file naming."
    )
    arg_parser.add_argument(
        "--runs-dir-path",
        help="Path to the dataset root directory.",
    )
    arg_parser.add_argument(
        "--dataset-dir-path",
        help="Path to the dataset root directory.",
    )
    arg_parser.add_argument(
        "--training_split-file-name",
        help="Path to the training split CSV file.",
    )
    arg_parser.add_argument(
        "--validation_split-file-name",
        help="Path to the validation split CSV file.",
    )
    arg_parser.add_argument(
        "--CPU_workers",
        type=int,
        help="Number of workers for mediapipe extraction"
    )
    arg_parser.add_argument(
        "--learning-rate",
        type=float,
        help="Learning rate for the optimizer."
    )
    arg_parser.add_argument(
        "--batch-size",
        type=int,
        help="Batch size for training."
    )
    arg_parser.add_argument(
        "--num-epochs",
        type=int,
        help="Number of training epochs."
    )
    arg_parser.add_argument(
        "--augmentation-prob",
        type=float,
        help="Probability of data augmentation."
    )
    arg_parser.add_argument(
        "--dropout-prob",
        type=float,
        help="Dropout probability."
    )
    arg_parser.add_argument(
        "--noise-std",
        type=float,
        help="Standard deviation for noise."
    )
    arg_parser.add_argument(
        "--label-mapping",
        type=str,
        help="Link between labels name and their id."
    )
    arg_parser.add_argument(
        "--lr-finder",
        action="store_true",
        help="Useful to verify if the choice of parameters is correct."
    )

    args = arg_parser.parse_args()
    return args

def create_dataloaders(config:TrainingConfig):
    """Create training and validation DataLoaders. Returns (training_loader, validation_loader)."""
    # Dataset creation
    training_set =  ISLRDataset(split_file=config.training_split_file_path,
                                label_mapping=config.label_mapping_path,
                                processed_landmarks_dir=config.training_processed_landmarks_dir,
                                augmentation_prob=config.augmentation_prob,
                                noise_std=config.noise_std,
                                is_training=True)

    
    validation_set = ISLRDataset(split_file=config.validation_split_file_path,
                                 label_mapping=config.label_mapping_path,
                                 processed_landmarks_dir=config.validation_processed_landmarks_dir,
                                 is_training=False)
    
    training_loader = DataLoader(dataset=training_set, 
                                    batch_size=config.batch_size, 
                                    shuffle=True,
                                    pin_memory=True,
                                    num_workers=config.CPU_workers,
                                    collate_fn=training_set.collate_fn)

    validation_loader = DataLoader(dataset=validation_set, 
                                    batch_size=config.batch_size, 
                                    shuffle=False,
                                    pin_memory=True,
                                    num_workers=config.CPU_workers,
                                    collate_fn=training_set.collate_fn)

    return training_loader, validation_loader

def train(model:torch.nn.Module, training_loader:DataLoader, validation_loader:DataLoader, criterion:torch.nn.Module, optimizer:torch.optim.Optimizer, start_epoch_number:int, num_epochs:int, model_name:str, runs_dir_path:Path):
    """Train model with early stopping, logging best weights to disk."""
    writer = SummaryWriter(log_dir=runs_dir_path / model_name)

    timestamp = dt.datetime.today().strftime(format=DATETIME_FORMAT)
    best_vloss = torch.inf

    patience = 5
    patience_counter = 0

    for epoch_idx in range(start_epoch_number, num_epochs):
        
        avg_loss = train_one_epoch(model=model, training_loader=training_loader, criterion=criterion, optimizer=optimizer)
        
        avg_vloss, avg_vacc = validate(model=model, validation_loader=validation_loader, criterion=criterion)

        writer.add_scalar("Loss/Train", avg_loss, epoch_idx)
        writer.add_scalar("Loss/Validation", avg_vloss, epoch_idx)
        writer.add_scalar("Acc/Validation", avg_vacc, epoch_idx)
        
        print(f"Epoch {epoch_idx + 1}/{num_epochs} | train loss: {avg_loss:.4f} | val loss: {avg_vloss:.4f} | val acc: {avg_vacc:.4f}")

        # Track best performance, and save the model's state
        if avg_vloss < best_vloss:
            patience_counter = 0
            best_vloss = avg_vloss
            epoch_name = f'{timestamp}_{epoch_idx}'
            torch.save(model.state_dict(), runs_dir_path / model_name / f"model-state-dict_{epoch_name}")
            torch.save(optimizer.state_dict(), runs_dir_path / model_name / f"optimizer-state-dict_{epoch_name}")
        elif epoch_idx > 10:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch_idx}")
                break
def train_one_epoch(model:torch.nn.Module, training_loader:DataLoader, criterion:torch.nn.Module, optimizer:torch.optim.Optimizer):
    """Train for one epoch. Returns average training loss."""
    running_loss = 0
    model.train()
    for data in training_loader:
        # Get batch's data
        inputs, lengths, labels = data
        if torch.isnan(inputs).any():
            print("Alerte ! Les données d'entrée contiennent déjà des NaN !")
            break
        inputs = inputs.to(device="cuda")
        lengths = lengths.to(device="cuda")
        labels = labels.to(device="cuda")

        optimizer.zero_grad()

        outputs = model(x=inputs, lengths=lengths)

        loss = criterion(outputs, labels)

        loss.backward()

        # with torch.no_grad(): is useless because it is included in optimizer.step()
        optimizer.step()
        
        running_loss += loss.item()

    return running_loss / len(training_loader)

def validate(model:torch.nn.Module, validation_loader:DataLoader, criterion:torch.nn.Module):
    """Validate model. Returns (average_loss, accuracy)."""
    running_loss = 0
    running_corrects = 0
    nb_samples = 0
    model.eval()
    with torch.no_grad():
        for data in validation_loader:
            inputs, lengths, labels = data

            inputs = inputs.to(device="cuda")
            lengths = lengths.to(device="cuda")
            labels = labels.to(device="cuda")

            outputs = model(x=inputs, lengths=lengths)

            loss = criterion(outputs, labels)
            
            running_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            running_corrects += torch.sum(preds == labels).item()

            nb_samples += labels.size(0)

    return running_loss / len(validation_loader), running_corrects / nb_samples


    

def main():
    """Main training pipeline: parse args, create loaders, initialize model, and train."""
    args = parse_arguments()

    training_config = TrainingConfig(
        model_name=args.model_name,
        runs_dir_path=args.runs_dir_path,
        dataset_dir_path=args.dataset_dir_path,
        training_split_file_name=args.training_split_file_name,
        validation_split_file_name=args.validation_split_file_name,
        label_mapping=args.label_mapping,
        CPU_workers=args.CPU_workers,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_epoch=args.num_epochs,
        augmentation_prob=args.augmentation_prob,
        dropout_prob=args.dropout_prob,
        noise_std=args.noise_std,
    )

    training_config.save_to_json(save_directory=training_config.runs_dir_path / training_config.model_name)

    training_loader, validation_loader = create_dataloaders(config=training_config)

    model = ISLRBiLSTM(input_size=1605, hidden_size=256, num_classes=2731, dropout_prob=training_config.dropout_prob)

    model = model.to(device="cuda")

    # TODO : add weights in the cross-entropy to penalize more little represented words : vérifier si c'est dans train ou dans all ? Attention ce doit être un tenseur.
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=training_config.learning_rate)


    # Try to load last model state if it is a resume
    runs_model_dir_path = training_config.runs_dir_path / training_config.model_name
    list_model_states = list(runs_model_dir_path.glob("model-state-dict*"))

    # TODO check la reprise
    # TODO weight decay dans optim d'Adam
    if len(list_model_states) > 0:
        last_model_state = max(list_model_states, key=os.path.getmtime)
        
        # Try to load last optimizer state if it is a resume
        list_optimizer_states = list(runs_model_dir_path.glob("optimizer-state-dict*"))
        last_optimizer_state = max(list_optimizer_states, key=os.path.getmtime)

        start_epoch_num = int(last_optimizer_state.name.split('_')[-1]) + 1

        model.load_state_dict(torch.load(last_model_state))
        optimizer.load_state_dict(torch.load(last_optimizer_state))
        print(f"Resume training. Next epoch: {start_epoch_num}")
    else:
        start_epoch_num = 0

    if args.lr_finder:
        custom_train_iter = customTrainDataLoaderIter(data_loader=training_loader)
        custom_val_iter = customValDataLoaderIter(data_loader=validation_loader)
        wrapped_model = customModelWrapper(model)
        # lr_finder = LRFinder(model=wrapped_model, optimizer=optimizer, criterion=criterion, device="cuda")
        # lr_finder.range_test(train_loader=custom_train_iter, end_lr=1, num_iter=100)
        # ax, lr_suggested= lr_finder.plot()
        # ax.figure.savefig(training_config.runs_dir_path / "first_lr_finder.png")
        # plt.close('all')

        # lr_finder.reset()

        lr_finder = LRFinder(model=wrapped_model, optimizer=optimizer, criterion=criterion, device="cuda")
        lr_finder.range_test(train_loader=custom_train_iter, val_loader=custom_val_iter, start_lr=2e-3, end_lr=2e-2, num_iter=100, step_mode="linear")
        ax, _ = lr_finder.plot(log_lr=False)
        ax.figure.savefig(training_config.runs_dir_path / "lr_finder_Leslie_Smith.png")
        plt.close('all')
        lr_finder.reset()
        
    else:
        train(model=model, training_loader=training_loader, validation_loader=validation_loader, criterion=criterion, optimizer=optimizer, num_epochs=training_config.num_epoch, model_name=training_config.model_name, runs_dir_path=training_config.runs_dir_path, start_epoch_number=start_epoch_num)


if __name__ == "__main__":
    main()