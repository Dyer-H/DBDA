import copy
import torch
import threading
import numpy as np
import pandas as pd
import full_network
import data_loader as dl
import load_spectra as ls
import terminal_animations as ta
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, balanced_accuracy_score

batch_size = 32
learning_rate = 0.001
num_epochs = 300

######## RESOURCES ########
# https://www.geeksforgeeks.org/deep-learning/converting-a-pandas-dataframe-to-a-pytorch-tensor/
# https://www.geeksforgeeks.org/machine-learning/encoding-categorical-data-in-sklearn/
# https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html
# https://www.geeksforgeeks.org/python/python-create-simple-animation-for-console-based-application/
# https://www.geeksforgeeks.org/python/multithreading-python-set-1/
# https://www.geeksforgeeks.org/python/implement-inter-thread-communication-with-event-method-in-python/
# https://www.geeksforgeeks.org/machine-learning/training-neural-networks-with-validation-using-pytorch/
# https://docs.pytorch.org/docs/2.14/generated/torch.unique.html

######## NOTES ########
# This time I used sklearn's encoders instead of
# hard coding labels, so if data gets added to/modified, need 
# to store different encoder (did so in the interest of time).
# This also applies to the other encoders.

# There are also a lot of ideas that didn't come from the
# resources above, but instead learned from last week's homework.
# Things like 3d conv and mish activation were just a quick lookup
# so I didn't attach them.

######## THINGS I TRIED ########
# I spent a lot of time building the model architecture, and spent a
# lot of time struggling with the rest. I built the model architecture
# prior to even interacting with the data, and there was a lot of 
# print tensor.shape business to make sure the shape of my inputs
# and outputs was correct for when I actually fed the data into the
# network. There were obviuosly some functions I was unfamiliar
# with while building the model, but I would say I built the 
# majority of the model with very little reliance on AI. The 
# model I initially built is probably as 1-1 as I could get with
# the attached reading.

# The preprocessing stage was pretty awful. The metadata columns
# weren't too bad. I one hot encoded everything that didn't have
# an ordinal relationship, and I just label encoded the ones that
# only had two classifiers. I also didn't use all the columns,
# see the load_spectra file. I initially coded the hyperspectral
# block extraction myself, but it was pretty slow, so I had AI
# speed it up. It created a lookup table, which was a pretty 
# simple optimization that I had overlooked. I was initially
# refiltering/recreating dataframes on every lookup. I also
# didn't use the class_type column, because my intuition
# says that this is label leakage. This preprocessing stage
# took a lot of time. Then I introduced the stratification, 
# to ensure that my training and testing data didn't have
# spatial leakage. 

# Once my preprocessing pipeline was sound, I underwent a lot
# of minor model changes. I tried adding a larger fully connected
# section at the end of the model, primarily to see if there were
# any non-linear relationships between the metadata and the 
# labels, but this degraded model performance so I got rid
# of it. I also tried introducing a larger "growth" rate in the
# densenet spectral section, with 24 instead of 12 in the paper,
# but this just seeemed to slow down model convergence without any
# benefit to accuracy. I then tried to have a longer kernel in the
# initial 3d convolution before the densenet section of the spectral
# branch, which was motivated by the fact that we had more hyperspectral
# bands to work with than the data in the paper. This actually
# stabilized my model convergence, which was averaging between
# 35-65%, and now comfortably between 50-60% with this change.
# I kept this change in the final architecture.

# I then had AI help me build the confusion matrix, but with
# this many classes, it looks pretty awful, even without the 
# labels.

# I didn't split up training and inference because the model
# trains pretty quickly on marvin, and the way I did my 
# preprocessing would necessitate saving a lot of data
# between the training and inference step, which I did
# not want to bother to do.

######## DEBUGGING ########
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
np.set_printoptions(threshold=np.inf)

def main() -> None:
    # some animations to indicate that something is actually happening
    preprocessing_anim_event = threading.Event()
    preprocessing_anim = threading.Thread(
        target = ta.load_data_animation,
        args = (preprocessing_anim_event, )
    )
    preprocessing_anim.start()

    # start preprocessing / get data
    tensor_data = ls.get_relevant_data()

    # stop animations
    preprocessing_anim_event.set()
    preprocessing_anim.join()

    # build datasets for pytorch to use
    train_dataset = dl.HyperspectralDataSet(
        tensor_data["hyperspectral_train"],
        tensor_data["metadata_train"],
        tensor_data["labels_train"],
    )
    validation_dataset = dl.HyperspectralDataSet(
        tensor_data["hyperspectral_validate"],
        tensor_data["metadata_validate"],
        tensor_data["labels_validate"],
    )
    test_dataset = dl.HyperspectralDataSet(
        tensor_data["hyperspectral_test"],
        tensor_data["metadata_test"],
        tensor_data["labels_test"],
    )

    # establish device type
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Running on {device}')

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # mixed precision was failing with this data
    # use_amp = device.type == "cuda"
    use_amp = False

    # can mess with the batch size here
    # also global variable it references
    train_dataloader = torch.utils.data.DataLoader(
        dataset            = train_dataset,
        batch_size         = batch_size,
        shuffle            = True,
        num_workers        = 4,
        pin_memory         = (use_amp),
        persistent_workers = True,
    )

    validation_dataloader = torch.utils.data.DataLoader(
        dataset            = validation_dataset,
        batch_size         = batch_size,
        shuffle            = False,
        num_workers        = 4,
        pin_memory         = (use_amp),
        persistent_workers = True,
    )

    test_dataloader = torch.utils.data.DataLoader(
        dataset            = test_dataset,
        batch_size         = batch_size,
        shuffle            = False,
        num_workers        = 4,
        pin_memory         = (use_amp),
        persistent_workers = True,
    )

    # establish model
    num_classes = len(torch.unique(tensor_data["labels_train"]))
    tensor_shape = (
        tensor_data["hyperspectral_train"].shape[2],
        tensor_data["hyperspectral_train"].shape[3],
        tensor_data["hyperspectral_train"].shape[4],
    )
    model = full_network.DBDA(num_classes, tensor_shape)
    model = model.to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr = learning_rate,
        fused = (use_amp)
    )
    
    # adjusting learning rate at end of paper
    cosine_anneal = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        50
    )
    
    # could have more animations here, but don't want
    # to dedicate a thread to printing when pytorch might
    # use it (even though it probably won't)

    print("Starting Training")
    # start training loop

    best_weights          = None
    best_val_acc          = 0.0
    best_epoch            = 0
    num_epochs_since_best = 0
    patience              = 30

    for epoch in range(num_epochs):
        # early stopping callback
        if num_epochs_since_best >= patience:
            print(f"Early stopping, restoring weights from epoch {best_epoch + 1}")
            model.load_state_dict(best_weights)
            break

        train_loss      = 0.0
        validation_loss = 0.0

        train_correct = 0
        train_total   = 0

        validation_correct = 0
        validation_total   = 0

        model.train()

        for data in train_dataloader:
            hp_data, metadata, labels = data

            hp_data  = hp_data.to(device, non_blocking=True)
            metadata = metadata.to(device, non_blocking=True)
            labels   = labels.to(device, non_blocking=True)

            optimizer.zero_grad()

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp
            ):
                outputs = model(hp_data, metadata)
                loss    = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.detach().item()

            train_preds    = outputs.argmax(dim = 1)
            train_correct += (train_preds == labels).sum().item()
            train_total   += labels.size(0)

        cosine_anneal.step()
        model.eval()

        with torch.no_grad():
            for data in validation_dataloader:
                hp_data, metadata, labels = data

                hp_data  = hp_data.to(device, non_blocking=True)
                metadata = metadata.to(device, non_blocking=True)
                labels   = labels.to(device, non_blocking=True)

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_amp
                ):
                    outputs = model(hp_data, metadata)
                    loss    = criterion(outputs, labels)

                validation_loss += loss.item()

                validation_preds    = outputs.argmax(dim = 1)
                validation_correct += (validation_preds == labels).sum().item()
                validation_total   += labels.size(0)

        val_acc = validation_correct / validation_total * 100

        # early stopping influence
        if val_acc > best_val_acc:
            best_val_acc          = val_acc
            num_epochs_since_best = 0
            best_epoch            = epoch
            best_weights          = copy.deepcopy(model.state_dict())
        else:
            num_epochs_since_best += 1

        print(
            f"[Epoch]: {epoch + 1} "
            f"[Loss]: {train_loss / len(train_dataloader):.4f} "
            f"[Acc]: {train_correct / train_total * 100.0:.4f}% "
            f"[Val Loss]: {validation_loss / len(validation_dataloader):.4f} "
            f"[Val Acc]: {val_acc:.4f}%"
        )

    print("Model Trained!")
    print("Performing Inference")

    model.eval()

    test_correct = 0
    test_total = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for data in test_dataloader:
            hp_data, metadata, labels = data

            hp_data  = hp_data.to(device, non_blocking=True)
            metadata = metadata.to(device, non_blocking=True)
            labels   = labels.to(device, non_blocking=True)

            outputs = model(hp_data, metadata)

            test_preds = outputs.argmax(dim=1)

            test_correct += (test_preds == labels).sum().item()
            test_total += labels.size(0)

            # Move tensors to CPU and convert to lists
            all_predictions.extend(test_preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    # get class labels
    class_encoder: LabelEncoder = ls.get_label_encoder()
    class_names = class_encoder.classes_

    # generate confusion matrix
    confusion_matrix_test = confusion_matrix(
        all_labels,
        all_predictions,
        labels = list(range(num_classes))
    )
    
    confusion_matrix_dataframe = pd.DataFrame(
        confusion_matrix_test,
        index = class_names,
        columns = class_names
    )

    print("Pandas Confusion Matrix:")
    print(confusion_matrix_dataframe)

    print("Numpy Confusion Matrix:")
    print(confusion_matrix_test)

    print(f"Final Accuracy: {test_correct / test_total * 100:.4f}%")

    balanced_acc = balanced_accuracy_score(
        all_labels,
        all_predictions
    )

    print(f"Balanced Accuracy: {balanced_acc * 100:.4f}%")

if __name__ == "__main__":
    main()
