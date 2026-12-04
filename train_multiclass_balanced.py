import datasets
import modules
import os
import argparse
import torch.backends.cudnn as cudnn
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import label_binarize
from torch.utils.data import Sampler

parser = argparse.ArgumentParser()

#I/O PARAMS
parser.add_argument('--output', type=str, default='.', help='name of output directory')
parser.add_argument('--manifest', required=True, help='path to slide_data.csv')
parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
parser.add_argument('--log', type=str, default='convergence.csv', help='name of log file')
parser.add_argument('--data', required=True, choices=[
    'tcga_idh_prediction',
    'tcga_MGMT_Prediction',
    'tcga_histomolecular_subtype_prediction',
    'Ebrains_cancer_subtype',
    'Ebrains_cancer_diagnosis',
    'tcga_Grade_Prediction',
], help='which data to use')
parser.add_argument('--encoder', required=True, choices=[
    'uni',
    'virchow',
    'gigapath',
    'neuroFM',
    'virchow2',
    'uni2',
], help='which encoder to use')
# Add n_classes parameter
parser.add_argument('--n_classes', type=int, default=None, help='number of classes (if not specified, will be inferred from data)')
parser.add_argument('--mccv', default=1, type=int, choices=list(range(1,21)), help='which seed (default: 1/20)')
#OPTIMIZATION PARAMS
parser.add_argument('--momentum', default=0.9, type=float, help='momentum (default: 0.9)')
parser.add_argument("--lr", default=0.0005, type=float, help="""Learning rate at the end of linear warmup (highest LR used during training).""")
parser.add_argument('--lr_end', type=float, default=1e-6, help="""Target LR at the end of optimization. We use a cosine LR schedule with linear warmup.""")
parser.add_argument("--warmup_epochs", default=10, type=int, help="Number of epochs for the linear learning-rate warm up.")
parser.add_argument('--weight_decay', type=float, default=0.04, help="""Initial value of the weight decay. With ViT, a smaller value at the beginning of training works well.""")
parser.add_argument('--weight_decay_end', type=float, default=0.4, help="""Final value of the weight decay. We use a cosine schedule for WD.""")
parser.add_argument('--nepochs', type=int, default=40, help='number of epochs (default: 40)')
parser.add_argument('--workers', default=0, type=int, help='number of data loading workers (default: 0)')


class MulticlassBalancedMILSampler(Sampler):
    """Sampler that ensures balanced sampling between classes for MIL while keeping batch_size=1.
    Works for both binary and multiclass cases."""

    def __init__(self, dataset, n_classes=None):
        self.dataset = dataset
        self.indices = np.arange(len(dataset))
        self.targets = dataset.df.target.values

        # Validate and handle n_classes parameter
        unique_classes = np.unique(self.targets)
        if n_classes is not None:
            if n_classes < len(unique_classes):
                raise ValueError(f"Specified n_classes ({n_classes}) is less than number of unique classes in data ({len(unique_classes)})")
            self.classes = np.arange(n_classes)
        else:
            self.classes = unique_classes

        # Get indices for each class
        self.class_indices = {c: self.indices[self.targets == c] for c in unique_classes}

        # Calculate class weights based on the actual data distribution
        class_counts = np.bincount(self.targets, minlength=len(self.classes))
        self.class_weights = np.zeros_like(class_counts, dtype=float)


        non_zero_mask = class_counts > 0
        self.class_weights[non_zero_mask] = 1. / class_counts[non_zero_mask]
        self.class_weights = self.class_weights / np.sum(self.class_weights) * len(self.class_weights)


        # Handle classes that might not be present in the data
        for c in self.classes:
            if c not in self.class_indices:
                print(f"Warning: Class {c} not present in the dataset")
                self.class_indices[c] = np.array([])

        # Get size of each class
        self.class_sizes = {c: len(indices) for c, indices in self.class_indices.items()}

        # Use size of minority class for balanced sampling
        self.min_class_size = max(1, min(size for size in self.class_sizes.values() if size > 0))
        self.samples_per_class = self.min_class_size

        # Total samples per epoch (balanced across all classes with data)
        self.samples_per_epoch = self.samples_per_class * sum(1 for size in self.class_sizes.values() if size > 0)

        print("Class distribution:")
        for c in self.classes:
            print(f"Class {c}: {self.class_sizes.get(c, 0)} WSIs")
        print(f"Class weights: {self.class_weights}")
        print(f"Samples per epoch: {self.samples_per_epoch} ({self.samples_per_class} from each present class)")
        assert (len(self.class_weights)) == n_classes


    def get_class_weights(self):
    # """Return equal weights since sampling is already balanced"""
        return np.ones(len(self.classes)) / len(self.classes)

    def __iter__(self):
        print("\n=== Resampling data for new epoch ===")
        balanced_indices = []
        for c in self.classes:
            if c not in self.class_indices or len(self.class_indices[c]) == 0:
                continue

            if self.class_sizes[c] > self.samples_per_class:
                class_indices = np.random.choice(
                    self.class_indices[c],
                    size=self.samples_per_class,
                    replace=False
                )
                print(f"Class {c}: Sampled {self.samples_per_class} from {self.class_sizes[c]} available samples")

            else:
                class_indices = np.random.choice(
                    self.class_indices[c],
                    size=self.samples_per_class,
                    replace=True
                )
                print(f"Class {c}: Sampled {self.samples_per_class} with replacement from {self.class_sizes[c]} available samples")

            balanced_indices.extend(class_indices)

        np.random.shuffle(balanced_indices)
        return iter(balanced_indices)

    def __len__(self):
        return self.samples_per_epoch

def calculate_metrics(outputs, true_labels, n_classes):
    """Calculate metrics handling both binary and multiclass cases"""
    predicted_labels = np.argmax(outputs, axis=1)
    accuracy = accuracy_score(true_labels, predicted_labels)

    if n_classes == 2:
        # For binary case, use the probability of class 1
        auc = roc_auc_score(true_labels, outputs[:, 1])
    else:
        # For multiclass, compute weighted one-vs-rest AUC over observed classes
        true_labels_one_hot = label_binarize(true_labels, classes=np.arange(n_classes))
        unique_classes = np.unique(true_labels)
        filtered_probs = outputs[:, unique_classes]
        auc = roc_auc_score(
            true_labels_one_hot[:, unique_classes],
            filtered_probs,
            average='weighted',
            multi_class='ovr'
        )

    return auc, accuracy

def main():
    global args
    args = parser.parse_args()

    if args.nepochs < 1 or not 0 <= args.warmup_epochs <= args.nepochs:
        parser.error("require 0 <= warmup_epochs <= nepochs and nepochs >= 1")
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    os.makedirs(args.output, exist_ok=True)
    train_dset, val_dset = datasets.get_datasets(args.manifest, args.mccv, args.encoder)

    # Determine number of classes
    if args.n_classes is None:
        n_classes = len(np.unique(train_dset.df.target))
        print(f"Number of classes inferred from data: {n_classes}")
    else:
        n_classes = args.n_classes
        print(f"Using specified number of classes: {n_classes}")

    train_classes = set(train_dset.df.target)
    val_classes = set(val_dset.df.target)
    if n_classes < 2 or train_classes != set(range(n_classes)):
        parser.error("training targets must cover every integer class from 0 to n_classes - 1")
    if not val_classes <= train_classes or len(val_classes) < 2:
        parser.error("validation must contain at least two classes, all present in training")

    # Use balanced sampler for training
    train_sampler = MulticlassBalancedMILSampler(train_dset, n_classes)
    train_loader = torch.utils.data.DataLoader(
        train_dset,
        batch_size=1,  # Keep batch_size=1 for MIL
        sampler=train_sampler,
        num_workers=args.workers
    )

    val_loader = torch.utils.data.DataLoader(
        val_dset,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers
    )

    # Dim of features
    if args.encoder == 'uni':
        args.ndim = 1024
    elif args.encoder == 'virchow':
        args.ndim = 2560
    elif args.encoder == 'neuroFM':
        args.ndim = 1024
    elif args.encoder == 'gigapath':
        args.ndim = 1536
    elif args.encoder == 'virchow2':
        args.ndim = 2560
    elif args.encoder == 'uni2':
        args.ndim = 1536

    # Initialize model with specified number of classes
    gma = modules.GMA(dropout=True, n_classes=n_classes, ndim=args.ndim)
    gma.to(device)



    # Get class weights from the sampler
    class_weights = train_sampler.get_class_weights()
    print('Class weights from sampler:', class_weights)
    weights = torch.FloatTensor(class_weights).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights).to(device)

    params_groups = get_params_groups(gma)
    optimizer = optim.AdamW(params_groups)

    lr_schedule = cosine_scheduler(
        args.lr,
        args.lr_end,
        args.nepochs,
        len(train_loader),
        warmup_epochs=args.warmup_epochs,
    )
    wd_schedule = cosine_scheduler(
        args.weight_decay,
        args.weight_decay_end,
        args.nepochs,
        len(train_loader),
    )
    cudnn.benchmark = device == 'cuda'

    with open(os.path.join(args.output, args.log), 'w') as fconv:
        fconv.write('epoch,metric,value\n')

    # Training loop
    best_auc = float("-inf")

    for epoch in range(args.nepochs + 1):
        if epoch > 0:
            loss = train(epoch, train_loader, gma, criterion, optimizer, lr_schedule, wd_schedule, device)
            print(f'Training\tEpoch: [{epoch}/{args.nepochs}]\tLoss: {loss:.4f}')

            with open(os.path.join(args.output, args.log), 'a') as fconv:
                fconv.write(f'{epoch},loss,{loss}\n')

        # Validation
        outputs = test(epoch, val_loader, gma, device)
        outputs = np.vstack([t.cpu().numpy() for t in outputs])
        true_labels = val_loader.dataset.df.target.values

        # Calculate metrics (handles both binary and multiclass)
        auc, accuracy = calculate_metrics(outputs, true_labels, n_classes)

        print(f'Validation\tEpoch: [{epoch}/{args.nepochs}]\tAUC: {auc:.4f}\tAccuracy: {accuracy:.4f}')

        with open(os.path.join(args.output, args.log), 'a') as fconv:
            fconv.write(f'{epoch},auc,{auc}\n')
            fconv.write(f'{epoch},accuracy,{accuracy}\n')

        is_best = auc > best_auc
        is_final = epoch == args.nepochs
        if is_best or is_final:
            obj = {
                'epoch': epoch,
                'state_dict': gma.state_dict(),
                'auc': auc,
                'accuracy': accuracy,
                'optimizer': optimizer.state_dict(),
                'n_classes': n_classes
            }
            if is_best:
                torch.save(obj, os.path.join(args.output, 'best_model.pth'))
                best_auc = auc
            if is_final:
                torch.save(obj, os.path.join(args.output, 'final_model.pth'))


def test(run, loader, model, device):
    # Set model in test mode
    model.eval()
    # Loop through batches
    output = []
    with torch.no_grad():
        for i, (input, _) in enumerate(loader):
            print('Inference\tEpoch: [{}/{}]\tBatch: [{}/{}]'.format(run, args.nepochs, i+1, len(loader)))
            ## Copy batch to GPU
            input = input.squeeze(0).to(device)
            ## Forward pass
            _, _, slide_output = model(input)
            slide_output = F.softmax(slide_output, dim=1)
            ## Clone output to output vector
            # probs[i] = output.detach()[:,1].item()
            output.append(slide_output.cpu())
    return output

def train(run, loader, model, criterion, optimizer, lr_schedule, wd_schedule, device):
    # Set model in training mode
    model.train()
    # Initialize loss
    running_loss = 0.
    # Loop through batches
    for i, (input, target) in enumerate(loader):
        ## Update weight decay and learning rate according to their schedule
        it = len(loader) * (run-1) + i # global training iteration
        for j, param_group in enumerate(optimizer.param_groups):
            param_group["lr"] = lr_schedule[it]
            if j == 0:  # only the first group is regularized
                param_group["weight_decay"] = wd_schedule[it]

        ## Copy to GPU
        input = input.squeeze(0).to(device)
        target = target.long().to(device)
        ## Forward pass
        _, _, output = model(input)
        ## Calculate loss
        loss = criterion(output, target)
        ## Optimization step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ## Store loss
        running_loss += loss.item()
        print('Training\tEpoch: [{}/{}]\tBatch: [{}/{}]\tLoss: {}'.format(run, args.nepochs, i+1, len(loader), loss.item()))
    return running_loss / len(loader)

def get_params_groups(model):
    regularized = []
    not_regularized = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # we do not regularize biases nor Norm parameters
        if name.endswith(".bias") or len(param.shape) == 1:
            not_regularized.append(param)
        else:
            regularized.append(param)
    return [{'params': regularized}, {'params': not_regularized, 'weight_decay': 0.}]

def cosine_scheduler(base_value, final_value, epochs, niter_per_ep, warmup_epochs=0, start_warmup_value=0):
    warmup_schedule = np.array([])
    warmup_iters = warmup_epochs * niter_per_ep
    if warmup_epochs > 0:
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)

    iters = np.arange(epochs * niter_per_ep - warmup_iters)
    schedule = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters / len(iters)))

    schedule = np.concatenate((warmup_schedule, schedule))
    assert len(schedule) == epochs * niter_per_ep
    return schedule

if __name__ == '__main__':
    main()
