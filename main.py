import argparse
import glob
import os
import time
import random
import numpy as np
import torch
import torch.nn.functional as F
from models import Model
from torch.utils.data import Dataset, random_split
from torch_geometric.data import DataLoader

# === Custom Dataset Loader ===
class CustomGraphDataset(Dataset):
    def __init__(self, root):
        self.root = root
        self.graph_paths = sorted([
            os.path.join(root, f)
            for f in os.listdir(root)
            if f.endswith('.pt')
        ])
        self.graphs = [torch.load(path) for path in self.graph_paths]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=777, help='random seed')
parser.add_argument('--batch_size', type=int, default=16, help='smaller batch for better generalization')
parser.add_argument('--lr', type=float, default=0.001, help='slightly higher learning rate for faster convergence')
parser.add_argument('--weight_decay', type=float, default=0.0005, help='lower L2 penalty')
parser.add_argument('--nhid', type=int, default=256, help='larger hidden size to learn more complex features')
parser.add_argument('--sample_neighbor', type=bool, default=True, help='keep sampling neighbors')
parser.add_argument('--sparse_attention', type=bool, default=True, help='keep sparse attention enabled')
parser.add_argument('--structure_learning', type=bool, default=True, help='keep structure learning on')
parser.add_argument('--pooling_ratio', type=float, default=0.8, help='retain more nodes during pooling')
parser.add_argument('--dropout_ratio', type=float, default=0.2, help='reduce dropout for more capacity')
parser.add_argument('--lamb', type=float, default=1.0, help='trade-off parameter')
parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu', help='specify cuda devices')
parser.add_argument('--epochs', type=int, default=2000, help='train longer for better convergence')
parser.add_argument('--patience', type=int, default=50, help='stop if no improvement after 50 epochs')
parser.add_argument('--dataset_path', type=str, default='C:/Users/P Deepak Sai/Downloads/HGP-SL-master/sleep_data/graphs_db_m_with_psd_loop-29-full-normalized', help='path to custom graph dataset')

args = parser.parse_args()
random.seed(args.seed)
np.random.seed(args.seed)  
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print(f"Loading dataset from {args.dataset_path} ...")
dataset = CustomGraphDataset(args.dataset_path)

args.num_features = dataset[0].x.size(1)
all_labels = torch.cat([data.y.view(-1) for data in dataset])
args.num_classes = int(all_labels.max().item()) + 1

print(args)

num_training = int(len(dataset) * 0.8)
num_val = int(len(dataset) * 0.1)
num_test = len(dataset) - (num_training + num_val)
training_set, validation_set, test_set = random_split(dataset, [num_training, num_val, num_test])

train_loader = DataLoader(training_set, batch_size=args.batch_size, shuffle=True)
val_loader = DataLoader(validation_set, batch_size=args.batch_size, shuffle=False)
test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

model = Model(args).to(args.device)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

best_model_path = 'best_model.pth'

def train():
    min_loss = 1e10
    patience_cnt = 0
    best_epoch = 0
    t = time.time()

    for epoch in range(args.epochs):
        model.train()
        loss_train = 0.0
        correct = 0
        for i, data in enumerate(train_loader):
            optimizer.zero_grad()
            data = data.to(args.device)
            out = model(data)
            loss = F.cross_entropy(out, data.y)
            loss.backward()
            optimizer.step()
            loss_train += loss.item()
            pred = out.max(dim=1)[1]
            correct += pred.eq(data.y).sum().item()
        acc_train = correct / len(train_loader.dataset)
        acc_val, loss_val = compute_test(val_loader)
        print('Epoch: {:04d}'.format(epoch + 1), 'loss_train: {:.6f}'.format(loss_train),
              'acc_train: {:.6f}'.format(acc_train), 'loss_val: {:.6f}'.format(loss_val),
              'acc_val: {:.6f}'.format(acc_val), 'time: {:.6f}s'.format(time.time() - t))

        if loss_val < min_loss:
            min_loss = loss_val
            best_epoch = epoch
            patience_cnt = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_cnt += 1

        if patience_cnt == args.patience:
            break

    print('Optimization Finished! Total time elapsed: {:.6f}'.format(time.time() - t))
    return best_epoch

def compute_test(loader):
    model.eval()
    correct = 0.0
    loss_test = 0.0
    with torch.no_grad():
        for data in loader:
            data = data.to(args.device)
            out = model(data)
            pred = out.max(dim=1)[1]
            correct += pred.eq(data.y).sum().item()
            loss_test += F.cross_entropy(out, data.y).item()
    return correct / len(loader.dataset), loss_test

if __name__ == '__main__':
    best_epoch = train()
    model.load_state_dict(torch.load(best_model_path))
    test_acc, test_loss = compute_test(test_loader)
    print('Test set results, loss = {:.6f}, accuracy = {:.6f}'.format(test_loss, test_acc))
