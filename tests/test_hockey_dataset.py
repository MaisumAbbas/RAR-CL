import sys
import torch
from hockey_fight import HockeyFightDataset

# adjust path if needed
root = 'datasets/hockeyFight'

print('Instantiating dataset...')
ds = HockeyFightDataset(root_dir=root, train=False)
print('Dataset length:', len(ds))

loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)

for i, (data, target) in enumerate(loader):
    print('Batch', i, 'data.shape:', getattr(data, 'shape', None), 'target.shape:', getattr(target, 'shape', None))
    if i >= 3:
        break

print('Done')
