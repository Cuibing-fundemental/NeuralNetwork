# An example of read in the data and train the model. The runner is implemented, while the model used for training need your implementation.
import mynn as nn
from draw_tools.plot import plot

import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
import pickle

# fixed seed for experiment
np.random.seed(309)

train_images_path = r'./dataset/MNIST/train-images-idx3-ubyte.gz'
train_labels_path = r'./dataset/MNIST/train-labels-idx1-ubyte.gz'

with gzip.open(train_images_path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        train_imgs=np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28*28)
    
with gzip.open(train_labels_path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        train_labs = np.frombuffer(f.read(), dtype=np.uint8)


# choose 10000 samples from train set as validation set.
idx = np.random.permutation(np.arange(num))
# save the index.
with open('idx.pickle', 'wb') as f:
        pickle.dump(idx, f)

train_imgs = train_imgs[idx]
train_labs = train_labs[idx]
valid_imgs = train_imgs[:1000]
valid_labs = train_labs[:1000]
train_imgs = train_imgs[10000:]
train_labs = train_labs[10000:]

# N = 10000
# train_imgs = train_imgs[:N]
# train_labs = train_labs[:N]
# valid_imgs = valid_imgs[:N//10]
# valid_labs = valid_labs[:N//10]

# normalize from [0, 255] to [0, 1]
train_imgs = train_imgs / train_imgs.max()
valid_imgs = valid_imgs / valid_imgs.max()

model = nn.models.Model_MLP([train_imgs.shape[-1], 600, 10], 'ReLU', [1e-4] * 2)
optimizer = nn.optimizer.SGD(init_lr=1e-1, model=model)
scheduler = nn.lr_scheduler.StepLR(optimizer=optimizer, step_size=3, gamma=0.1)
loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=train_labs.max()+1)
runner = nn.runner.RunnerM(model, optimizer, nn.metric.accuracy, loss_fn,scheduler=scheduler, batch_size=128)
runner.train([train_imgs, train_labs], [valid_imgs, valid_labs], num_epochs=5, log_iters=100, filename=r'test_MLP_SGD')

# linear_model = nn.models.Model_MLP([train_imgs.shape[-1], 600, 10], 'ReLU', [1e-5, 1e-5])
# optimizer = nn.optimizer.Adam(init_lr=1e-3,model=linear_model)
# loss_fn = nn.op.MultiCrossEntropyLoss(model=linear_model, max_classes=train_labs.max()+1)
# runner = nn.runner.RunnerM(linear_model, optimizer, nn.metric.accuracy, loss_fn, batch_size=128)
# runner.train([train_imgs, train_labs], [valid_imgs, valid_labs], num_epochs=5, log_iters=100, filename=r'MLP_Adam')

random_shuffle = np.random.permutation(784)
print("random shuffle:", random_shuffle[:10])
train_imgs = train_imgs[:, random_shuffle]
valid_imgs = valid_imgs[:, random_shuffle]

train_imgs = train_imgs.reshape(-1, 1, 28, 28)
valid_imgs = valid_imgs.reshape(-1, 1, 28, 28)

# model = nn.models.Model_CNN()
# optimizer = nn.optimizer.SGD(init_lr=1e-1, model=model)
# scheduler = nn.lr_scheduler.StepLR(optimizer=optimizer, step_size=30, gamma=0.5)
# loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=train_labs.max()+1)
# runner = nn.runner.RunnerM(model, optimizer, nn.metric.accuracy, loss_fn,scheduler= scheduler, batch_size=128)
# runner.train([train_imgs, train_labs], [valid_imgs, valid_labs], num_epochs=10, log_iters=100, filename=r'./test_CNN_SGD')

# cnn_model = nn.models.Model_CNN()
# optimizer = nn.optimizer.Adam(init_lr=1e-3, model=cnn_model)
# loss_fn = nn.op.MultiCrossEntropyLoss(model=cnn_model, max_classes=train_labs.max()+1)
# runner = nn.runner.RunnerM(cnn_model, optimizer, nn.metric.accuracy, loss_fn, batch_size=128)
# runner.train([train_imgs, train_labs], [valid_imgs, valid_labs], num_epochs=10, log_iters=100, filename=r'./test_CNN_Adam')

_, axes = plt.subplots(1, 2)
axes.reshape(-1)
_.set_tight_layout(1)
plot(runner, axes)

plt.show()


model.eval()

test_images_path = r'./dataset/MNIST/t10k-images-idx3-ubyte.gz'
test_labels_path = r'./dataset/MNIST/t10k-labels-idx1-ubyte.gz'

with gzip.open(test_images_path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        test_imgs=np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28*28)
    
with gzip.open(test_labels_path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        test_labs = np.frombuffer(f.read(), dtype=np.uint8)

test_imgs = test_imgs / test_imgs.max()
# test_imgs = test_imgs[:, random_shuffle]

logits = model(test_imgs)
print(f"[Test] score: {nn.metric.accuracy(logits, test_labs)}")
