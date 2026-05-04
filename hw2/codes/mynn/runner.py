import pdb
from memory_profiler import profile

import numpy as np
import psutil, os
def log_memory(msg=""):
    mem = psutil.Process(os.getpid()).memory_info().rss / 1024**3
    print(f"[MEM {msg}] {mem:.2f} GB")
from tqdm import tqdm


class RunnerM():
    """
    This is an exmaple to train, evaluate, save, load the model. However, some of the function calling may not be correct 
    due to the different implementation of those models.
    """
    def __init__(self, model, optimizer, metric, loss_fn, batch_size=32, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metric = metric
        self.scheduler = scheduler
        self.batch_size = batch_size

        self.train_scores = []
        self.dev_scores = []
        self.train_loss = []
        self.dev_loss = []

    @profile
    def train(self, train_set, dev_set, **kwargs):

        num_epochs = kwargs.get("num_epochs", 0)
        log_iters = kwargs.get("log_iters", 100)
        filename = kwargs.get("filename", "best_model")

        if not os.path.exists("./best_model"):
            os.mkdir("./best_model")

        best_score = 0

        for epoch in range(num_epochs):
            X, y = train_set
            # print(self.model.layers[0].W[0,0])
            assert X.shape[0] == y.shape[0]

            idx = np.random.permutation(range(X.shape[0]))

            X = X[idx]
            y = y[idx]

            for iteration in range(int(X.shape[0] / self.batch_size) + 1):
                # log_memory("start of iteration")
                train_X = X[iteration * self.batch_size : (iteration+1) * self.batch_size]
                train_y = y[iteration * self.batch_size : (iteration+1) * self.batch_size]

                self.model.clear_grad()
                logits = self.model(train_X)
                trn_loss = self.loss_fn(logits, train_y)
                self.train_loss.append(trn_loss)
                # log_memory("after forward pass")

                # trn_score = self.metric(logits, train_y)

                # the loss_fn layer will propagate the gradients.
                self.loss_fn.backward()
                # log_memory("after backward pass")

                self.optimizer.step()
                
                if (iteration) % log_iters == 0:
                    self.model.eval()
                    trn_score = self.metric(logits, train_y)
                    sum_score, sum_loss = 0, 0
                    total_iter = int(len(dev_set) / self.batch_size) + 1
                    for iteration in range(total_iter):
                        dev_X = dev_set[iteration * self.batch_size : (iteration+1) * self.batch_size]
                        dev_score, dev_loss = self.evaluate(dev_X)
                        sum_score += dev_score
                        sum_loss += dev_loss
                    self.dev_scores.append(sum_score / total_iter)
                    self.dev_loss.append(sum_loss / total_iter)
                    self.train_scores.append(trn_score)
                    print(f"epoch: {epoch}, iteration: {iteration}, lr: {self.optimizer.init_lr:.5f}")
                    print(f"[Train] loss: {trn_loss}, score: {trn_score}")
                    print(f"[Dev] loss: {dev_loss}, score: {dev_score}")
                    self.model.train()

            # log_memory("after evaluation")
            # print(f"[Dev] loss: {dev_loss}, score: {dev_score}")
            if self.scheduler is not None:
                self.scheduler.step()

            if dev_score > best_score:
                save_path = os.path.join("./best_model", filename +'.pickle')
                self.save_model(save_path)
                print(f"best accuracy performence has been updated: {best_score:.5f} --> {dev_score:.5f}")
                best_score = dev_score
            # log_memory("end of epoch")
            print('------------------')
        self.best_score = best_score

    def evaluate(self, data_set):
        X, y = data_set
        logits = self.model(X)
        loss = self.loss_fn(logits, y)
        score = self.metric(logits, y)
        return score, loss
    
    def save_model(self, save_path):
        self.model.save_model(save_path)