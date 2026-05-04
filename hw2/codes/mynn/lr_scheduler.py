from abc import abstractmethod
import numpy as np

class scheduler():
    def __init__(self, optimizer) -> None:
        self.optimizer = optimizer
        self.step_count = 0
    
    @abstractmethod
    def step():
        pass


class StepLR(scheduler):
    def __init__(self, optimizer, step_size=30, gamma=0.1) -> None:
        super().__init__(optimizer)
        self.step_size = step_size
        self.gamma = gamma

    def step(self) -> None:
        self.step_count += 1
        # print(f"step count: {self.step_count}")
        # print("*" * 30)
        if self.step_count >= self.step_size:
            # print(f"learning rate has been updated: {self.optimizer.init_lr:.5f} --> {self.optimizer.init_lr * self.gamma:.5f}")
            self.optimizer.init_lr *= self.gamma
            self.step_count = 0
  

class MultiStepLR(scheduler):
    def __init__(self, optimizer, milestones=[30, 80], gamma=0.1) -> None:
        super().__init__(optimizer)
        self.milestones = milestones
        self.gamma = gamma

    def step(self) -> None:
        self.step_count += 1
        if self.step_count in self.milestones:
            self.optimizer.init_lr *= self.gamma



class ExponentialLR(scheduler):
    def __init__(self, optimizer, gamma=0.99) -> None:
        super().__init__(optimizer)
        self.gamma = gamma

    def step(self) -> None:
        self.step_count += 1
        self.optimizer.init_lr *= self.gamma