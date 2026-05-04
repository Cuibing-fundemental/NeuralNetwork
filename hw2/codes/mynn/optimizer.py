from abc import abstractmethod
import numpy as np


class Optimizer:
    def __init__(self, init_lr, model) -> None:
        self.init_lr = init_lr
        self.model = model

    @abstractmethod
    def step(self):
        pass


class SGD(Optimizer):
    def __init__(self, init_lr, model):
        super().__init__(init_lr, model)
    
    def step(self):
        for layer in self.model.layers:
            if layer.optimizable == True:
                for key in layer.params.keys():
                    # print(key, layer.params[key].shape, layer.grads[key].shape)
                    # print('before update: ', layer.params[key][0,:5])
                    layer.params[key] -= self.init_lr * layer.grads[key]
                    # print('after update: ', layer.params[key][0,:5])
                    # print('------------------')

class Adam(Optimizer):
    def __init__(self, init_lr, model, beta1=0.9, beta2=0.999, epsilon=1e-8):
        super().__init__(init_lr, model)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = []
        self.v = []
        self.t = 0

        for layer in self.model.layers:
            if layer.optimizable == True:
                m_dict = {}
                v_dict = {}
                for key in layer.params.keys():
                    m_dict[key] = np.zeros_like(layer.params[key])
                    v_dict[key] = np.zeros_like(layer.params[key])
                self.m.append(m_dict)
                self.v.append(v_dict)

    
    def step(self):
        self.t = self.t+1
        layer_idx = 0
        for layer in self.model.layers:
            if layer.optimizable == True:
                for key in layer.params.keys():
                    self.m[layer_idx][key] = self.m[layer_idx][key] * self.beta1 + layer.grads[key] * (1-self.beta1)
                    self.v[layer_idx][key] = self.v[layer_idx][key] * self.beta2 + (layer.grads[key] ** 2) * (1-self.beta2)

                    delta = self.m[layer_idx][key]/(1-self.beta1**self.t)/ (np.sqrt(self.v[layer_idx][key]/(1-self.beta2**self.t)) + self.epsilon)
                    layer.params[key] -= self.init_lr * delta
                layer_idx += 1


class MomentGD(Optimizer):
    def __init__(self, init_lr, model, mu):
        pass
    
    def step(self):
        pass