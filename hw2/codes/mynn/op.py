from abc import abstractmethod
import numpy as np

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
        self.training = True

    @abstractmethod
    def forward():
        pass

    @abstractmethod
    def backward():
        pass
    
    def train(self):
        for layer in self.layers:
            if layer.optimizable == True:
                layer.training = True

    def eval(self):
        for layer in self.layers:
            if layer.optimizable == True:
                layer.training = False

class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.W = initialize_method(size=(in_dim, out_dim), scale = np.sqrt(2/in_dim))
        self.b = np.zeros((1, out_dim))
        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay
            
    
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        if self.training:
            self.input = X
        # print(self.W[0,0])
        # print(self.params['W'][0,0])
        # print()
        return X @ self.W + self.b
        # pass

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        self.grads['W'] = self.input.T @ grad
        self.grads['b'] = np.sum(grad, axis= 0 , keepdims= True)
        if self.weight_decay:
            self.grads['W'] += self.weight_decay_lambda * self.W
        self.input = None
        return grad @ self.W.T
        # pass
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class Conv2D(Layer):
    """
    The 2D convolutional layer. Try to implement it on your own.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        assert kernel_size % 2 == 1, "Only support odd kernel size for now."
        self.W = np.random.normal(size=(out_channels, in_channels, kernel_size, kernel_size), scale = np.sqrt(2/(in_channels*kernel_size*kernel_size)))
        # print('Conv2D weight shape: ', self.W[0,0])
        # exit(0)
        self.b = np.zeros((1, out_channels))
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size
        self.grads = {'W': None, 'b': None}
        self.input = None
        self.params = {'W': self.W, 'b': self.b}
        self.weight_decay = weight_decay  # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda  # control the intensity of weight decay

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        W : [out, in, k, k]
        no padding
        """
        if self.training:
            self.input = X
        pad_size = self.padding
        X_pad = np.pad(X,
            ((0, 0), (0, 0), (pad_size, pad_size), (pad_size, pad_size)),
            mode='constant', constant_values=0
        )

        # Extract patches from the input tensor
        batch_size, in_channels, height, width = X.shape
        out_channels, _, kernel_size, _ = self.W.shape
        out_height = (height + 2 * pad_size - kernel_size) // self.stride + 1
        out_width = (width + 2 * pad_size - kernel_size) // self.stride + 1

        # Create a sliding window view of the input
        strides = X_pad.strides
        X_patches = np.lib.stride_tricks.as_strided(
            X_pad,
            shape=(batch_size, in_channels, kernel_size, kernel_size, out_height, out_width),
            strides=(strides[0], strides[1], strides[2], strides[3], strides[2] * self.stride, strides[3] * self.stride),
            writeable=False
        )

        # Reshape patches for matrix multiplication
        X_patches = X_patches.transpose(0, 4, 5, 1, 2, 3).reshape(batch_size * out_height * out_width, -1)
        W_reshaped = self.W.reshape(out_channels, -1)

        # Perform convolution as a matrix multiplication
        output = X_patches @ W_reshaped.T + self.b
        output = output.reshape(batch_size, out_height, out_width, out_channels).transpose(0, 3, 1, 2)

        return output

    def backward(self, grads):
        """
        grads : [batch_size, out_channel, new_H, new_W]
        """
        self.grads['b'] = np.sum(np.sum(grads, axis=(2, 3), keepdims=False), axis=0, keepdims=True)
        batch_size, in_channels, height, width = self.input.shape
        out_channels, _, kernel_size, _ = self.W.shape
        out_height = (height + 2 * self.padding - kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - kernel_size) // self.stride + 1

        X_pad = np.pad(self.input,
            ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
            mode='constant', constant_values=0
        )
        # Reshape grads for matrix multiplication
        strides = X_pad.strides
        grads_reshaped = grads.transpose(0, 2, 3, 1).reshape(-1, out_channels)
        X_patches = np.lib.stride_tricks.as_strided(
            X_pad,
            shape=(batch_size, in_channels, kernel_size, kernel_size, out_height, out_width),
            strides=(strides[0], strides[1], strides[2], strides[3], strides[2] * self.stride, strides[3] * self.stride),
            writeable=False
        ).transpose(0, 4, 5, 1, 2, 3).reshape(-1, in_channels * kernel_size * kernel_size)
        grad_W = grads_reshaped.T @ X_patches
        self.grads['W'] = grad_W.reshape(self.W.shape)
        
        if self.weight_decay:
            self.grads['W'] += self.weight_decay_lambda * self.W

        W_reshaped = self.W.reshape(out_channels, -1)
        input_grad = grads_reshaped @ W_reshaped
        input_grad = input_grad.reshape(batch_size, out_height, out_width, in_channels * kernel_size * kernel_size).transpose(0, 3, 1, 2)
        input_grad_full = np.zeros((batch_size, in_channels, height + 2 * self.padding, width + 2 * self.padding))

        for i in range(out_height):
            for j in range(out_width):
                h_start = i * self.stride
                h_end = h_start + kernel_size
                w_start = j * self.stride
                w_end = w_start + kernel_size
                input_grad_full[:, :, h_start:h_end, w_start:w_end] += input_grad[:, :, i, j].reshape(batch_size, in_channels, kernel_size, kernel_size)
        
        del X_patches, grads_reshaped, grad_W, input_grad, W_reshaped
        
        if self.padding > 0:
            return input_grad_full[:, :, self.padding:-self.padding, self.padding:-self.padding]
        
        self.input = None
        return input_grad_full

    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class AvgPool2D(Layer):
    def __init__(self) -> None:
        super().__init__()
        self.input = None
        self.optimizable =False

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        """
        self.input = X
        output = np.average(X, axis=(2,3), keepdims=False)
        return output

    def backward(self, grads):
        """
        grads : [batch, channels]
        """
        batch_size, channels, H, W = self.input.shape
        return grads[:,:,np.newaxis,np.newaxis] / (H * W) * np.ones((H,W))

class MaxPool2D(Layer):
    def __init__(self, kernel_size=2, stride=2) -> None:
        super().__init__()
        self.input = None
        self.optimizable =False
        self.kernel_size = kernel_size
        self.stride = stride

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        """
        self.input = X
        batch_size, channels, height, width = X.shape
        out_height = (height - self.kernel_size) // self.stride + 1
        out_width = (width - self.kernel_size) // self.stride + 1

        output = np.zeros((batch_size, channels, out_height, out_width))
        for i in range(out_height):
            for j in range(out_width):
                h_start = i * self.stride
                h_end = h_start + self.kernel_size
                w_start = j * self.stride
                w_end = w_start + self.kernel_size
                output[:, :, i, j] = np.max(X[:, :, h_start:h_end, w_start:w_end], axis=(2, 3))

        return output
    
    def backward(self, grads):
        """
        grads : [batch, channels, new_H, new_W]
        """
        batch_size, channels, height, width = self.input.shape
        out_height = grads.shape[2]
        out_width = grads.shape[3]

        input_grad = np.zeros_like(self.input)
        for i in range(out_height):
            for j in range(out_width):
                h_start = i * self.stride
                h_end = h_start + self.kernel_size
                w_start = j * self.stride
                w_end = w_start + self.kernel_size

                patch = self.input[:, :, h_start:h_end, w_start:w_end]
                max_indices = np.argmax(patch.reshape(batch_size, channels, -1), axis=2)
                max_indices_2d = np.unravel_index(max_indices, (self.kernel_size, self.kernel_size))
                input_grad[:, :, h_start:h_end, w_start:w_end] += (grads[:, :, i, j][:, :, None, None] * (patch == patch.max(axis=(2, 3), keepdims=True)))

        return input_grad


class Flatten(Layer):
    def __init__(self) -> None:
        super().__init__()
        self.input_shape = None
        self.optimizable =False

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        self.input_shape = X.shape
        batch_size = X.shape[0]
        return X.reshape(batch_size, -1)

    def backward(self, grads):
        return grads.reshape(self.input_shape)

class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None

        self.optimizable =False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        output = np.where(X > 0, X, 0)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input > 0, grads, 0)
        return output

class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True
        self.prob = None
        self.grads = None
        # pass

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)
    
    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """

        self.labels = labels
        if self.has_softmax:
            self.prob = softmax(predicts)
        else:
            self.prob = predicts

        batch_size = predicts.shape[0]
        row_indices = np.arange(batch_size)

        prob = self.prob[row_indices,labels]
        prob = np.clip(prob, 1e-15, 1.0)
        loss = np.average(-np.log(prob))

        return loss
    
    def backward(self):
        # first compute the grads from the loss to the input
        # / ---- your codes here ----/
        batch_size = self.prob.shape[0]
        row_indices = np.arange(batch_size)

        self.grads = self.prob.copy()
        self.grads[row_indices,self.labels] -=1.0
        self.grads /= batch_size
        # Then send the grads to model for back propagation
        self.model.backward(self.grads)

    def cancel_soft_max(self):
        self.has_softmax = False
        return self
    
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass
       
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition