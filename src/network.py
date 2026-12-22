import random
from engine import auto_backprop, Value

class Neuron:
    def __init__(self, n_in):
        self.w=[Value(random.uniform(-1,1)) for _ in range(n_in)]
        self.b=Value(random.uniform(-1,1))

    def __call__(self, x):
        z=sum((wi*xi for wi, xi in zip(self.w, x)), self.b)
        a=z.tanh()
        return a

    def parameters(self):
        return self.w+[self.b]

class Layer:
    def __init__(self, n_in, n_out):
        self.neurons=[Neuron(n_in) for _ in range(n_out)]

    def __call__(self, x):
        outs=[n(x) for n in self.neurons]
        return outs[0] if len(outs)==1 else outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]

class MLP:
    def __init__(self, n_in, n_outs):
        sizes=[n_in]+n_outs
        self.layers=[Layer(n_in=sizes[i], n_out=sizes[i+1]) for i in range(len(n_outs))]

    def __call__(self, x):
        for layer in self.layers:
            x=layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

def train(n:MLP, xs:list[list[float]], ys:list[float], lr=0.01):
    for epoch in range(20):
        
        # forward pass
        ypred=[n(x) for x in xs]
        loss=sum((yout-ygt)**2 for yout,ygt in zip(ys,ypred))
    
        # backward pass

        # ensure gradients of parameters are set to 0.0 and loss to 1.0
        for p in n.parameters(): p.grad=0.0
        loss.grad=1.0
        
        auto_backprop(loss)
    
        # update
        for p in n.parameters():
            p.data+=-lr*p.grad

        print(f"{epoch}: {loss.data}")