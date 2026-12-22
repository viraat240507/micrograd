import numpy as np
import math

class Value:
    def __init__(self, data, children=(), op="", label=""):
        self.data=data
        self.grad=0
        self.backward=lambda: None
        self.prev=set(children)
        self.op=op
        self.label=label

    def __repr__(self):
        return f"Value(data={self.data})"

    def __add__(self, other): # self + other
        other=other if isinstance(other, Value) else Value(data=other) # in case other is just a number and not a Value object
        
        out=Value(data=self.data+other.data, children=(self, other), op="+")

        def _backward():
            self.grad+=out.grad*1
            other.grad+=out.grad*1
        out.backward=_backward

        return out

    def __radd__(self, other): # reverse addition for cases like 2+a where a is Value object but 2 is just a number
        return self+other

    def __mul__(self, other): # self * other
        other=other if isinstance(other, Value) else Value(data=other) # in case other is just a number and not a Value object
        
        out=Value(data=self.data*other.data, children=(self, other), op="*")

        def _backward():
            self.grad+=other.data*out.grad
            other.grad+=self.data*out.grad
        out.backward=_backward

        return out

    def __rmul__(self, other): # reverse multiplication for cases like 2*a where a is Value object but 2 is just a number
        return self*other

    def __truediv__(self, other): # self / other
        return self * other**-1

    def __neg__(self): # -self
        if not self.label: new_label=""
        elif self.label.startswith("-"): new_label=self.label[1:]
        else: new_label="-"+self.label
        
        out=Value(data=-self.data, children=(self,), op="neg", label=new_label)

        def _backward():
            self.grad+=out.grad*-1
        out.backward=_backward
        
        return out

    def __sub__(self, other): # self - other
        return self.__add__(other=-other)

    def tanh(self): # tanh(self)
        x=self.data
        data=(np.exp(2*x)-1)/(np.exp(2*x)+1)
        
        out=Value(data=data, children=(self,), op="tanh")

        def _backward():
            self.grad+=out.grad*(1-out.data**2)
        out.backward=_backward

        return out

    def exp(self): # exp(self)
        x=self.data
        out=Value(data=math.exp(x), children=(self,), op="exp")

        def _backward():
            self.grad+=out.grad*out.data
        out.backward=_backward

        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)) # only supporting int/float powers for now
        out=Value(data=self.data**other, children=(self, ), op=f"**{other}")

        def _backward():
            self.grad+=out.grad*other*self.data**(other-1)
        out.backward=_backward

        return out

# DFS for Topological Sorting and Automatic Backpropagation
def auto_backprop(v):
    topo=[]; visited=set()
    
    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for child in v.prev:
                build_topo(v=child)
            topo.append(v)

    build_topo(v=v)
    for node in reversed(topo): node.backward()