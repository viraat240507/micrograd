from graphviz import Digraph

# writing the DFS for the Digraph
def trace(root):
    nodes, edges=set(), set()
    def build(v):
        if v not in nodes:
            nodes.add(v)

            for child in v.prev:
                edges.add((child, v))
                build(child)
    build(root)
    return nodes, edges

# writing the function to convert the data structures of nodes and edges into a Graphviz graph
def draw_graph(root):

    G=Digraph(format='svg', graph_attr={'rankdir': 'LR'})
    # A. format='svg'
    # Specifies the output format.
    # SVG is a vector-based image format, which means it can be scaled without losing quality.

    # B. graph_attr={'rankdir': 'LR'}
    # This controls the graph's layout direction.
    # - LR = Left to Right
    # - TB = Top to Bottom
    # - BT = Bottom to Top
    # - RL = Right to Left

    nodes, edges=trace(root)

    # create a Graphviz Node for every Value object obtained via DFS
    for n in nodes:
        label=f"{n.label} | {{data: {n.data:.4f} | grad: {n.grad:.4f}}}"
        G.node(name=str(id(n)), label=label, shape='record')

        if n.op:
            # if this value is the result of some operation, create a separate Node for that operation
            G.node(name=str(id(n))+n.op, label=n.op)
            # connect this operation node to the node created above
            G.edge(str(id(n))+n.op, str(id(n)))

    for n1,n2 in edges:
        # connect n1 to the operation node of n2
        G.edge(str(id(n1)), str(id(n2))+n2.op)

    return G