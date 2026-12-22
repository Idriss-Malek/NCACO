"""Find a MaxCut partition of an unweighted NetworkX graph."""
import networkx as nx
import torch

from ncaco.graph import Graph
from ncaco.nca import load
from ncaco.solve import solve


def maxcut(graph):
    """Return the cut size and both sets of original node labels."""
    if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError('Use a simple undirected graph without self-loops.')
    if any(data.get('weight', 1) != 1 for _, _, data in graph.edges(data=True)):
        raise ValueError('This example expects unit edge weights.')

    # Isolated nodes can go on either side without affecting the score.
    nodes = [v for v, degree in graph.degree if degree]
    if not nodes:
        return 0, set(), set(graph)
    index = {v: i for i, v in enumerate(nodes)}
    edges = torch.tensor([(index[u], index[v]) for u, v in graph.edges])
    instance = Graph(len(nodes), edges)

    model, _ = load('models/maxcut/small-BA/seed_123.pt', 'cpu')
    model.eval()
    # A short CPU rollout for the example, independent of the benchmark budgets.
    [(score, spins)] = solve(model, [instance], 'cpu', K=16, D=128,
                             n_anchors=min(32, len(nodes)))
    left = {nodes[i] for i in (spins > 0).nonzero().flatten().tolist()}
    right = set(graph) - left
    assert nx.cut_size(graph, left, right) == score
    return int(score), left, right


if __name__ == '__main__':
    graph = nx.grid_2d_graph(4, 4)
    score, left, right = maxcut(graph)
    print(f'Cut size: {score} / {graph.number_of_edges()}')
    print('Side A:', left)
    print('Side B:', right)
