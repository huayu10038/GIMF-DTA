import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, ReLU, Dropout, LSTM
from torch_geometric.utils import dropout_adj
from torch_geometric.nn import DenseGCNConv, GCNConv, TransformerConv, global_mean_pool as gep

vector_operations = {
    "cat": (lambda x, y: torch.cat((x, y), -1), lambda dim: 2 * dim),
    "add": (torch.add, lambda dim: dim),
    "sub": (torch.sub, lambda dim: dim),
    "mul": (torch.mul, lambda dim: dim),
    "combination1": (lambda x, y: torch.cat((x, y, torch.add(x, y)), -1), lambda dim: 3 * dim),
    "combination2": (lambda x, y: torch.cat((x, y, torch.sub(x, y)), -1), lambda dim: 3 * dim),
    "combination3": (lambda x, y: torch.cat((x, y, torch.mul(x, y)), -1), lambda dim: 3 * dim),
    "combination4": (lambda x, y: torch.cat((torch.add(x, y), torch.sub(x, y)), -1), lambda dim: 2 * dim),
    "combination5": (lambda x, y: torch.cat((torch.add(x, y), torch.mul(x, y)), -1), lambda dim: 2 * dim),
    "combination6": (lambda x, y: torch.cat((torch.sub(x, y), torch.mul(x, y)), -1), lambda dim: 2 * dim),
    "combination7": (
    lambda x, y: torch.cat((torch.add(x, y), torch.sub(x, y), torch.mul(x, y)), -1), lambda dim: 3 * dim),
    "combination8": (lambda x, y: torch.cat((x, y, torch.sub(x, y), torch.mul(x, y)), -1), lambda dim: 4 * dim),
    "combination9": (lambda x, y: torch.cat((x, y, torch.add(x, y), torch.mul(x, y)), -1), lambda dim: 4 * dim),
    "combination10": (lambda x, y: torch.cat((x, y, torch.add(x, y), torch.sub(x, y)), -1), lambda dim: 4 * dim),
    "combination11": (
    lambda x, y: torch.cat((x, y, torch.add(x, y), torch.sub(x, y), torch.mul(x, y)), -1), lambda dim: 5 * dim)
}


class LinearBlock(torch.nn.Module):
    def __init__(self, linear_layers_dim, dropout_rate=0, relu_layers_index=[], dropout_layers_index=[]):
        super(LinearBlock, self).__init__()

        self.layers = torch.nn.ModuleList()
        for i in range(len(linear_layers_dim) - 1):
            layer = Linear(linear_layers_dim[i], linear_layers_dim[i + 1])
            self.layers.append(layer)

        self.relu = ReLU()
        self.dropout = Dropout(dropout_rate)
        self.relu_layers_index = relu_layers_index
        self.dropout_layers_index = dropout_layers_index

    def forward(self, x):
        output = x
        embeddings = [x]
        for layer_index in range(len(self.layers)):
            output = self.layers[layer_index](output)
            if layer_index in self.relu_layers_index:
                output = self.relu(output)
            if layer_index in self.dropout_layers_index:
                output = self.dropout(output)
            embeddings.append(output)
        return embeddings


class ResLinearBlock(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, layers=8, dropout_rate=0.2):
        super(ResLinearBlock, self).__init__()

        self.layer1 = Linear(input_dim, hidden_dim)
        self.layer2 = Linear(hidden_dim, output_dim)
        self.layers = torch.nn.ModuleList()
        for i in range(layers):
            layer = Linear(hidden_dim, hidden_dim)
            self.layers.append(layer)

        self.relu = ReLU()
        self.dropout = Dropout(dropout_rate)
        self.relu_layers_index = [0, 1, 2, 3, 4, 5, 6, 7]
        self.dropout_layers_index = [0, 1, 2, 3, 4, 5, 6, 7]

    def forward(self, x):

        output = self.dropout(self.relu(self.layer1(x)))
        last_output = output
        for layer_index in range(len(self.layers)):
            if layer_index != 0 and layer_index % 2 == 0:
                output = output + last_output
            output = self.layers[layer_index](output)
            if layer_index in self.relu_layers_index:
                output = self.relu(output)
            if layer_index in self.dropout_layers_index:
                output = self.dropout(output)
            if layer_index != 0 and layer_index % 2 == 0:
                last_output = output

        output = self.dropout(self.layer2(output))

        return output


class GCNBlock(torch.nn.Module):
    def __init__(self, gcn_layers_dim, dropout_rate=0, relu_layers_index=[], dropout_layers_index=[],
                 supplement_mode=None): #[78,78,156,312]
        super(GCNBlock, self).__init__()

        self.conv_layers = torch.nn.ModuleList()
        for i in range(len(gcn_layers_dim) - 1):
            if supplement_mode is not None and i == 1:
                self.supplement_func, supplement_dim_func = vector_operations[supplement_mode]#
                conv_layer_input = supplement_dim_func(gcn_layers_dim[i])
            else:
                conv_layer_input = gcn_layers_dim[i]
            conv_layer = GCNConv(conv_layer_input, gcn_layers_dim[i + 1])
            self.conv_layers.append(conv_layer)

        self.relu = ReLU()
        self.dropout = Dropout(dropout_rate)
        self.relu_layers_index = relu_layers_index
        self.dropout_layers_index = dropout_layers_index

    def forward(self, x, edge_index, edge_weight, batch, supplement_x=None):
        output = x
        embeddings = [x]

        for conv_layer_index in range(len(self.conv_layers)):
            if supplement_x is not None and conv_layer_index == 1:
                output = self.supplement_func(output, supplement_x)

            output = self.conv_layers[conv_layer_index](output, edge_index, edge_weight)
            if conv_layer_index in self.relu_layers_index:
                output = self.relu(output)
            if conv_layer_index in self.dropout_layers_index:
                output = self.dropout(output)
            embeddings.append(gep(output, batch))
        return embeddings

    def forward_nodes(self, x, edge_index, edge_weight, batch, supplement_x=None):
        output = x
        for conv_layer_index in range(len(self.conv_layers)):
            if supplement_x is not None and conv_layer_index == 1:
                output = self.supplement_func(output, supplement_x)

            output = self.conv_layers[conv_layer_index](output, edge_index, edge_weight)
            if conv_layer_index in self.relu_layers_index:
                output = self.relu(output)
            if conv_layer_index in self.dropout_layers_index:
                output = self.dropout(output)
        return output


def fixed_token_pool(node_embedding, batch, num_tokens):
    graph_tokens = []
    num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
    for graph_id in range(num_graphs):
        nodes = node_embedding[batch == graph_id]
        tokens = node_embedding.new_zeros((num_tokens, node_embedding.shape[-1]))
        if nodes.shape[0] == 0:
            graph_tokens.append(tokens)
            continue
        if nodes.shape[0] <= num_tokens:
            tokens[:nodes.shape[0]] = nodes
            if nodes.shape[0] < num_tokens:
                tokens[nodes.shape[0]:] = nodes.mean(dim=0, keepdim=True)
        else:
            boundaries = torch.linspace(0, nodes.shape[0], steps=num_tokens + 1, device=nodes.device)
            boundaries = boundaries.round().long()
            for token_id in range(num_tokens):
                start = int(boundaries[token_id].item())
                end = int(boundaries[token_id + 1].item())
                if end <= start:
                    tokens[token_id] = nodes[min(start, nodes.shape[0] - 1)]
                else:
                    tokens[token_id] = nodes[start:end].mean(dim=0)
        graph_tokens.append(tokens)
    return torch.stack(graph_tokens, dim=0)


def fixed_geometry_token_pool(node_embedding, geometry_graph, num_tokens):
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")

    batch = geometry_graph.batch
    num_graphs = int(geometry_graph.batch.max().item()) + 1 if geometry_graph.batch.numel() > 0 else 0
    if num_graphs == 0:
        raise ValueError("Protein geometry batch is empty")

    graph_sizes = torch.bincount(batch, minlength=num_graphs)
    graph_starts = torch.cumsum(
        torch.cat((graph_sizes.new_zeros(1), graph_sizes[:-1])), dim=0
    )
    local_index = torch.arange(batch.shape[0], device=batch.device) - graph_starts[batch]
    local_token = torch.div(
        local_index * num_tokens,
        graph_sizes[batch].clamp(min=1),
        rounding_mode="floor"
    ).clamp(max=num_tokens - 1)
    flat_token = batch * num_tokens + local_token
    flat_size = num_graphs * num_tokens

    coordinate_mask = geometry_graph.coord_mask.bool()
    plddt = geometry_graph.plddt.clamp(min=0.0, max=1.0)
    valid_weight = coordinate_mask.float() * plddt.clamp(min=0.05)

    weight_sum = plddt.new_zeros(flat_size)
    weight_sum.index_add_(0, flat_token, valid_weight)
    valid_count = plddt.new_zeros(flat_size)
    valid_count.index_add_(0, flat_token, coordinate_mask.float())
    segment_count = plddt.new_zeros(flat_size)
    segment_count.index_add_(0, flat_token, torch.ones_like(plddt))

    token_sum = node_embedding.new_zeros((flat_size, node_embedding.shape[-1]))
    token_sum.index_add_(0, flat_token, node_embedding * valid_weight.unsqueeze(-1))
    feature_sum = geometry_graph.x.new_zeros((flat_size, geometry_graph.x.shape[-1]))
    feature_sum.index_add_(
        0, flat_token, geometry_graph.x * valid_weight.unsqueeze(-1)
    )
    position_sum = geometry_graph.pos.new_zeros((flat_size, 3))
    position_sum.index_add_(
        0, flat_token, geometry_graph.pos * valid_weight.unsqueeze(-1)
    )

    normalized_weight = weight_sum.unsqueeze(-1).clamp(min=1e-8)
    tokens = token_sum / normalized_weight
    geometry_features = feature_sum / normalized_weight
    token_positions = position_sum / normalized_weight
    token_mask = valid_count > 0
    token_confidence = plddt.new_zeros(flat_size, 1)
    token_confidence[:, 0] = weight_sum / segment_count.clamp(min=1.0)

    return (
        tokens.view(num_graphs, num_tokens, -1),
        geometry_features.view(num_graphs, num_tokens, -1),
        token_positions.view(num_graphs, num_tokens, 3),
        token_mask.view(num_graphs, num_tokens),
        token_confidence.view(num_graphs, num_tokens, 1),
    )


def graph_tokens_with_geometry(graph_conv, graph_batchs, geometry_batchs, geometry_projector,
                               num_graph_tokens, num_geometry_tokens):
    if geometry_batchs is None:
        raise ValueError("protein_geometry_batchs is required for GIMF-DTA-v2")
    if len(graph_batchs) != len(geometry_batchs):
        raise ValueError("Target graph and protein geometry batch counts do not match")

    regular_token_batchs = []
    geometry_token_batchs = []
    position_batchs = []
    mask_batchs = []
    confidence_batchs = []

    for graph, geometry_graph in zip(graph_batchs, geometry_batchs):
        if graph.num_nodes != geometry_graph.num_nodes:
            raise ValueError(
                "Target graph and protein geometry node counts do not match: "
                f"{graph.num_nodes} != {geometry_graph.num_nodes}"
            )
        if not torch.equal(graph.batch, geometry_graph.batch):
            raise ValueError("Target graph and protein geometry ordering do not match")

        node_embedding = graph_conv.forward_nodes(graph.x, graph.edge_index, None, graph.batch)
        regular_token_batchs.append(fixed_token_pool(node_embedding, graph.batch, num_graph_tokens))
        (geometry_tokens, geometry_features, geometry_positions,
         geometry_mask, geometry_confidence) = fixed_geometry_token_pool(
            node_embedding, geometry_graph, num_geometry_tokens
        )
        geometry_tokens = geometry_tokens + geometry_confidence * geometry_projector(geometry_features)
        geometry_token_batchs.append(geometry_tokens)
        position_batchs.append(geometry_positions)
        mask_batchs.append(geometry_mask)
        confidence_batchs.append(geometry_confidence)

    return (
        torch.cat(regular_token_batchs, dim=0),
        torch.cat(geometry_token_batchs, dim=0),
        torch.cat(position_batchs, dim=0),
        torch.cat(mask_batchs, dim=0),
        torch.cat(confidence_batchs, dim=0),
    )


class GCNModel(torch.nn.Module):
    def __init__(self, layers_dim, supplement_mode=None):
        super(GCNModel, self).__init__()

        self.num_layers = len(layers_dim) - 1 #3
        self.graph_conv = GCNBlock(layers_dim, relu_layers_index=range(self.num_layers),
                                   supplement_mode=supplement_mode)

    def forward(self, graph_batchs, supplement_x=None):

        if supplement_x is not None:
            supplement_i = 0

            for graph_batch in graph_batchs:
                graph_batch.__setitem__('supplement_x',
                                        supplement_x[supplement_i: supplement_i + graph_batch.num_graphs])
                supplement_i += graph_batch.num_graphs

            embedding_batchs = list(map(lambda graph: self.graph_conv(graph.x, graph.edge_index, None, graph.batch,
                                                                      supplement_x=graph.supplement_x[
                                                                          graph.batch.int().cpu().numpy()]),
                                        graph_batchs))
        else:
            embedding_batchs = list(
                map(lambda graph: self.graph_conv(graph.x, graph.edge_index, None, graph.batch), graph_batchs))

        embeddings = []
        for i in range(self.num_layers + 1):
            embeddings.append(torch.cat(list(map(lambda embedding_batch: embedding_batch[i], embedding_batchs)), 0))

        return embeddings

    def get_graph_tokens(self, graph_batchs, num_tokens=8):
        token_batchs = []
        for graph in graph_batchs:
            node_embedding = self.graph_conv.forward_nodes(graph.x, graph.edge_index, None, graph.batch)
            token_batchs.append(fixed_token_pool(node_embedding, graph.batch, num_tokens))
        return torch.cat(token_batchs, dim=0)

    def get_graph_tokens_with_geometry(self, graph_batchs, geometry_batchs, geometry_projector,
                                       num_graph_tokens=8, num_geometry_tokens=16):
        return graph_tokens_with_geometry(
            self.graph_conv, graph_batchs, geometry_batchs, geometry_projector,
            num_graph_tokens, num_geometry_tokens
        )


class GraphTransformerBlock(torch.nn.Module):
    def __init__(self, layers_dim, heads=4, dropout_rate=0.1,
                 relu_layers_index=[], dropout_layers_index=[], supplement_mode=None):
        super(GraphTransformerBlock, self).__init__()

        self.conv_layers = torch.nn.ModuleList()
        for i in range(len(layers_dim) - 1):
            if supplement_mode is not None and i == 1:
                self.supplement_func, supplement_dim_func = vector_operations[supplement_mode]
                conv_layer_input = supplement_dim_func(layers_dim[i])
            else:
                conv_layer_input = layers_dim[i]
            conv_layer = TransformerConv(conv_layer_input, layers_dim[i + 1],
                                         heads=heads, concat=False, dropout=dropout_rate)
            self.conv_layers.append(conv_layer)

        self.relu = ReLU()
        self.dropout = Dropout(dropout_rate)
        self.relu_layers_index = relu_layers_index
        self.dropout_layers_index = dropout_layers_index

    def forward(self, x, edge_index, edge_weight, batch, supplement_x=None):
        output = x
        embeddings = [x]

        for conv_layer_index in range(len(self.conv_layers)):
            if supplement_x is not None and conv_layer_index == 1:
                output = self.supplement_func(output, supplement_x)

            output = self.conv_layers[conv_layer_index](output, edge_index)
            if conv_layer_index in self.relu_layers_index:
                output = self.relu(output)
            if conv_layer_index in self.dropout_layers_index:
                output = self.dropout(output)
            embeddings.append(gep(output, batch))
        return embeddings

    def forward_nodes(self, x, edge_index, edge_weight, batch, supplement_x=None):
        output = x
        for conv_layer_index in range(len(self.conv_layers)):
            if supplement_x is not None and conv_layer_index == 1:
                output = self.supplement_func(output, supplement_x)

            output = self.conv_layers[conv_layer_index](output, edge_index)
            if conv_layer_index in self.relu_layers_index:
                output = self.relu(output)
            if conv_layer_index in self.dropout_layers_index:
                output = self.dropout(output)
        return output


class GraphTransformerModel(torch.nn.Module):
    def __init__(self, layers_dim, heads=4, dropout_rate=0.1, supplement_mode=None):
        super(GraphTransformerModel, self).__init__()

        self.num_layers = len(layers_dim) - 1
        self.graph_conv = GraphTransformerBlock(layers_dim, heads=heads, dropout_rate=dropout_rate,
                                                relu_layers_index=range(self.num_layers),
                                                dropout_layers_index=range(self.num_layers),
                                                supplement_mode=supplement_mode)

    def forward(self, graph_batchs, supplement_x=None):

        if supplement_x is not None:
            supplement_i = 0

            for graph_batch in graph_batchs:
                graph_batch.__setitem__('supplement_x',
                                        supplement_x[supplement_i: supplement_i + graph_batch.num_graphs])
                supplement_i += graph_batch.num_graphs

            embedding_batchs = list(map(lambda graph: self.graph_conv(graph.x, graph.edge_index, None, graph.batch,
                                                                      supplement_x=graph.supplement_x[
                                                                          graph.batch.int().cpu().numpy()]),
                                        graph_batchs))
        else:
            embedding_batchs = list(
                map(lambda graph: self.graph_conv(graph.x, graph.edge_index, None, graph.batch), graph_batchs))

        embeddings = []
        for i in range(self.num_layers + 1):
            embeddings.append(torch.cat(list(map(lambda embedding_batch: embedding_batch[i], embedding_batchs)), 0))

        return embeddings

    def get_graph_tokens(self, graph_batchs, num_tokens=8):
        token_batchs = []
        for graph in graph_batchs:
            node_embedding = self.graph_conv.forward_nodes(graph.x, graph.edge_index, None, graph.batch)
            token_batchs.append(fixed_token_pool(node_embedding, graph.batch, num_tokens))
        return torch.cat(token_batchs, dim=0)

    def get_graph_tokens_with_geometry(self, graph_batchs, geometry_batchs, geometry_projector,
                                       num_graph_tokens=8, num_geometry_tokens=16):
        return graph_tokens_with_geometry(
            self.graph_conv, graph_batchs, geometry_batchs, geometry_projector,
            num_graph_tokens, num_geometry_tokens
        )


class DenseGCNBlock(nn.Module):
    def __init__(self, gcn_layers_dim, dropout_rate=0., relu_layers_index=[], dropout_layers_index=[]):
        super(DenseGCNBlock, self).__init__()

        self.conv_layers = nn.ModuleList()
        for i in range(len(gcn_layers_dim) - 1):
            conv_layer = DenseGCNConv(gcn_layers_dim[i], gcn_layers_dim[i + 1])
            self.conv_layers.append(conv_layer)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.relu_layers_index = relu_layers_index
        self.dropout_layers_index = dropout_layers_index

    def forward(self, x, adj):
        output = x
        embeddings = []
        for conv_layer_index in range(len(self.conv_layers)):
            output = self.conv_layers[conv_layer_index](output, adj, add_loop=False)
            if conv_layer_index in self.relu_layers_index:
                output = self.relu(output)
            if conv_layer_index in self.dropout_layers_index:
                output = self.dropout(output)
            embeddings.append(torch.squeeze(output, dim=0))

        return embeddings


class DenseGCNModel(nn.Module):
    def __init__(self, layers_dim, edge_dropout_rate=0.):
        super(DenseGCNModel, self).__init__()

        self.edge_dropout_rate = edge_dropout_rate
        self.num_layers = len(layers_dim) - 1
        self.graph_conv = DenseGCNBlock(layers_dim, 0.1, relu_layers_index=list(range(self.num_layers)),
                                        dropout_layers_index=list(range(self.num_layers)))

    def forward(self, graph):
        xs, adj, num_d, num_t = graph.x, graph.adj, graph.num_drug, graph.num_target
        indexs = torch.where(adj != 0)
        edge_indexs = torch.cat((torch.unsqueeze(indexs[0], 0), torch.unsqueeze(indexs[1], 0)), 0)
        edge_indexs_dropout, edge_weights_dropout = dropout_adj(edge_index=edge_indexs, edge_attr=adj[indexs],
                                                                p=self.edge_dropout_rate, force_undirected=True,
                                                                num_nodes=num_d + num_t, training=self.training)
        adj_dropout = torch.zeros_like(adj)
        adj_dropout[edge_indexs_dropout[0], edge_indexs_dropout[1]] = edge_weights_dropout

        embeddings = self.graph_conv(xs, adj_dropout)

        return embeddings



class Contrast(nn.Module):
    def __init__(self, hidden_dim, output_dim, tau, lam):
        super(Contrast, self).__init__()

        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, output_dim))
        self.tau = tau
        self.lam = lam
        for model in self.proj:
            if isinstance(model, nn.Linear):
                nn.init.xavier_normal_(model.weight, gain=1.414)

    def set_params(self, tau=None, lam=None):
        if tau is not None:
            self.tau = tau
        if lam is not None:
            self.lam = lam

    def sim(self, z1, z2):
        z1_norm = torch.norm(z1, dim=-1, keepdim=True)
        z2_norm = torch.norm(z2, dim=-1, keepdim=True)
        dot_numerator = torch.mm(z1, z2.t())
        dot_denominator = torch.mm(z1_norm, z2_norm.t())
        sim_matrix = torch.exp(dot_numerator / dot_denominator / self.tau)

        return sim_matrix

    def forward(self, za, zb, pos):
        za_proj = self.proj(za)
        zb_proj = self.proj(zb)
        matrix_a2b = self.sim(za_proj, zb_proj)
        matrix_b2a = matrix_a2b.t()

        matrix_a2b = matrix_a2b / (torch.sum(matrix_a2b, dim=1).view(-1, 1) + 1e-8)
        lori_a = -torch.log(matrix_a2b.mul(pos.to_dense()).sum(dim=-1)).mean()

        matrix_b2a = matrix_b2a / (torch.sum(matrix_b2a, dim=1).view(-1, 1) + 1e-8)
        lori_b = -torch.log(matrix_b2a.mul(pos.to_dense()).sum(dim=-1)).mean()
        a=torch.cat((za_proj, zb_proj), 1)
        b=torch.cat((zb_proj, za_proj), 1)
        return self.lam * lori_a + (1 - self.lam) * lori_b, (torch.cat((za_proj, zb_proj), 1)+torch.cat(( zb_proj,za_proj), 1))/2


class MFCLDTA(torch.nn.Module):
    def __init__(self,tau,lam,ns_dims, mg_init_dim=78, pg_init_dim=54,  embedding_dim=128,dropout_rate=0.2,
                 use_graph_transformer=False, gt_heads=4, gt_dropout=0.1, graph_transformer_scope="both",
                 use_drug_3d=False, drug_3d_init_dim=81, drug_3d_fusion="mean", drug_3d_ssl_weight=0.05,
                 drug_3d_residual_weight=0.1, use_protein_geometry=False, protein_geometry_dim=6):
        super(MFCLDTA, self).__init__()

        self.drug_LSTMNet = nn.LSTM(input_size=384, hidden_size=128, num_layers=3, bidirectional=True, batch_first=True,
                                 dropout=0.2)
        self.target_LSTMNet = LSTM(input_size=768, hidden_size=128, num_layers=3, bidirectional=True, batch_first=True,
                                   dropout=0.2)


        drug_graph_dims = [mg_init_dim, mg_init_dim, mg_init_dim * 2, 256]
        drug_3d_graph_dims = [drug_3d_init_dim, drug_3d_init_dim, drug_3d_init_dim * 2, 256]
        target_graph_dims = [pg_init_dim, pg_init_dim, pg_init_dim * 2, 256]

        drug_output_dims = [drug_graph_dims[-1] , 1024, embedding_dim]
        target_output_dims = [target_graph_dims[-1] , 1024, embedding_dim]

        self.output_dim = embedding_dim

        use_drug_transformer = use_graph_transformer and graph_transformer_scope in ["drug", "both"]
        use_target_transformer = use_graph_transformer and graph_transformer_scope in ["target", "both"]

        if use_drug_transformer:
            self.drug_graph_conv = GraphTransformerModel(drug_graph_dims, heads=gt_heads, dropout_rate=gt_dropout)
        else:
            self.drug_graph_conv = GCNModel(drug_graph_dims)

        if use_target_transformer:
            self.target_graph_conv = GraphTransformerModel(target_graph_dims, heads=gt_heads, dropout_rate=gt_dropout)
        else:
            self.target_graph_conv = GCNModel(target_graph_dims)

        self.use_drug_3d = use_drug_3d
        self.drug_3d_fusion = drug_3d_fusion
        self.drug_3d_ssl_weight = drug_3d_ssl_weight
        self.drug_3d_residual_weight = drug_3d_residual_weight
        if self.use_drug_3d:
            self.drug_3d_graph_conv = GCNModel(drug_3d_graph_dims)
            self.drug_3d_gate = nn.Sequential(
                nn.Linear(drug_graph_dims[-1] * 2, drug_graph_dims[-1]),
                nn.ReLU(),
                nn.Linear(drug_graph_dims[-1], drug_graph_dims[-1]),
                nn.Sigmoid()
            )
            self.drug_3d_reliability = nn.Sequential(
                nn.Linear(drug_graph_dims[-1] * 3, drug_graph_dims[-1]),
                nn.ReLU(),
                nn.Linear(drug_graph_dims[-1], 1),
                nn.Sigmoid()
            )
            self.drug_3d_residual = nn.Linear(drug_graph_dims[-1], drug_graph_dims[-1])

        self.use_protein_geometry = use_protein_geometry
        if self.use_protein_geometry:
            self.protein_geometry_projector = nn.Sequential(
                nn.Linear(protein_geometry_dim, 64),
                nn.ReLU(),
                nn.Linear(64, target_graph_dims[-1])
            )

        self.drug_output_linear = LinearBlock(drug_output_dims, 0.2, relu_layers_index=[0], dropout_layers_index=[0, 1])
        self.target_output_linear = LinearBlock(target_output_dims, 0.2, relu_layers_index=[0],
                                                dropout_layers_index=[0, 1])
        self.embed_dim = 128
        self.n_filters = 32
        # drug sequence feature extractor-----------------------------------------------------------------------------------------------------
        self.embedding_xd = nn.Embedding(100, self.embed_dim)
        self.conv_smile1 = nn.Conv1d(in_channels=100, out_channels=2 * self.n_filters, kernel_size=3, padding=1)
        self.bn_conv_smile1 = nn.BatchNorm1d(2 * self.n_filters)
        self.conv_smile2 = nn.Conv1d(in_channels=2 * self.n_filters, out_channels=self.n_filters, kernel_size=3, padding=1)
        self.bn_conv_smile2 = nn.BatchNorm1d(self.n_filters)

        self.affinity_graph_conv = DenseGCNModel(ns_dims, dropout_rate)
        self.drug_contrast = Contrast(ns_dims[-1], embedding_dim, tau, lam)
        self.target_contrast = Contrast(ns_dims[-1], embedding_dim, tau, lam)

    def set_contrast_params(self, tau=None, lam=None):
        self.drug_contrast.set_params(tau=tau, lam=lam)
        self.target_contrast.set_params(tau=tau, lam=lam)

    def forward(self,  affinity_graph, drug_graph_batchs, target_graph_batchs, drug_pos, target_pos,
                drug_3d_graph_batchs=None, return_tokens=False, return_modalities=False, num_graph_tokens=8,
                protein_geometry_batchs=None, return_geometry=False, num_geometry_tokens=16):
        num_d = affinity_graph.num_drug
        affinity_graph_embedding = self.affinity_graph_conv(affinity_graph)[-1]

        a = affinity_graph_embedding[:num_d]
        b = drug_graph_batchs[0].seq_x

        drug_seq_embedding, (dhn, dcn) = self.drug_LSTMNet(drug_graph_batchs[0].seq_x)
        target_seq_embedding, (tdn, tcn) = self.target_LSTMNet(target_graph_batchs[0].seq_x)

        drug_graph_embedding = self.drug_graph_conv(drug_graph_batchs)[-1]
        drug_3d_aux_loss = None
        drug_3d_reliability = None
        if self.use_drug_3d:
            if drug_3d_graph_batchs is None:
                raise ValueError("drug_3d_graph_batchs is required when use_drug_3d=True")
            drug_3d_graph_embedding = self.drug_3d_graph_conv(drug_3d_graph_batchs)[-1]
            if self.drug_3d_fusion == "reliability":
                reliability_input = torch.cat(
                    (drug_graph_embedding, drug_3d_graph_embedding,
                     torch.abs(drug_graph_embedding - drug_3d_graph_embedding)),
                    dim=1
                )
                drug_3d_reliability = self.drug_3d_reliability(reliability_input)
                drug_3d_aux_loss, _ = self.drug_contrast(drug_graph_embedding, drug_3d_graph_embedding, drug_pos)
                drug_graph_embedding = drug_graph_embedding + self.drug_3d_residual_weight * drug_3d_reliability * self.drug_3d_residual(drug_3d_graph_embedding)
            elif self.drug_3d_fusion == "aux_cl":
                drug_3d_aux_loss, _ = self.drug_contrast(drug_graph_embedding, drug_3d_graph_embedding, drug_pos)
            elif self.drug_3d_fusion == "gated":
                drug_3d_gate = self.drug_3d_gate(torch.cat((drug_graph_embedding, drug_3d_graph_embedding), dim=1))
                drug_graph_embedding = drug_3d_gate * drug_graph_embedding + (1 - drug_3d_gate) * drug_3d_graph_embedding
            else:
                drug_graph_embedding = (drug_graph_embedding + drug_3d_graph_embedding) / 2
        target_graph_embedding = self.target_graph_conv(target_graph_batchs)[-1]

        dru_loss1, drug_graph_embedding1  = self.drug_contrast(affinity_graph_embedding[:num_d], drug_graph_embedding,
                                                      drug_pos)

        dru_loss2, drug_graph_embedding2 = self.drug_contrast(drug_seq_embedding,affinity_graph_embedding[:num_d],
                                                              drug_pos)
        dru_loss3, drug_graph_embedding3 = self.drug_contrast(drug_graph_embedding, drug_seq_embedding,
                                                              drug_pos)
        dru_loss=(dru_loss1+dru_loss2+dru_loss3)/3


        tar_loss1, target_graph_embedding1  = self.target_contrast(affinity_graph_embedding[num_d:], target_graph_embedding,
                                                          target_pos)
        tar_loss2, target_graph_embedding2 = self.target_contrast(target_seq_embedding,affinity_graph_embedding[num_d:],
                                                                target_pos)
        tar_loss3, target_graph_embedding3 = self.target_contrast(target_graph_embedding,target_seq_embedding,
                                                                  target_pos)

        tar_loss=(tar_loss1+tar_loss2+tar_loss3)/3

        ssl_loss =tar_loss+dru_loss
        if drug_3d_aux_loss is not None:
            drug_3d_ssl_weight = self.drug_3d_ssl_weight
            if drug_3d_reliability is not None:
                drug_3d_ssl_weight = drug_3d_ssl_weight * drug_3d_reliability.mean()
            ssl_loss = ssl_loss + drug_3d_ssl_weight * drug_3d_aux_loss
        drug_output_embedding1 = self.drug_output_linear(drug_graph_embedding1)[-1]
        drug_output_embedding2 = self.drug_output_linear(drug_graph_embedding2)[-1]
        drug_output_embedding3 = self.drug_output_linear(drug_graph_embedding3)[-1]

        target_output_embedding1 = self.target_output_linear(target_graph_embedding1)[-1]
        target_output_embedding2 = self.target_output_linear(target_graph_embedding2)[-1]
        target_output_embedding3 = self.target_output_linear(target_graph_embedding3)[-1]

        drug_output_embedding =  (drug_output_embedding1+drug_output_embedding2+drug_output_embedding3)/3
        target_output_embedding =(target_output_embedding1+target_output_embedding2+target_output_embedding3)/3
        if return_tokens:
            drug_tokens = self.drug_graph_conv.get_graph_tokens(drug_graph_batchs, num_tokens=num_graph_tokens)
            geometry_output = None
            if return_geometry:
                if not self.use_protein_geometry:
                    raise ValueError("return_geometry=True requires use_protein_geometry=True")
                geometry_output = self.target_graph_conv.get_graph_tokens_with_geometry(
                    target_graph_batchs,
                    protein_geometry_batchs,
                    self.protein_geometry_projector,
                    num_graph_tokens=num_graph_tokens,
                    num_geometry_tokens=num_geometry_tokens
                )
                (target_tokens, geometry_tokens, geometry_positions,
                 geometry_mask, geometry_confidence) = geometry_output
            else:
                target_tokens = self.target_graph_conv.get_graph_tokens(
                    target_graph_batchs, num_tokens=num_graph_tokens
                )
            if return_modalities:
                drug_modalities = (drug_output_embedding1, drug_output_embedding2, drug_output_embedding3)
                target_modalities = (target_output_embedding1, target_output_embedding2, target_output_embedding3)
                if geometry_output is not None:
                    return (
                        ssl_loss, drug_output_embedding, target_output_embedding,
                        drug_tokens, target_tokens, drug_modalities, target_modalities,
                        geometry_tokens, geometry_positions, geometry_mask, geometry_confidence
                    )
                return (ssl_loss, drug_output_embedding, target_output_embedding,
                        drug_tokens, target_tokens, drug_modalities, target_modalities)
            if geometry_output is not None:
                return (
                    ssl_loss, drug_output_embedding, target_output_embedding,
                    drug_tokens, target_tokens, geometry_tokens, geometry_positions,
                    geometry_mask, geometry_confidence
                )
            return ssl_loss, drug_output_embedding, target_output_embedding, drug_tokens, target_tokens
        return ssl_loss,drug_output_embedding, target_output_embedding


class MFCLDTA_cold(torch.nn.Module):
    def __init__(self, mg_init_dim=78, pg_init_dim=54, embedding_dim=128):
        super(MFCLDTA_cold, self).__init__()
        print('DAS')

        drug_graph_dims = [mg_init_dim, mg_init_dim, mg_init_dim * 2, mg_init_dim * 4]
        target_graph_dims = [pg_init_dim, pg_init_dim, pg_init_dim * 2, pg_init_dim * 4]

        drug_output_dims = [drug_graph_dims[-1] + 256, 1024, embedding_dim]
        target_output_dims = [target_graph_dims[-1] + 256, 1024, embedding_dim]

        self.output_dim = embedding_dim

        self.drug_graph_conv = GCNModel(drug_graph_dims)
        self.target_graph_conv = GCNModel(target_graph_dims)

        self.drug_seq_linear = ResLinearBlock(384, 256, 256, dropout_rate= 0.6)
        self.target_seq_linear = ResLinearBlock(768, 256, 256, dropout_rate= 0.6)

        self.drug_output_linear = LinearBlock(drug_output_dims, 0.2, relu_layers_index=[0], dropout_layers_index=[0, 1])
        self.target_output_linear = LinearBlock(target_output_dims, 0.2, relu_layers_index=[0],
                                                dropout_layers_index=[0, 1])

    def forward(self, drug_graph_batchs, target_graph_batchs):

        drug_seq_embedding = self.drug_seq_linear(drug_graph_batchs[0].seq_x)
        target_seq_embedding = self.target_seq_linear(target_graph_batchs[0].seq_x)

        drug_graph_embedding = self.drug_graph_conv(drug_graph_batchs)[-1]
        target_graph_embedding = self.target_graph_conv(target_graph_batchs)[-1]

        drug_embedding = torch.cat((drug_seq_embedding, drug_graph_embedding), 1)
        target_embedding = torch.cat((target_seq_embedding, target_graph_embedding), 1)

        drug_output_embedding = self.drug_output_linear(drug_embedding)[-1]
        target_output_embedding = self.target_output_linear(target_embedding)[-1]

        return drug_output_embedding, target_output_embedding


class MFCLDTA_cold_drug(torch.nn.Module):
    def __init__(self, mg_init_dim=78, pg_init_dim=54, embedding_dim=128):
        super(MFCLDTA_cold_drug, self).__init__()

        self.target_LSTMNet = LSTM(input_size=768, hidden_size=128, num_layers=3, bidirectional=True, batch_first=True,
                                   dropout=0.2)

        drug_graph_dims = [mg_init_dim, mg_init_dim, mg_init_dim * 2, mg_init_dim * 4]
        target_graph_dims = [pg_init_dim, pg_init_dim, pg_init_dim * 2, pg_init_dim * 4]

        drug_output_dims = [drug_graph_dims[-1] + 256, 1024, embedding_dim]
        target_output_dims = [target_graph_dims[-1] + 256, 1024, embedding_dim]

        self.output_dim = embedding_dim

        self.drug_graph_conv = GCNModel(drug_graph_dims)
        self.target_graph_conv = GCNModel(target_graph_dims)

        self.drug_seq_linear = ResLinearBlock(384, 256, 256, dropout_rate=0.5)

        self.drug_output_linear = LinearBlock(drug_output_dims, 0.2, relu_layers_index=[0], dropout_layers_index=[0, 1])
        self.target_output_linear = LinearBlock(target_output_dims, 0.2, relu_layers_index=[0],
                                                dropout_layers_index=[0, 1])

    def forward(self, drug_graph_batchs, target_graph_batchs):
        drug_seq_embedding = self.drug_seq_linear(drug_graph_batchs[0].seq_x)
        target_seq_embedding, (tdn, tcn) = self.target_LSTMNet(target_graph_batchs[0].seq_x)

        drug_graph_embedding = self.drug_graph_conv(drug_graph_batchs)[-1]
        target_graph_embedding = self.target_graph_conv(target_graph_batchs)[-1]

        # 融合策略
        drug_embedding = torch.cat((drug_seq_embedding, drug_graph_embedding), 1)
        target_embedding = torch.cat((target_seq_embedding, target_graph_embedding), 1)

        drug_output_embedding = self.drug_output_linear(drug_embedding)[-1]
        target_output_embedding = self.target_output_linear(target_embedding)[-1]

        return drug_output_embedding, target_output_embedding


class MFCLDTA_cold_target(torch.nn.Module):
    def __init__(self, mg_init_dim=78, pg_init_dim=54, embedding_dim=128):
        super(MFCLDTA_cold_target, self).__init__()
        print('DAS')

        self.drug_LSTMNet = LSTM(input_size=384, hidden_size=128, num_layers=3, bidirectional=True, batch_first=True,
                                 dropout=0.2)

        drug_graph_dims = [mg_init_dim, mg_init_dim, mg_init_dim * 2, mg_init_dim * 4]
        target_graph_dims = [pg_init_dim, pg_init_dim, pg_init_dim * 2, pg_init_dim * 4]

        drug_output_dims = [drug_graph_dims[-1] + 256, 1024, embedding_dim]
        target_output_dims = [target_graph_dims[-1] + 256, 1024, embedding_dim]

        self.output_dim = embedding_dim

        self.drug_graph_conv = GCNModel(drug_graph_dims)
        self.target_graph_conv = GCNModel(target_graph_dims)


        self.target_seq_linear = ResLinearBlock(768, 256, 256, dropout_rate=0.3)

        self.drug_output_linear = LinearBlock(drug_output_dims, 0.2, relu_layers_index=[0], dropout_layers_index=[0, 1])
        self.target_output_linear = LinearBlock(target_output_dims, 0.2, relu_layers_index=[0],
                                                dropout_layers_index=[0, 1])

    def forward(self, drug_graph_batchs, target_graph_batchs):

        drug_seq_embedding, (dhn, dcn) = self.drug_LSTMNet(drug_graph_batchs[0].seq_x)
        target_seq_embedding = self.target_seq_linear(target_graph_batchs[0].seq_x)

        drug_graph_embedding = self.drug_graph_conv(drug_graph_batchs)[-1]
        target_graph_embedding = self.target_graph_conv(target_graph_batchs)[-1]


        drug_embedding = torch.cat((drug_seq_embedding, drug_graph_embedding), 1)
        target_embedding = torch.cat((target_seq_embedding, target_graph_embedding), 1)

        drug_output_embedding = self.drug_output_linear(drug_embedding)[-1]
        target_output_embedding = self.target_output_linear(target_embedding)[-1]

        return drug_output_embedding, target_output_embedding


class Predictor(torch.nn.Module):
    def __init__(self, embedding_dim=128, output_dim=1, prediction_mode="cat"):
        super(Predictor, self).__init__()
        print('Predictor Loaded')

        self.prediction_func, prediction_dim_func = vector_operations[prediction_mode]
        mlp_layers_dim = [prediction_dim_func(embedding_dim), 1024, 512, output_dim]

        self.mlp = LinearBlock(mlp_layers_dim, 0.1, relu_layers_index=[0, 1], dropout_layers_index=[0, 1])

    def forward(self, data, drug_embedding, target_embedding):
        drug_id, target_id, y = data.drug_id, data.target_id, data.y

        drug_feature = drug_embedding[drug_id.int().cpu().numpy()]
        target_feature = target_embedding[target_id.int().cpu().numpy()]

        concat_feature = self.prediction_func(drug_feature, target_feature)

        mlp_embeddings = self.mlp(concat_feature)
        link_embeddings = mlp_embeddings[-2]
        out = mlp_embeddings[-1]

        return out, link_embeddings


class PairAwarePredictor(torch.nn.Module):
    def __init__(self, embedding_dim=128, output_dim=1):
        super(PairAwarePredictor, self).__init__()
        print('PairAwarePredictor Loaded')

        self.pair_gate = nn.Sequential(
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )
        self.bilinear = nn.Bilinear(embedding_dim, embedding_dim, embedding_dim)
        mlp_layers_dim = [embedding_dim * 6, 1024, 512, output_dim]
        self.mlp = LinearBlock(mlp_layers_dim, 0.1, relu_layers_index=[0, 1], dropout_layers_index=[0, 1])

    def forward(self, data, drug_embedding, target_embedding):
        drug_id, target_id, y = data.drug_id, data.target_id, data.y

        drug_feature = drug_embedding[drug_id.int().cpu().numpy()]
        target_feature = target_embedding[target_id.int().cpu().numpy()]

        mul_feature = drug_feature * target_feature
        diff_feature = torch.abs(drug_feature - target_feature)
        base_pair_feature = torch.cat((drug_feature, target_feature, mul_feature, diff_feature), dim=1)
        pair_gate = self.pair_gate(base_pair_feature)
        gated_pair_feature = pair_gate * drug_feature + (1 - pair_gate) * target_feature
        bilinear_feature = self.bilinear(drug_feature, target_feature)

        pair_feature = torch.cat(
            (drug_feature, target_feature, mul_feature, diff_feature, gated_pair_feature, bilinear_feature),
            dim=1
        )
        mlp_embeddings = self.mlp(pair_feature)
        link_embeddings = mlp_embeddings[-2]
        out = mlp_embeddings[-1]

        return out, link_embeddings


class CrossAttentionPredictor(torch.nn.Module):
    def __init__(self, embedding_dim=128, token_dim=256, output_dim=1, attn_heads=4, dropout_rate=0.1):
        super(CrossAttentionPredictor, self).__init__()
        print('CrossAttentionPredictor Loaded')
        self.requires_tokens = True

        self.drug_token_proj = nn.Linear(token_dim, embedding_dim)
        self.target_token_proj = nn.Linear(token_dim, embedding_dim)
        self.drug_to_target_attn = nn.MultiheadAttention(embedding_dim, attn_heads, dropout=dropout_rate,
                                                         batch_first=True)
        self.target_to_drug_attn = nn.MultiheadAttention(embedding_dim, attn_heads, dropout=dropout_rate,
                                                         batch_first=True)
        self.drug_attn_gate = nn.Sequential(
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )
        self.target_attn_gate = nn.Sequential(
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )
        mlp_layers_dim = [embedding_dim * 8 + 2, 1024, 512, output_dim]
        self.mlp = LinearBlock(mlp_layers_dim, 0.1, relu_layers_index=[0, 1], dropout_layers_index=[0, 1])

    def _gated_update(self, source_tokens, attended_tokens, gate_layer):
        gate_input = torch.cat(
            (source_tokens, attended_tokens, source_tokens * attended_tokens,
             torch.abs(source_tokens - attended_tokens)),
            dim=-1
        )
        gate = gate_layer(gate_input)
        return source_tokens + gate * attended_tokens

    def forward(self, data, drug_embedding, target_embedding, drug_tokens=None, target_tokens=None):
        if drug_tokens is None or target_tokens is None:
            raise ValueError("CrossAttentionPredictor requires drug_tokens and target_tokens")

        drug_id, target_id, y = data.drug_id, data.target_id, data.y
        drug_index = drug_id.int().cpu().numpy()
        target_index = target_id.int().cpu().numpy()

        drug_feature = drug_embedding[drug_index]
        target_feature = target_embedding[target_index]
        drug_token_feature = self.drug_token_proj(drug_tokens[drug_index])
        target_token_feature = self.target_token_proj(target_tokens[target_index])

        drug_attended, _ = self.drug_to_target_attn(drug_token_feature, target_token_feature, target_token_feature)
        target_attended, _ = self.target_to_drug_attn(target_token_feature, drug_token_feature, drug_token_feature)
        drug_token_feature = self._gated_update(drug_token_feature, drug_attended, self.drug_attn_gate)
        target_token_feature = self._gated_update(target_token_feature, target_attended, self.target_attn_gate)

        drug_context_mean = drug_token_feature.mean(dim=1)
        target_context_mean = target_token_feature.mean(dim=1)
        interaction_matrix = torch.matmul(drug_token_feature, target_token_feature.transpose(1, 2))
        interaction_mean = interaction_matrix.mean(dim=(1, 2), keepdim=False).unsqueeze(1)
        interaction_max = interaction_matrix.amax(dim=(1, 2), keepdim=False).unsqueeze(1)

        pair_feature = torch.cat(
            (
                drug_feature,
                target_feature,
                drug_feature * target_feature,
                torch.abs(drug_feature - target_feature),
                drug_context_mean,
                target_context_mean,
                drug_context_mean * target_context_mean,
                torch.abs(drug_context_mean - target_context_mean),
                interaction_mean,
                interaction_max,
            ),
            dim=1
        )
        mlp_embeddings = self.mlp(pair_feature)
        link_embeddings = mlp_embeddings[-2]
        out = mlp_embeddings[-1]

        return out, link_embeddings


class GIMFPredictor(torch.nn.Module):
    def __init__(self, embedding_dim=128, token_dim=256, output_dim=1, attn_heads=4,
                 dropout_rate=0.1, announce=True):
        super(GIMFPredictor, self).__init__()
        if announce:
            print('GIMFPredictor Loaded')
        self.requires_tokens = True
        self.requires_modalities = True

        self.drug_token_proj = nn.Linear(token_dim, embedding_dim)
        self.target_token_proj = nn.Linear(token_dim, embedding_dim)
        self.drug_to_target_attn = nn.MultiheadAttention(embedding_dim, attn_heads, dropout=dropout_rate,
                                                         batch_first=True)
        self.target_to_drug_attn = nn.MultiheadAttention(embedding_dim, attn_heads, dropout=dropout_rate,
                                                         batch_first=True)
        self.drug_attn_gate = nn.Sequential(
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )
        self.target_attn_gate = nn.Sequential(
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )
        fusion_context_dim = embedding_dim * 4 + 2
        self.drug_scale_gate = nn.Sequential(
            nn.Linear(fusion_context_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embedding_dim, 3)
        )
        self.target_scale_gate = nn.Sequential(
            nn.Linear(fusion_context_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embedding_dim, 3)
        )
        self.drug_residual_gate = nn.Sequential(
            nn.Linear(fusion_context_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )
        self.target_residual_gate = nn.Sequential(
            nn.Linear(fusion_context_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )
        mlp_layers_dim = [embedding_dim * 8 + 2, 1024, 512, output_dim]
        self.mlp = LinearBlock(mlp_layers_dim, 0.1, relu_layers_index=[0, 1], dropout_layers_index=[0, 1])

    def _gated_update(self, source_tokens, attended_tokens, gate_layer):
        gate_input = torch.cat(
            (source_tokens, attended_tokens, source_tokens * attended_tokens,
             torch.abs(source_tokens - attended_tokens)),
            dim=-1
        )
        gate = gate_layer(gate_input)
        return source_tokens + gate * attended_tokens

    def _select_modalities(self, modalities, index):
        return [modality[index] for modality in modalities]

    def _fuse_modalities(self, modalities, scale_logits):
        weights = torch.softmax(scale_logits, dim=1)
        stacked = torch.stack(modalities, dim=1)
        return (weights.unsqueeze(-1) * stacked).sum(dim=1), weights

    def forward(self, data, drug_embedding, target_embedding, drug_tokens=None, target_tokens=None,
                drug_modalities=None, target_modalities=None):
        if drug_tokens is None or target_tokens is None:
            raise ValueError("GIMFPredictor requires drug_tokens and target_tokens")
        if drug_modalities is None or target_modalities is None:
            raise ValueError("GIMFPredictor requires drug_modalities and target_modalities")

        drug_id, target_id, y = data.drug_id, data.target_id, data.y
        drug_index = drug_id.int().cpu().numpy()
        target_index = target_id.int().cpu().numpy()

        drug_base = drug_embedding[drug_index]
        target_base = target_embedding[target_index]
        drug_mods = self._select_modalities(drug_modalities, drug_index)
        target_mods = self._select_modalities(target_modalities, target_index)

        drug_token_feature = self.drug_token_proj(drug_tokens[drug_index])
        target_token_feature = self.target_token_proj(target_tokens[target_index])
        drug_attended, _ = self.drug_to_target_attn(drug_token_feature, target_token_feature, target_token_feature)
        target_attended, _ = self.target_to_drug_attn(target_token_feature, drug_token_feature, drug_token_feature)
        drug_token_feature = self._gated_update(drug_token_feature, drug_attended, self.drug_attn_gate)
        target_token_feature = self._gated_update(target_token_feature, target_attended, self.target_attn_gate)

        drug_context = drug_token_feature.mean(dim=1)
        target_context = target_token_feature.mean(dim=1)
        interaction_matrix = torch.matmul(drug_token_feature, target_token_feature.transpose(1, 2))
        interaction_mean = interaction_matrix.mean(dim=(1, 2), keepdim=False).unsqueeze(1)
        interaction_max = interaction_matrix.amax(dim=(1, 2), keepdim=False).unsqueeze(1)

        fusion_context = torch.cat(
            (drug_context, target_context, drug_context * target_context,
             torch.abs(drug_context - target_context), interaction_mean, interaction_max),
            dim=1
        )
        drug_fused, drug_weights = self._fuse_modalities(drug_mods, self.drug_scale_gate(fusion_context))
        target_fused, target_weights = self._fuse_modalities(target_mods, self.target_scale_gate(fusion_context))

        drug_feature = drug_base + self.drug_residual_gate(fusion_context) * drug_fused
        target_feature = target_base + self.target_residual_gate(fusion_context) * target_fused

        pair_feature = torch.cat(
            (
                drug_feature,
                target_feature,
                drug_feature * target_feature,
                torch.abs(drug_feature - target_feature),
                drug_context,
                target_context,
                drug_context * target_context,
                torch.abs(drug_context - target_context),
                interaction_mean,
                interaction_max,
            ),
            dim=1
        )
        mlp_embeddings = self.mlp(pair_feature)
        link_embeddings = mlp_embeddings[-2]
        out = mlp_embeddings[-1]

        return out, link_embeddings


class GIMFv2Predictor(GIMFPredictor):
    def __init__(self, embedding_dim=128, token_dim=256, output_dim=1, attn_heads=4,
                 dropout_rate=0.1, pocket_tokens=8, num_rbf=8, max_distance=24.0,
                 soft_pocket=False, selection_temperature=0.5,
                 max_geometry_ratio=None, announce=True):
        super(GIMFv2Predictor, self).__init__(
            embedding_dim=embedding_dim,
            token_dim=token_dim,
            output_dim=output_dim,
            attn_heads=attn_heads,
            dropout_rate=dropout_rate,
            announce=False
        )
        if announce:
            print('GIMFv2Predictor Loaded')
        self.requires_geometry = True
        self.pocket_tokens = pocket_tokens
        self.embedding_dim = embedding_dim
        self.soft_pocket = soft_pocket
        self.selection_temperature = selection_temperature
        self.max_geometry_ratio = max_geometry_ratio

        self.geometry_token_proj = nn.Linear(token_dim, embedding_dim)
        self.geometry_query = nn.Linear(embedding_dim, embedding_dim)
        self.geometry_key = nn.Linear(embedding_dim, embedding_dim)
        self.geometry_value = nn.Linear(embedding_dim, embedding_dim)
        self.distance_bias = nn.Sequential(
            nn.Linear(num_rbf, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        self.geometry_norm = nn.LayerNorm(embedding_dim)
        self.geometry_dropout = nn.Dropout(dropout_rate)
        self.drug_to_pocket_attn = nn.MultiheadAttention(
            embedding_dim, attn_heads, dropout=dropout_rate, batch_first=True
        )
        self.pocket_to_drug_attn = nn.MultiheadAttention(
            embedding_dim, attn_heads, dropout=dropout_rate, batch_first=True
        )
        self.pocket_attn_gate = nn.Sequential(
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )
        self.geometry_gate = nn.Sequential(
            nn.Linear(embedding_dim * 4 + 1, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )
        self.drug_geometry_residual = nn.Linear(embedding_dim, embedding_dim)
        self.target_geometry_residual = nn.Linear(embedding_dim, embedding_dim)
        nn.init.normal_(self.drug_geometry_residual.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.drug_geometry_residual.bias)
        nn.init.normal_(self.target_geometry_residual.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.target_geometry_residual.bias)
        self.register_buffer("rbf_centers", torch.linspace(0.0, max_distance, num_rbf))
        self.rbf_width = max_distance / max(num_rbf - 1, 1)
        self.last_pocket_indices = None
        self.last_pocket_weights = None
        self.last_pocket_positions = None
        self.last_pocket_mask = None
        self.last_pocket_confidence = None
        self.last_geometry_gate = None
        self.last_geometry_reliability = None
        self.last_geometry_update_ratio = None
        self.last_selection_entropy = None
        self.last_selection_entropy_loss = None

    def _select_pocket(self, drug_tokens, geometry_tokens, geometry_positions,
                       geometry_mask, geometry_confidence):
        drug_query = nn.functional.normalize(drug_tokens.mean(dim=1), dim=-1)
        geometry_key = nn.functional.normalize(geometry_tokens, dim=-1)
        selection_score = torch.einsum("bd,bgd->bg", drug_query, geometry_key)
        selection_score = selection_score + 0.2 * torch.log(
            geometry_confidence.squeeze(-1).clamp(min=1e-4)
        )

        valid_mask = geometry_mask.bool()
        empty_rows = ~valid_mask.any(dim=1)
        if empty_rows.any():
            valid_mask = valid_mask.clone()
            valid_mask[empty_rows, 0] = True
        selection_score = selection_score.masked_fill(~valid_mask, -1e4)

        num_selected = min(self.pocket_tokens, geometry_tokens.shape[1])
        pocket_indices = selection_score.topk(num_selected, dim=1).indices
        if self.soft_pocket:
            selection_weight = torch.softmax(
                selection_score / max(self.selection_temperature, 1e-6), dim=1
            )
            selection_weight = selection_weight * valid_mask.float()
            selection_weight = selection_weight / selection_weight.sum(
                dim=1, keepdim=True
            ).clamp(min=1e-8)
            return (
                geometry_tokens,
                geometry_positions,
                valid_mask,
                geometry_confidence,
                selection_weight.unsqueeze(-1),
                pocket_indices,
            )

        feature_index = pocket_indices.unsqueeze(-1).expand(-1, -1, geometry_tokens.shape[-1])
        position_index = pocket_indices.unsqueeze(-1).expand(-1, -1, 3)
        scalar_index = pocket_indices.unsqueeze(-1)

        pocket_tokens = torch.gather(geometry_tokens, 1, feature_index)
        pocket_positions = torch.gather(geometry_positions, 1, position_index)
        pocket_mask = torch.gather(valid_mask, 1, pocket_indices)
        pocket_confidence = torch.gather(geometry_confidence, 1, scalar_index)
        selection_weight = pocket_confidence.new_ones(pocket_confidence.shape)
        return (
            pocket_tokens, pocket_positions, pocket_mask, pocket_confidence,
            selection_weight, pocket_indices
        )

    def _limit_geometry_update(self, update, base):
        if self.max_geometry_ratio is None:
            return update
        update_norm = update.norm(dim=1, keepdim=True).clamp(min=1e-8)
        base_norm = base.norm(dim=1, keepdim=True).clamp(min=1e-8)
        maximum_norm = self.max_geometry_ratio * base_norm
        bounded_norm = maximum_norm * torch.tanh(update_norm / maximum_norm.clamp(min=1e-8))
        return update * (bounded_norm / update_norm)

    def _geometry_message_passing(self, pocket_tokens, pocket_positions, pocket_mask):
        pair_distance = torch.cdist(pocket_positions, pocket_positions)
        rbf = torch.exp(
            -((pair_distance.unsqueeze(-1) - self.rbf_centers) / max(self.rbf_width, 1e-6)) ** 2
        )
        query = self.geometry_query(pocket_tokens)
        key = self.geometry_key(pocket_tokens)
        semantic_score = torch.matmul(query, key.transpose(1, 2)) / (self.embedding_dim ** 0.5)
        attention_score = semantic_score + self.distance_bias(rbf).squeeze(-1)

        pair_mask = pocket_mask.unsqueeze(1) & pocket_mask.unsqueeze(2)
        attention_score = attention_score.masked_fill(~pair_mask, -1e4)
        attention_weight = torch.softmax(attention_score, dim=-1)
        attention_weight = attention_weight * pair_mask.float()
        attention_weight = attention_weight / attention_weight.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        message = torch.matmul(attention_weight, self.geometry_value(pocket_tokens))
        return self.geometry_norm(pocket_tokens + self.geometry_dropout(message))

    def forward(self, data, drug_embedding, target_embedding, drug_tokens=None, target_tokens=None,
                drug_modalities=None, target_modalities=None, geometry_tokens=None,
                geometry_positions=None, geometry_mask=None, geometry_confidence=None):
        if drug_tokens is None or target_tokens is None:
            raise ValueError("GIMFv2Predictor requires drug_tokens and target_tokens")
        if drug_modalities is None or target_modalities is None:
            raise ValueError("GIMFv2Predictor requires drug_modalities and target_modalities")
        if any(value is None for value in (
            geometry_tokens, geometry_positions, geometry_mask, geometry_confidence
        )):
            raise ValueError("GIMFv2Predictor requires protein geometry tokens")

        drug_index = data.drug_id.long().view(-1).to(drug_embedding.device)
        target_index = data.target_id.long().view(-1).to(target_embedding.device)

        drug_base = drug_embedding[drug_index]
        target_base = target_embedding[target_index]
        drug_mods = self._select_modalities(drug_modalities, drug_index)
        target_mods = self._select_modalities(target_modalities, target_index)

        drug_token_feature = self.drug_token_proj(drug_tokens[drug_index])
        target_token_feature = self.target_token_proj(target_tokens[target_index])
        drug_attended, _ = self.drug_to_target_attn(
            drug_token_feature, target_token_feature, target_token_feature
        )
        target_attended, _ = self.target_to_drug_attn(
            target_token_feature, drug_token_feature, drug_token_feature
        )
        drug_token_feature = self._gated_update(
            drug_token_feature, drug_attended, self.drug_attn_gate
        )
        target_token_feature = self._gated_update(
            target_token_feature, target_attended, self.target_attn_gate
        )

        pair_geometry_tokens = self.geometry_token_proj(geometry_tokens[target_index])
        pair_geometry_positions = geometry_positions[target_index]
        pair_geometry_mask = geometry_mask[target_index]
        pair_geometry_confidence = geometry_confidence[target_index]
        # The attention implementation needs one finite key even in an empty row.
        # Never count that numerical sentinel as an observed region.
        available = pair_geometry_mask.any(dim=1)
        (pocket_feature, pocket_positions, pocket_mask, pocket_confidence,
         pocket_selection_weight, pocket_indices) = self._select_pocket(
            drug_token_feature,
            pair_geometry_tokens,
            pair_geometry_positions,
            pair_geometry_mask,
            pair_geometry_confidence
        )
        pocket_feature = self._geometry_message_passing(
            pocket_feature, pocket_positions, pocket_mask
        )

        attention_pocket_feature = pocket_feature
        if self.soft_pocket:
            valid_region_count = pocket_mask.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1)
            attention_scale = (pocket_selection_weight * valid_region_count).clamp(max=4.0)
            attention_pocket_feature = pocket_feature * attention_scale

        drug_local, _ = self.drug_to_pocket_attn(
            drug_token_feature,
            attention_pocket_feature,
            attention_pocket_feature,
            key_padding_mask=~pocket_mask
        )
        pocket_local, _ = self.pocket_to_drug_attn(
            attention_pocket_feature, drug_token_feature, drug_token_feature
        )
        pocket_feature = self._gated_update(
            pocket_feature, pocket_local, self.pocket_attn_gate
        )

        pocket_mask = pocket_mask & available[:, None]
        pocket_selection_weight = pocket_selection_weight * available[:, None, None]
        pocket_indices = pocket_indices.masked_fill(~available[:, None], -1)
        drug_context = drug_token_feature.mean(dim=1)
        target_context = target_token_feature.mean(dim=1)
        valid_selection_weight = pocket_selection_weight * pocket_mask.unsqueeze(-1).float()
        pocket_weight = pocket_confidence * valid_selection_weight
        pocket_context = (pocket_weight * pocket_feature).sum(dim=1)
        pocket_context = pocket_context / pocket_weight.sum(dim=1).clamp(min=1e-8)
        pocket_context = pocket_context + drug_local.mean(dim=1)
        geometry_reliability = pocket_weight.sum(dim=1) / valid_selection_weight.sum(
            dim=1
        ).clamp(min=1e-8)

        geometry_gate_input = torch.cat(
            (
                drug_context,
                target_context,
                pocket_context,
                torch.abs(drug_context - pocket_context),
                geometry_reliability,
            ),
            dim=1
        )
        geometry_gate = self.geometry_gate(geometry_gate_input) * geometry_reliability
        drug_geometry_update = geometry_gate * self.drug_geometry_residual(pocket_context)
        target_geometry_update = geometry_gate * self.target_geometry_residual(pocket_context)
        drug_geometry_update = self._limit_geometry_update(drug_geometry_update, drug_base)
        target_geometry_update = self._limit_geometry_update(target_geometry_update, target_base)
        drug_context = drug_context + drug_geometry_update
        target_context = target_context + target_geometry_update

        interaction_matrix = torch.matmul(
            drug_token_feature, target_token_feature.transpose(1, 2)
        )
        interaction_mean = interaction_matrix.mean(dim=(1, 2)).unsqueeze(1)
        interaction_max = interaction_matrix.amax(dim=(1, 2)).unsqueeze(1)
        fusion_context = torch.cat(
            (
                drug_context,
                target_context,
                drug_context * target_context,
                torch.abs(drug_context - target_context),
                interaction_mean,
                interaction_max,
            ),
            dim=1
        )
        drug_fused, _ = self._fuse_modalities(
            drug_mods, self.drug_scale_gate(fusion_context)
        )
        target_fused, _ = self._fuse_modalities(
            target_mods, self.target_scale_gate(fusion_context)
        )

        drug_feature = drug_base + self.drug_residual_gate(fusion_context) * drug_fused
        target_feature = target_base + self.target_residual_gate(fusion_context) * target_fused
        drug_feature = drug_feature + drug_geometry_update
        target_feature = target_feature + target_geometry_update

        pair_feature = torch.cat(
            (
                drug_feature,
                target_feature,
                drug_feature * target_feature,
                torch.abs(drug_feature - target_feature),
                drug_context,
                target_context,
                drug_context * target_context,
                torch.abs(drug_context - target_context),
                interaction_mean,
                interaction_max,
            ),
            dim=1
        )
        mlp_embeddings = self.mlp(pair_feature)
        link_embeddings = mlp_embeddings[-2]
        out = mlp_embeddings[-1]

        self.last_pocket_indices = pocket_indices.detach()
        self.last_pocket_weights = pocket_selection_weight.squeeze(-1).detach()
        self.last_pocket_positions = pocket_positions.detach()
        self.last_pocket_mask = pocket_mask.detach()
        self.last_pocket_confidence = pocket_confidence.squeeze(-1).detach()
        self.last_geometry_gate = geometry_gate.detach()
        self.last_geometry_reliability = geometry_reliability.detach()
        normalized_selection = valid_selection_weight / valid_selection_weight.sum(
            dim=1, keepdim=True
        ).clamp(min=1e-8)
        selection_entropy = -(
            normalized_selection * torch.log(normalized_selection.clamp(min=1e-8))
        ).sum(dim=1)
        maximum_entropy = torch.log(
            pocket_mask.sum(dim=1, keepdim=True).float().clamp(min=2.0)
        )
        normalized_entropy = selection_entropy / maximum_entropy
        self.last_selection_entropy_loss = normalized_entropy[available].sum() / available.sum().clamp(min=1)
        self.last_selection_entropy = normalized_entropy.detach()
        drug_ratio = drug_geometry_update.norm(dim=1) / drug_base.norm(dim=1).clamp(min=1e-8)
        target_ratio = target_geometry_update.norm(dim=1) / target_base.norm(dim=1).clamp(min=1e-8)
        self.last_geometry_update_ratio = torch.stack((drug_ratio, target_ratio), dim=1).detach()
        return out, link_embeddings


class GIMFv21Predictor(GIMFv2Predictor):
    def __init__(self, embedding_dim=128, token_dim=256, output_dim=1, attn_heads=4,
                 dropout_rate=0.1, pocket_tokens=8, num_rbf=8, max_distance=24.0,
                 selection_temperature=0.1, max_geometry_ratio=0.12):
        super(GIMFv21Predictor, self).__init__(
            embedding_dim=embedding_dim,
            token_dim=token_dim,
            output_dim=output_dim,
            attn_heads=attn_heads,
            dropout_rate=dropout_rate,
            pocket_tokens=pocket_tokens,
            num_rbf=num_rbf,
            max_distance=max_distance,
            soft_pocket=True,
            selection_temperature=selection_temperature,
            max_geometry_ratio=max_geometry_ratio,
            announce=False,
        )
        print('GIMFv21Predictor Loaded')


class GIMFv22Predictor(GIMFv21Predictor):
    """MFCLDTA prediction with a bounded, confidence-gated geometry correction."""

    def __init__(self, embedding_dim=128, token_dim=256, output_dim=1, attn_heads=4,
                 dropout_rate=0.1, pocket_tokens=8, num_rbf=8, max_distance=24.0,
                 selection_temperature=0.5, max_geometry_ratio=0.12,
                 max_prediction_delta=1.0, prediction_gate_bias=-3.0):
        super(GIMFv22Predictor, self).__init__(
            embedding_dim=embedding_dim,
            token_dim=token_dim,
            output_dim=output_dim,
            attn_heads=attn_heads,
            dropout_rate=dropout_rate,
            pocket_tokens=pocket_tokens,
            num_rbf=num_rbf,
            max_distance=max_distance,
            selection_temperature=selection_temperature,
            max_geometry_ratio=max_geometry_ratio,
        )
        print('GIMFv22Predictor Loaded')
        self.base_mlp = LinearBlock(
            [embedding_dim * 2, 1024, 512, output_dim],
            dropout_rate,
            relu_layers_index=[0, 1],
            dropout_layers_index=[0, 1],
        )
        self.prediction_gate = nn.Sequential(
            nn.Linear(embedding_dim * 4 + 1, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embedding_dim, output_dim),
            nn.Sigmoid(),
        )
        self.prediction_residual = LinearBlock(
            [512 + output_dim * 2 + 1, embedding_dim, output_dim],
            dropout_rate,
            relu_layers_index=[0],
            dropout_layers_index=[0],
        )
        nn.init.zeros_(self.prediction_gate[3].weight)
        nn.init.constant_(self.prediction_gate[3].bias, prediction_gate_bias)
        self.max_prediction_delta = float(max_prediction_delta)
        self.reset_correction_output()
        self.last_base_prediction = None
        self.last_prediction_gate = None
        self.last_raw_prediction_delta = None
        self.last_prediction_delta = None

    def reset_correction_output(self):
        nn.init.zeros_(self.prediction_residual.layers[-1].weight)
        nn.init.zeros_(self.prediction_residual.layers[-1].bias)

    def load_base_predictor_state(self, state_dict):
        base_state = {}
        for key, value in state_dict.items():
            normalized_key = key[7:] if key.startswith('module.') else key
            if normalized_key.startswith('mlp.'):
                base_state[normalized_key[len('mlp.'):]] = value
        if not base_state:
            raise ValueError('MFCLDTA predictor checkpoint does not contain mlp parameters')
        self.base_mlp.load_state_dict(base_state, strict=True)
        return len(base_state)

    def load_interaction_state(self, state_dict):
        current_state = self.state_dict()
        compatible_state = {}
        for key, value in state_dict.items():
            normalized_key = key[7:] if key.startswith('module.') else key
            if normalized_key.startswith(
                ('base_mlp.', 'prediction_gate.', 'prediction_residual.')
            ):
                continue
            if (normalized_key in current_state
                    and current_state[normalized_key].shape == value.shape):
                compatible_state[normalized_key] = value
        if not compatible_state:
            raise ValueError('GIMF-v2.1 checkpoint has no compatible interaction parameters')
        self.load_state_dict(compatible_state, strict=False)
        self.reset_correction_output()
        return len(compatible_state)

    def forward(self, data, drug_embedding, target_embedding, drug_tokens=None,
                target_tokens=None, drug_modalities=None, target_modalities=None,
                geometry_tokens=None, geometry_positions=None, geometry_mask=None,
                geometry_confidence=None):
        interaction_prediction, link_embeddings = super(
            GIMFv22Predictor, self
        ).forward(
            data,
            drug_embedding,
            target_embedding,
            drug_tokens=drug_tokens,
            target_tokens=target_tokens,
            drug_modalities=drug_modalities,
            target_modalities=target_modalities,
            geometry_tokens=geometry_tokens,
            geometry_positions=geometry_positions,
            geometry_mask=geometry_mask,
            geometry_confidence=geometry_confidence,
        )

        drug_index = data.drug_id.long().view(-1).to(drug_embedding.device)
        target_index = data.target_id.long().view(-1).to(target_embedding.device)
        drug_base = drug_embedding[drug_index]
        target_base = target_embedding[target_index]
        base_pair_feature = torch.cat((drug_base, target_base), dim=1)
        base_embeddings = self.base_mlp(base_pair_feature)
        base_prediction = base_embeddings[-1]

        reliability = self.last_geometry_reliability.to(drug_base.device)
        prediction_gate_input = torch.cat(
            (
                drug_base,
                target_base,
                drug_base * target_base,
                torch.abs(drug_base - target_base),
                reliability,
            ),
            dim=1,
        )
        prediction_gate = self.prediction_gate(prediction_gate_input) * reliability
        correction_context = torch.cat(
            (
                link_embeddings,
                interaction_prediction,
                base_prediction.detach(),
                reliability,
            ),
            dim=1,
        )
        raw_delta = self.prediction_residual(correction_context)[-1]
        bounded_delta = self.max_prediction_delta * torch.tanh(
            raw_delta / max(self.max_prediction_delta, 1e-8)
        )
        prediction_delta = prediction_gate * bounded_delta
        output = base_prediction + prediction_delta

        self.last_base_prediction = base_prediction
        self.last_prediction_gate = prediction_gate
        self.last_raw_prediction_delta = bounded_delta
        self.last_prediction_delta = prediction_delta
        return output, link_embeddings


class GIMFv23Predictor(GIMFv21Predictor):
    """Frozen GIMF-v2.1 prediction with a tiny reliability calibrator."""

    def __init__(self, embedding_dim=128, token_dim=256, output_dim=1,
                 attn_heads=4, dropout_rate=0.1, pocket_tokens=8,
                 num_rbf=8, max_distance=24.0, selection_temperature=0.5,
                 max_geometry_ratio=0.12, max_prediction_delta=0.25):
        super(GIMFv23Predictor, self).__init__(
            embedding_dim=embedding_dim,
            token_dim=token_dim,
            output_dim=output_dim,
            attn_heads=attn_heads,
            dropout_rate=dropout_rate,
            pocket_tokens=pocket_tokens,
            num_rbf=num_rbf,
            max_distance=max_distance,
            selection_temperature=selection_temperature,
            max_geometry_ratio=max_geometry_ratio,
        )
        print('GIMFv23Predictor Loaded')
        self.calibration_head = nn.Linear(6, output_dim)
        self.max_prediction_delta = float(max_prediction_delta)
        self.reset_calibration()
        self.last_base_prediction = None
        self.last_prediction_gate = None
        self.last_raw_prediction_delta = None
        self.last_prediction_delta = None

    def reset_calibration(self):
        nn.init.zeros_(self.calibration_head.weight)
        nn.init.zeros_(self.calibration_head.bias)

    def load_anchor_state(self, state_dict):
        normalized_state = {
            (key[7:] if key.startswith('module.') else key): value
            for key, value in state_dict.items()
        }
        load_result = self.load_state_dict(normalized_state, strict=False)
        invalid_missing = [
            key for key in load_result.missing_keys
            if not key.startswith('calibration_head.')
        ]
        if invalid_missing or load_result.unexpected_keys:
            raise ValueError(
                'GIMF-v2.1 predictor checkpoint is incompatible with '
                f'GIMF-v2.3: missing={invalid_missing}, '
                f'unexpected={load_result.unexpected_keys}'
            )
        self.reset_calibration()
        return len(normalized_state)

    def forward(self, data, drug_embedding, target_embedding, drug_tokens=None,
                target_tokens=None, drug_modalities=None, target_modalities=None,
                geometry_tokens=None, geometry_positions=None,
                geometry_mask=None, geometry_confidence=None):
        base_prediction, link_embeddings = super(
            GIMFv23Predictor, self
        ).forward(
            data,
            drug_embedding,
            target_embedding,
            drug_tokens=drug_tokens,
            target_tokens=target_tokens,
            drug_modalities=drug_modalities,
            target_modalities=target_modalities,
            geometry_tokens=geometry_tokens,
            geometry_positions=geometry_positions,
            geometry_mask=geometry_mask,
            geometry_confidence=geometry_confidence,
        )

        reliability = self.last_geometry_reliability.to(
            base_prediction.device
        )
        geometry_gate_mean = self.last_geometry_gate.to(
            base_prediction.device
        ).mean(dim=1, keepdim=True)
        selection_entropy = self.last_selection_entropy.to(
            base_prediction.device
        ).reshape(-1, 1)
        update_ratio = self.last_geometry_update_ratio.to(
            base_prediction.device
        )
        calibration_feature = torch.cat(
            (
                base_prediction.detach(),
                reliability,
                geometry_gate_mean,
                selection_entropy,
                update_ratio,
            ),
            dim=1,
        )
        raw_delta = self.calibration_head(calibration_feature)
        bounded_delta = self.max_prediction_delta * torch.tanh(
            raw_delta / max(self.max_prediction_delta, 1e-8)
        )
        prediction_gate = 0.5 + 0.5 * reliability
        prediction_delta = prediction_gate * bounded_delta
        output = base_prediction + prediction_delta

        self.last_base_prediction = base_prediction
        self.last_prediction_gate = prediction_gate
        self.last_raw_prediction_delta = bounded_delta
        self.last_prediction_delta = prediction_delta
        return output, link_embeddings


class GIMFv24Predictor(GIMFv21Predictor):
    """Frozen GIMF-v2.1 with a low-capacity metric-aligned correction."""

    def __init__(self, embedding_dim=128, token_dim=256, output_dim=1,
                 attn_heads=4, dropout_rate=0.1, pocket_tokens=8,
                 num_rbf=8, max_distance=24.0, selection_temperature=0.5,
                 max_geometry_ratio=0.12, max_prediction_delta=0.35,
                 metric_head_dropout=0.15, link_dim=512):
        super(GIMFv24Predictor, self).__init__(
            embedding_dim=embedding_dim,
            token_dim=token_dim,
            output_dim=output_dim,
            attn_heads=attn_heads,
            dropout_rate=dropout_rate,
            pocket_tokens=pocket_tokens,
            num_rbf=num_rbf,
            max_distance=max_distance,
            selection_temperature=selection_temperature,
            max_geometry_ratio=max_geometry_ratio,
        )
        print('GIMFv24Predictor Loaded')
        self.metric_head = nn.Linear(link_dim + 6, output_dim)
        self.metric_head_dropout = float(metric_head_dropout)
        self.max_prediction_delta = float(max_prediction_delta)
        self.reset_metric_head()
        self.last_base_prediction = None
        self.last_prediction_gate = None
        self.last_raw_prediction_delta = None
        self.last_prediction_delta = None

    def reset_metric_head(self):
        nn.init.zeros_(self.metric_head.weight)
        nn.init.zeros_(self.metric_head.bias)

    def load_anchor_state(self, state_dict):
        normalized_state = {
            (key[7:] if key.startswith('module.') else key): value
            for key, value in state_dict.items()
        }
        load_result = self.load_state_dict(normalized_state, strict=False)
        invalid_missing = [
            key for key in load_result.missing_keys
            if not key.startswith('metric_head.')
        ]
        if invalid_missing or load_result.unexpected_keys:
            raise ValueError(
                'GIMF-v2.1 predictor checkpoint is incompatible with '
                f'GIMF-v2.4: missing={invalid_missing}, '
                f'unexpected={load_result.unexpected_keys}'
            )
        self.reset_metric_head()
        return len(normalized_state)

    def forward(self, data, drug_embedding, target_embedding, drug_tokens=None,
                target_tokens=None, drug_modalities=None, target_modalities=None,
                geometry_tokens=None, geometry_positions=None,
                geometry_mask=None, geometry_confidence=None):
        base_prediction, link_embeddings = super(
            GIMFv24Predictor, self
        ).forward(
            data,
            drug_embedding,
            target_embedding,
            drug_tokens=drug_tokens,
            target_tokens=target_tokens,
            drug_modalities=drug_modalities,
            target_modalities=target_modalities,
            geometry_tokens=geometry_tokens,
            geometry_positions=geometry_positions,
            geometry_mask=geometry_mask,
            geometry_confidence=geometry_confidence,
        )

        reliability = self.last_geometry_reliability.to(
            base_prediction.device
        )
        geometry_gate_mean = self.last_geometry_gate.to(
            base_prediction.device
        ).mean(dim=1, keepdim=True)
        selection_entropy = self.last_selection_entropy.to(
            base_prediction.device
        ).reshape(-1, 1)
        update_ratio = self.last_geometry_update_ratio.to(
            base_prediction.device
        )
        diagnostic_feature = torch.cat(
            (
                base_prediction.detach(),
                reliability,
                geometry_gate_mean,
                selection_entropy,
                update_ratio,
            ),
            dim=1,
        )
        normalized_interaction = F.layer_norm(
            link_embeddings.detach(), (link_embeddings.shape[-1],)
        )
        normalized_interaction = F.dropout(
            normalized_interaction,
            p=self.metric_head_dropout,
            training=self.metric_head.training,
        )
        metric_feature = torch.cat(
            (normalized_interaction, diagnostic_feature), dim=1
        )
        raw_delta = self.metric_head(metric_feature)
        bounded_delta = self.max_prediction_delta * torch.tanh(
            raw_delta / max(self.max_prediction_delta, 1e-8)
        )
        prediction_gate = 0.5 + 0.5 * reliability
        prediction_delta = prediction_gate * bounded_delta
        output = base_prediction + prediction_delta

        self.last_base_prediction = base_prediction
        self.last_prediction_gate = prediction_gate
        self.last_raw_prediction_delta = bounded_delta
        self.last_prediction_delta = prediction_delta
        return output, link_embeddings


class GIMFv3Predictor(GIMFv21Predictor):
    """Selectively fine-tuned structure-interaction predictor.

    GIMF-v3 keeps the mature GIMF-v2.1 representation as an anchor.  It
    updates only the protein geometry/pocket interaction path and the final
    regression layer.  A sequence-geometry contrastive objective treats the
    matching target structure as the positive and other unique targets in the
    minibatch as counterfactual negatives.
    """

    TRAINABLE_PREFIXES = (
        'geometry_token_proj.',
        'geometry_query.',
        'geometry_key.',
        'geometry_value.',
        'distance_bias.',
        'geometry_norm.',
        'drug_to_pocket_attn.',
        'pocket_to_drug_attn.',
        'pocket_attn_gate.',
        'geometry_gate.',
        'drug_geometry_residual.',
        'target_geometry_residual.',
        'mlp.layers.2.',
    )

    def __init__(self, embedding_dim=128, token_dim=256, output_dim=1,
                 attn_heads=4, dropout_rate=0.1, pocket_tokens=8,
                 num_rbf=8, max_distance=24.0, selection_temperature=0.1,
                 max_geometry_ratio=0.12,
                 structure_contrast_temperature=0.15):
        super(GIMFv3Predictor, self).__init__(
            embedding_dim=embedding_dim,
            token_dim=token_dim,
            output_dim=output_dim,
            attn_heads=attn_heads,
            dropout_rate=dropout_rate,
            pocket_tokens=pocket_tokens,
            num_rbf=num_rbf,
            max_distance=max_distance,
            selection_temperature=selection_temperature,
            max_geometry_ratio=max_geometry_ratio,
        )
        print('GIMFv3Predictor Loaded')
        if structure_contrast_temperature <= 0:
            raise ValueError('structure_contrast_temperature must be positive')
        self.structure_contrast_temperature = float(
            structure_contrast_temperature
        )
        self.last_structure_contrastive_loss = None
        self.last_structure_positive_similarity = None
        self.last_structure_negative_similarity = None
        self.last_structure_unique_targets = 0

        self._v3_anchor_references = []
        reference_index = 0
        for name, parameter in self.named_parameters():
            if not self.is_v3_trainable_parameter(name):
                continue
            buffer_name = f'_v3_anchor_reference_{reference_index:03d}'
            self.register_buffer(buffer_name, parameter.detach().clone())
            self._v3_anchor_references.append((name, buffer_name))
            reference_index += 1

    @classmethod
    def is_v3_trainable_parameter(cls, name):
        return name.startswith(cls.TRAINABLE_PREFIXES)

    def refresh_anchor_references(self):
        parameters = dict(self.named_parameters())
        with torch.no_grad():
            for parameter_name, buffer_name in self._v3_anchor_references:
                getattr(self, buffer_name).copy_(parameters[parameter_name])

    def anchor_parameter_loss(self):
        parameters = dict(self.named_parameters())
        losses = []
        for parameter_name, buffer_name in self._v3_anchor_references:
            parameter = parameters[parameter_name]
            reference = getattr(self, buffer_name)
            losses.append((parameter - reference).pow(2).mean())
        if not losses:
            return next(self.parameters()).new_tensor(0.0)
        return torch.stack(losses).mean()

    def load_anchor_state(self, state_dict):
        normalized_state = {
            (key[7:] if key.startswith('module.') else key): value
            for key, value in state_dict.items()
        }
        load_result = self.load_state_dict(normalized_state, strict=False)
        invalid_missing = [
            key for key in load_result.missing_keys
            if not key.startswith('_v3_anchor_reference_')
        ]
        if invalid_missing or load_result.unexpected_keys:
            raise ValueError(
                'GIMF-v2.1 predictor checkpoint is incompatible with '
                f'GIMF-v3: missing={invalid_missing}, '
                f'unexpected={load_result.unexpected_keys}'
            )
        self.refresh_anchor_references()
        return len(normalized_state)

    def _structure_contrastive_loss(self, target_index, target_embedding,
                                    geometry_tokens, geometry_mask,
                                    geometry_confidence):
        # Missing structures cannot serve as positives or negatives.
        target_index = target_index[geometry_mask[target_index].any(dim=1)]
        target_feature = target_embedding[target_index]
        geometry_feature = self.geometry_token_proj(
            geometry_tokens[target_index]
        )
        valid_mask = geometry_mask[target_index].float().unsqueeze(-1)
        confidence = geometry_confidence[target_index].clamp(min=0.0)
        geometry_weight = valid_mask * confidence
        geometry_context = (
            geometry_weight * geometry_feature
        ).sum(dim=1) / geometry_weight.sum(dim=1).clamp(min=1e-8)

        unique_targets = torch.unique(target_index, sorted=True)
        self.last_structure_unique_targets = int(unique_targets.numel())
        if unique_targets.numel() < 2:
            zero = target_feature.sum() * 0.0
            self.last_structure_positive_similarity = zero.detach()
            self.last_structure_negative_similarity = zero.detach()
            return zero

        representatives = torch.stack([
            torch.nonzero(target_index == value, as_tuple=False)[0, 0]
            for value in unique_targets
        ])
        sequence_view = F.normalize(
            target_feature[representatives], dim=1
        )
        structure_view = F.normalize(
            geometry_context[representatives], dim=1
        )
        similarity = torch.matmul(sequence_view, structure_view.transpose(0, 1))
        logits = similarity / self.structure_contrast_temperature
        labels = torch.arange(logits.shape[0], device=logits.device)
        loss = 0.5 * (
            F.cross_entropy(logits, labels)
            + F.cross_entropy(logits.transpose(0, 1), labels)
        )

        diagonal = torch.diagonal(similarity)
        off_diagonal_sum = similarity.sum() - diagonal.sum()
        off_diagonal_count = similarity.numel() - diagonal.numel()
        self.last_structure_positive_similarity = diagonal.mean().detach()
        self.last_structure_negative_similarity = (
            off_diagonal_sum / max(off_diagonal_count, 1)
        ).detach()
        return loss

    def forward(self, data, drug_embedding, target_embedding, drug_tokens=None,
                target_tokens=None, drug_modalities=None,
                target_modalities=None, geometry_tokens=None,
                geometry_positions=None, geometry_mask=None,
                geometry_confidence=None):
        output, link_embeddings = super(GIMFv3Predictor, self).forward(
            data,
            drug_embedding,
            target_embedding,
            drug_tokens=drug_tokens,
            target_tokens=target_tokens,
            drug_modalities=drug_modalities,
            target_modalities=target_modalities,
            geometry_tokens=geometry_tokens,
            geometry_positions=geometry_positions,
            geometry_mask=geometry_mask,
            geometry_confidence=geometry_confidence,
        )
        target_index = data.target_id.long().view(-1).to(
            target_embedding.device
        )
        self.last_structure_contrastive_loss = (
            self._structure_contrastive_loss(
                target_index,
                target_embedding,
                geometry_tokens,
                geometry_mask,
                geometry_confidence,
            )
        )
        return output, link_embeddings
