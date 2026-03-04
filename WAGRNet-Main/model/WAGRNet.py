import torch
import torch.nn as nn
from model.DDGCRNCell import DDGCRNCell
from model.NoSFilter import NoSFilter

class WaveletAttention(nn.Module):
    def __init__(self, in_channels, seq_len, embed_dim=64):
        super(WaveletAttention, self).__init__()

        self.in_channels = in_channels
        self.seq_len = seq_len
        self.low_filter = nn.Conv1d(in_channels, in_channels, kernel_size=2, padding='same', groups=in_channels, bias=False)
        self.high_filter = nn.Conv1d(in_channels, in_channels, kernel_size=2, padding='same', groups=in_channels, bias=False)
        # Low pass: [1/sqrt(2), 1/sqrt(2)]
        # High pass: [1/sqrt(2), -1/sqrt(2)]
        inv_sqrt2 = 1 / (2**0.5)
        with torch.no_grad():
            self.low_filter.weight.data.fill_(0)
            self.low_filter.weight.data[:, 0, 0] = inv_sqrt2
            self.low_filter.weight.data[:, 0, 1] = inv_sqrt2
            
            self.high_filter.weight.data.fill_(0)
            self.high_filter.weight.data[:, 0, 0] = inv_sqrt2
            self.high_filter.weight.data[:, 0, 1] = -inv_sqrt2
            
            self.low_filter.weight.requires_grad = False
            self.high_filter.weight.requires_grad = False
        self.att_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, embed_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(embed_dim, in_channels * 2, kernel_size=1),
            nn.Sigmoid()
        )

        self.output_proj = nn.Linear(in_channels, in_channels)

    def forward(self, x):
        B, T, N, D = x.shape
        x_in = x.permute(0, 2, 3, 1).reshape(B * N, D, T)
        x_low = self.low_filter(x_in)   # (B*N, D, T)
        x_high = self.high_filter(x_in) # (B*N, D, T)
        x_cat = torch.cat([x_low, x_high], dim=1)
        x_cat = x_cat.reshape(B, N, D * 2, T).permute(0, 2, 1, 3) # (B, 2D, N, T)
        att_score = self.att_conv(x_cat) # (B, 2D, N, T)
        att_low, att_high = torch.split(att_score, D, dim=1) # each is (B, D, N, T)
        att_low = att_low.permute(0, 2, 1, 3).reshape(B * N, D, T)
        att_high = att_high.permute(0, 2, 1, 3).reshape(B * N, D, T)
        x_refined = x_low * att_low + x_high * att_high
        x_out = x_refined.reshape(B, N, D, T).permute(0, 3, 1, 2)
        return self.output_proj(x_out)

class DGCRM(nn.Module):
    def __init__(self, node_num, dim_in, dim_out, cheb_k, embed_dim, num_layers=1):
        super(DGCRM, self).__init__()
        assert num_layers >= 1, 'At least one DCRNN layer in the Encoder.'
        self.node_num = node_num
        self.input_dim = dim_in
        self.num_layers = num_layers
        self.DGCRM_cells = nn.ModuleList()
        self.DGCRM_cells.append(DDGCRNCell(node_num, dim_in, dim_out, cheb_k, embed_dim))
        for _ in range(1, num_layers):
            self.DGCRM_cells.append(DDGCRNCell(node_num, dim_out, dim_out, cheb_k, embed_dim))

    def forward(self, x, init_state, node_embeddings):
        #shape of x: (B, T, N, D)
        #shape of init_state: (num_layers, B, N, hidden_dim)
        assert x.shape[2] == self.node_num and x.shape[3] == self.input_dim
        seq_length = x.shape[1]     #x=[batch,steps,nodes,input_dim]
        current_inputs = x
        output_hidden = []
        for i in range(self.num_layers):
            state = init_state[i]   #state=[batch,steps,nodes,input_dim]
            inner_states = []
            for t in range(seq_length):
                state = self.DGCRM_cells[i](current_inputs[:, t, :, :], state, [node_embeddings[0][:, t, :, :], node_embeddings[1]])
                inner_states.append(state)
            output_hidden.append(state)
            current_inputs = torch.stack(inner_states, dim=1)
        #current_inputs: the outputs of last layer: (B, T, N, hidden_dim)
        #output_hidden: the last state for each layer: (num_layers, B, N, hidden_dim)
        #last_state: (B, N, hidden_dim)
        return current_inputs, output_hidden

    def init_hidden(self, batch_size):
        init_states = []
        for i in range(self.num_layers):
            init_states.append(self.DGCRM_cells[i].init_hidden_state(batch_size))
        return torch.stack(init_states, dim=0)      #(num_layers, B, N, hidden_dim)

class WAGRNet(nn.Module):
    def __init__(self, args):
        super(WAGRNet, self).__init__()
        self.num_node = args.num_nodes
        self.input_dim = args.input_dim
        self.hidden_dim = args.rnn_units
        self.output_dim = args.output_dim
        self.horizon = args.horizon
        self.num_layers = args.num_layers
        self.use_D = args.use_day
        self.use_W = args.use_week
        self.dropout1 = nn.Dropout(p=0.1)
        self.dropout2 = nn.Dropout(p=0.1)
        self.default_graph = args.default_graph
        self.node_embeddings1 = nn.Parameter(torch.randn(self.num_node, args.embed_dim), requires_grad=True)
        self.node_embeddings2 = nn.Parameter(torch.randn(self.num_node, args.embed_dim), requires_grad=True)
        self.T_i_D_emb = nn.Parameter(torch.empty(288, args.embed_dim))
        self.D_i_W_emb = nn.Parameter(torch.empty(7, args.embed_dim))
        nn.init.xavier_uniform_(self.T_i_D_emb)
        nn.init.xavier_uniform_(self.D_i_W_emb)
        self.wavelet_att = WaveletAttention(in_channels=1, seq_len=args.seq_len, embed_dim=args.embed_dim)

        self.encoder1 = DGCRM(args.num_nodes, args.input_dim, args.rnn_units, args.cheb_k,
                              args.embed_dim, args.num_layers)
        self.encoder2 = DGCRM(args.num_nodes, args.input_dim, args.rnn_units, args.cheb_k,
                              args.embed_dim, args.num_layers)
        #predictor
        self.end_conv1 = nn.Conv2d(1, args.horizon * self.output_dim, kernel_size=(1, self.hidden_dim), bias=True)
        self.end_conv2 = nn.Conv2d(1, args.horizon * self.output_dim, kernel_size=(1, self.hidden_dim), bias=True)
        self.end_conv3 = nn.Conv2d(1, args.horizon * self.output_dim, kernel_size=(1, self.hidden_dim), bias=True)

        pai_filter_hidden_size = getattr(args, 'pai_filter_hidden_size', 64)

        self.pai_filter_branch = NoSFilter(
            seq_len=args.seq_len,
            pred_len=args.horizon,
            enc_in=1,                  
            hidden_size=pai_filter_hidden_size
        )

        self.pai_filter_output_transform = nn.Linear(args.horizon, args.horizon * self.output_dim)


    def forward(self, source, i=2):
        batch_size, seq_len, num_nodes, _ = source.shape
        pai_input_raw = source[..., 0]
        pai_input = pai_input_raw.permute(0, 2, 1).reshape(batch_size * num_nodes, seq_len, 1)

        dummy_mark_enc = torch.zeros(pai_input.shape, device=source.device)
        dummy_dec_input = torch.zeros(batch_size * num_nodes, self.horizon, 1, device=source.device)

        pai_filter_output = self.pai_filter_branch(
            pai_input,
            dummy_mark_enc,
            dummy_dec_input,
            dummy_dec_input
        )

        pai_filter_output_squeezed = pai_filter_output.squeeze(-1)
        pai_filter_transformed = self.pai_filter_output_transform(pai_filter_output_squeezed)
        pai_filter_reshaped = pai_filter_transformed.reshape(batch_size, num_nodes, self.horizon * self.output_dim)
        pai_filter_final_output = pai_filter_reshaped.permute(0, 2, 1).unsqueeze(-1)

        node_embedding1 = self.node_embeddings1
        expanded_node_embedding1 = node_embedding1.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1, -1) # (B, T_1, N, embed_dim)

        if self.use_D:
            t_i_d_data = source[..., 1] # (B, T_1, N)
            T_i_D_emb_indexed = self.T_i_D_emb[(t_i_d_data * 288).type(torch.LongTensor)]
            expanded_node_embedding1 = torch.mul(expanded_node_embedding1, T_i_D_emb_indexed)

        if self.use_W:
            d_i_w_data = source[..., 2] # (B, T_1, N)
            D_i_W_emb_indexed = self.D_i_W_emb[(d_i_w_data).type(torch.LongTensor)]
            expanded_node_embedding1 = torch.mul(expanded_node_embedding1, D_i_W_emb_indexed)

        node_embeddings = [expanded_node_embedding1, self.node_embeddings2]
        main_branch_input = source[..., 0].unsqueeze(-1) # (B, T_1, N, 1)

        main_branch_input = self.wavelet_att(main_branch_input)

        if i == 1:
            init_state1 = self.encoder1.init_hidden(main_branch_input.shape[0])
            output, _ = self.encoder1(main_branch_input, init_state1, node_embeddings) # output: (B, T_1, N, hidden_dim)
            output = self.dropout1(output[:, -1:, :, :]) 

            # CNN based predictor
            output1 = self.end_conv1(output) # (B, horizon * output_dim, N, 1)
            return output1 + pai_filter_final_output

        else:
            init_state1 = self.encoder1.init_hidden(main_branch_input.shape[0])
            output, _ = self.encoder1(main_branch_input, init_state1, node_embeddings) # output: (B, T_1, N, hidden_dim)
            output = self.dropout1(output[:, -1:, :, :]) # (B, 1, N, hidden_dim)

            # CNN based predictor
            output1 = self.end_conv1(output) # (B, horizon * output_dim, N, 1)

            source1 = self.end_conv2(output) # (B, horizon * output_dim, N, 1)
            source2 = main_branch_input - source1

            init_state2 = self.encoder2.init_hidden(source2.shape[0])
            output2, _ = self.encoder2(source2, init_state2, node_embeddings) # output2: (B, T_1, N, hidden_dim)
            output2 = self.dropout2(output2[:, -1:, :, :]) # (B, 1, N, hidden_dim)

            output2 = self.end_conv3(output2) # (B, horizon * output_dim, N, 1)
            return output1 + output2 + pai_filter_final_output