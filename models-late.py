import torch
from torch import nn
import torch.nn.functional as F

from modules.transformer import TransformerEncoder

#best,0.85，不用linear0.868
#late fusion
class MULTModel(nn.Module):
    def __init__(self, hyp_params):
        """
        Construct a MulT model.
        """
        super(MULTModel, self).__init__()
        self.orig_d_l, self.orig_d_a, self.orig_d_v,self.orig_d_n,self.orig_d_b = hyp_params.orig_d_l, hyp_params.orig_d_a, hyp_params.orig_d_v, hyp_params.orig_d_n, hyp_params.orig_d_b
        self.d_l, self.d_a, self.d_v,self.d_n,self.d_b = 30,30,30,30,30
        self.d_all = 120
        self.vonly = hyp_params.vonly
        self.aonly = hyp_params.aonly
        self.lonly = hyp_params.lonly

        self.all = hyp_params.all
        self.num_heads = hyp_params.num_heads
        self.layers = hyp_params.layers
        self.attn_dropout = hyp_params.attn_dropout
        self.attn_dropout_a = hyp_params.attn_dropout_a
        self.attn_dropout_v = hyp_params.attn_dropout_v
        self.relu_dropout = hyp_params.relu_dropout
        self.res_dropout = hyp_params.res_dropout
        self.out_dropout = hyp_params.out_dropout
        self.embed_dropout = hyp_params.embed_dropout
        self.attn_mask = hyp_params.attn_mask

        combined_dim = 30      
        output_dim = hyp_params.output_dim        # This is actually not a hyperparameter :-)

        # 1. Temporal convolutional layers
        self.proj_l = nn.Conv1d(self.orig_d_l, self.d_l, kernel_size=1, padding=0, bias=False)
        self.proj_a = nn.Conv1d(self.orig_d_a, self.d_a, kernel_size=1, padding=0, bias=False)
        self.proj_v = nn.Conv1d(self.orig_d_v, self.d_v, kernel_size=1, padding=0, bias=False)
        self.proj_n = nn.Conv1d(self.orig_d_n, self.d_n, kernel_size=1, padding=0, bias=False)
        self.proj_b = nn.Conv1d(self.orig_d_b, self.d_b, kernel_size=1, padding=0, bias=False)
        self.final_conv = nn.Conv1d(34, 1, kernel_size=1, padding=0, bias=False)
        #在卷积之后做cat
        # 2. global attention
        if self.all:
            self.trans_l_all = self.get_network(self_type='l_all', layers=3)
            self.trans_v_all = self.get_network(self_type='v_all', layers=3)
            self.trans_a_all = self.get_network(self_type='a_all', layers=3)
            self.trans_n_all = self.get_network(self_type='n_all', layers=3)
            self.trans_b_all = self.get_network(self_type='b_all', layers=3)
        # 3. Self Attentions (Could be replaced by LSTMs, GRUs, etc.)
        #    [e.g., self.trans_x_mem = nn.LSTM(self.d_x, self.d_x, 1)
        self.trans_l_mem = self.get_network(self_type='l_mem', layers=3)
        self.trans_a_mem = self.get_network(self_type='a_mem', layers=3)
        self.trans_v_mem = self.get_network(self_type='v_mem', layers=3)
        self.trans_n_mem = self.get_network(self_type='n_mem', layers=3)
        self.trans_b_mem = self.get_network(self_type='b_mem', layers=3)
        self.trans_policy = self.get_network(self_type='policy', layers=4)
        self.late_fusion = nn.LSTM(self.d_l, self.d_l, 1)
        # Projection layers
        self.proj1 = nn.Linear(combined_dim, combined_dim)
        self.proj2 = nn.Linear(combined_dim, combined_dim)
        self.out_layer = nn.Linear(combined_dim, output_dim)

    def get_network(self, self_type='l', layers=-1):
        if self_type in ['l', 'l_all']:
            embed_dim, attn_dropout = self.d_l, self.attn_dropout
        elif self_type in ['a', 'a_all']:
            embed_dim, attn_dropout = self.d_a, self.attn_dropout_a
        elif self_type in ['v', 'v_all']:
            embed_dim, attn_dropout = self.d_v, self.attn_dropout_v
        elif self_type in ['n', 'n_all']:
            embed_dim, attn_dropout = self.d_n, self.attn_dropout
        elif self_type in ['b', 'b_all']:
            embed_dim, attn_dropout = self.d_b, self.attn_dropout
        elif self_type == 'l_mem':
            embed_dim, attn_dropout = self.d_l, self.attn_dropout
        elif self_type == 'a_mem':
            embed_dim, attn_dropout = self.d_a, self.attn_dropout
        elif self_type == 'v_mem':
            embed_dim, attn_dropout = self.d_v, self.attn_dropout
        elif self_type == 'n_mem':
            embed_dim, attn_dropout = self.d_n, self.attn_dropout
        elif self_type == 'b_mem':
            embed_dim, attn_dropout = self.d_b, self.attn_dropout
        elif self_type == 'policy':
            embed_dim, attn_dropout = self.d_all, self.attn_dropout
        else:
            raise ValueError("Unknown network type")
        
        return TransformerEncoder(embed_dim=embed_dim,
                                  num_heads=self.num_heads,
                                  layers=max(self.layers, layers),
                                  attn_dropout=attn_dropout,
                                  relu_dropout=self.relu_dropout,
                                  res_dropout=self.res_dropout,
                                  embed_dropout=self.embed_dropout,
                                  attn_mask=self.attn_mask)
            
    def forward(self, x_l, x_a, x_v,x_n,x_b):
        """
	text, audio, vision,new_model,behavior
	gsr,bvp,eeg,pow,behavior
        text, audio, and vision should have dimension [batch_size, seq_len, n_features]
        """
        x_l = F.dropout(x_l.transpose(1, 2), p=self.embed_dropout, training=self.training)
        x_a = x_a.transpose(1, 2)
        x_v = x_v.transpose(1, 2)
        x_n = x_n.transpose(1, 2)
        x_b = x_b.transpose(1, 2)
        #print('1',x_l.shape,x_v.shape,x_a.shape)
        # Project the textual/visual/audio features
        proj_x_l = x_l if self.orig_d_l == self.d_l else self.proj_l(x_l)
        proj_x_a = x_a if self.orig_d_a == self.d_a else self.proj_a(x_a)
        proj_x_v = x_v if self.orig_d_v == self.d_v else self.proj_v(x_v)
        proj_x_n = x_n if self.orig_d_n == self.d_n else self.proj_n(x_n)
        proj_x_b = x_b if self.orig_d_b == self.d_b else self.proj_b(x_b)
        #卷积之后都变成(1284，30，50)
        proj_x_a = proj_x_a.permute(2, 0, 1)
        proj_x_v = proj_x_v.permute(2, 0, 1)
        proj_x_l = proj_x_l.permute(2, 0, 1)
        proj_x_n = proj_x_n.permute(2, 0, 1)
        proj_x_b = proj_x_b.permute(2, 0, 1)
        #(1284，30，50)--->(50,1284,30),想办法把现在的数据集能做出cat的size
        #得到global数据
        if self.all:
            #h_l_with_all = self.trans_l_all(proj_x_l, proj_x_v, proj_x_v)
            
            h_l_with_late = self.late_fusion(proj_x_l)[0]
            h_v_with_late = self.late_fusion(proj_x_v)[0]
            h_a_with_late = self.late_fusion(proj_x_a)[0]
            h_n_with_late = self.late_fusion(proj_x_n)[0]
            h_b_with_late = self.late_fusion(proj_x_b)[0]

            #print('2',h_l_with_late.size,h_v_with_late.shape,h_a_with_late.shape)

            #last_hs2 = h_b_with_late.permute(1, 0, 2)
            last_hs2 = torch.cat([h_l_with_late, h_v_with_late, h_a_with_late, h_n_with_late, h_b_with_late] , dim = 0).permute(1, 0, 2)
            last_hs = self.final_conv(last_hs2).squeeze(1)

        # A residual block
        #last_hs_proj = self.proj2(F.dropout(F.selu(self.proj1(last_hs)), p=self.out_dropout, training=self.training))
        #last_hs_proj = self.proj2(F.dropout(F.selu(last_hs), p=self.out_dropout, training=self.training))
        #print('5',last_hs.shape)
        #last_hs_proj += last_hs
        #print('6',last_hs_proj.shape)
        output = self.out_layer(last_hs)
        #print('7',output.shape)
        return output, last_hs
