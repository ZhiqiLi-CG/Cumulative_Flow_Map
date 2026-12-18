import numpy as np
import math
import torch
import torch.nn as nn
from utils import dist_util
from utils.sketch_utils import get_features_dim
import clip
import torchvision.transforms as transforms
from utils.sketch_utils import rander_image_from_points

class OneStepSketch(nn.Module):
    def __init__(self,image_features_type= "CLIPMiddle_layer4",
                 latent_dim=256, ff_size=1024, num_layers=8, num_heads=4, dropout=0.1,
                 activation="gelu", normalize_model_output=0, 
                 cond_mode="no_cond", cond_mask_prob=0, arch='trans_dec',  emb_trans_dec=0, scaling_factor=2):
        super().__init__()

        print(f'initial OneStepSketch model', flush=True)

        self.arch= arch
        self.ncpoints = 4 #control points
        self.nfeats = 2 #x,y
        
        self.input_feats_dim = self.ncpoints * self.nfeats
        self.output_feats_dim= self.ncpoints * self.nfeats

        self.latent_dim = latent_dim
        self.image_features_dim = get_features_dim(image_features_type)

        self.ff_size = ff_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.activation = activation
    
        self.normalize_output = normalize_model_output
        self.scaling_factor= scaling_factor
        self.cond_mode = cond_mode
        self.cond_mask_prob = cond_mask_prob

        self.input_process = InputProcess( self.input_feats_dim , self.latent_dim) #define linear layer 
        self.sequence_pos_encoder = PositionalEncoding(self.latent_dim, self.dropout)
        self.emb_trans_dec = emb_trans_dec
        
        if self.arch == 'trans_enc':
            seqTransEncoderLayer = nn.TransformerEncoderLayer(d_model=self.latent_dim,
                                                                nhead=self.num_heads,
                                                                dim_feedforward=self.ff_size,
                                                                dropout=self.dropout,
                                                                activation=self.activation)

            self.seqTransEncoder = nn.TransformerEncoder(seqTransEncoderLayer,
                                                            num_layers=self.num_layers)

        elif self.arch == 'trans_dec':
            seqTransDecoderLayer = nn.TransformerDecoderLayer(d_model=self.latent_dim,
                                                              nhead=self.num_heads,
                                                              dim_feedforward=self.ff_size,
                                                              dropout=self.dropout,
                                                              activation=activation)

            self.seqTransDecoder = nn.TransformerDecoder(seqTransDecoderLayer,
                                                         num_layers=self.num_layers) 

        else:
            raise ValueError('Please choose correct architecture [trans_enc, trans_dec]')
                                                   
        

        self.embed_timestep = TimestepEmbedder(self.latent_dim, self.sequence_pos_encoder)

        if self.cond_mode != 'no_cond': #cond_mode = 'image'
            if self.arch == 'trans_enc' or (self.arch == 'trans_dec' and self.emb_trans_dec):
                self.embed_image = embed_image(self.image_features_dim, self.latent_dim,  cross_attention=False)
            if self.arch == 'trans_dec':
                self.embed_image_ca = embed_image(self.image_features_dim, self.latent_dim, cross_attention=True)
        

        self.output_process = OutputProcess(self.output_feats_dim, self.latent_dim, self.ncpoints,
                                            self.nfeats,self.normalize_output, self.scaling_factor) #define linear layer

       
    def parameters(self):
        return [p for name, p in self.named_parameters() if not name.startswith('clip_model.')]


    def mask_cond(self, cond, force_mask=False): #for cfg
        bs = cond.shape[0]
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_mask_prob > 0.: 
            mask = torch.bernoulli(torch.ones(bs, device=cond.device) * self.cond_mask_prob).view(bs, 1,1,1)  # 1-> use null_cond, 0-> use real cond
            return cond * (1. - mask)
        else:
            return cond



    def real_forward(self, x, t, r, image_features=None, uncond=False):
        """
        x: [batch_size, nstrokes, ncpoints, nfeats], denoted x_t in the paper
        timesteps: [batch_size] (int)
        """
        x = self.input_process(x) #linear layer + reshape  [nstrokes, bs, d]
 
        t_emb = self.embed_timestep(t)  # [1,bs, d]
        r_emb = self.embed_timestep(r)  # [1,bs, d]
        emb = 0.5 * (t_emb + r_emb)  # [1, bs, d]
        # emb = self.embed_timestep(t)
        force_mask = uncond #for cfg 
 
        # create condition embed 

        if 'image' in self.cond_mode:
            enc_image= image_features
            if self.arch == 'trans_enc' or (self.arch == 'trans_dec' and self.emb_trans_dec):
                condition_emb= self.embed_image(enc_image) #(BS, 512)
                # adding the image embed to the timestep embed
                emb += condition_emb  #[1, bs,d]

            if self.arch == 'trans_dec':
                condition_emb_ca= self.embed_image_ca(enc_image) #(196, BS, 512)
                # adding the image embed to the timestep embed
                emb_ca = emb + condition_emb_ca  #[196, bs,d]
            

        if self.arch == 'trans_enc':
            # concatenate the conditions embed to the preprocessed input points 
            xseq = torch.cat((emb, x), axis=0)  # [nstrokes+1, bs, d]
            #PE
            xseq = self.sequence_pos_encoder(xseq)  # [nstrokes+1, bs, d] 
            output = self.seqTransEncoder(xseq)[1:]    # [nstrokes, bs, d]


        elif self.arch == 'trans_dec':
            if self.emb_trans_dec:
                xseq = torch.cat((emb, x), axis=0)  # [nstrokes+1, bs, d]
            else:
                xseq = x #[nstrokes, bs, d]
            xseq = self.sequence_pos_encoder(xseq)  # [nstrokes+1, bs, d]  or # [nstrokes, bs, d]
            if self.emb_trans_dec:
                output = self.seqTransDecoder(tgt=xseq, memory=emb_ca)[1:] # [seqlen, bs, d]  
            else:
                output = self.seqTransDecoder(tgt=xseq, memory=emb_ca)
   
        
        output = self.output_process(output)  # [bs, ncpoints, nfeats, nstrokes]
        return output

    def forward(self, x, t, r, image_features, uncond, target_control_points, target_rendered_images, diffusion, args, alpha_bar, beta):
        _t = t.view(-1, 1, 1, 1)
        _r = r.view(-1, 1, 1, 1)
        coef_x = torch.sqrt(alpha_bar[_t])* target_control_points - alpha_bar[_t]*x
        coef_t = -2*(1-beta[t])*(1-alpha_bar[t])/beta[t]
        jvp_args = (
            lambda x,t, r: self.real_forward(x, t, r, image_features, uncond),
            (x, t.float(), r.float()),
            (coef_x , coef_t, torch.zeros_like(r.float())),
        )                 
        model_out, dudt = torch.func.jvp(*jvp_args)
        coef_r_t = torch.sqrt(1-alpha_bar[_t])*torch.sqrt(alpha_bar[_r]) / (torch.sqrt(alpha_bar[_t])*torch.sqrt(1-alpha_bar[_r]))-1
        u_tgt = target_control_points + coef_r_t * dudt
        adapt_loss = adaptive_l2_loss(model_out - stopgrad(u_tgt))
        mse_loss = (stopgrad(model_out - stopgrad(u_tgt)) ** 2).mean() 

        unnormalized_model_output_points = model_out / args.scaling_factor
        unnormalized_model_output_points = (unnormalized_model_output_points + 1) / 2
        unnormalized_model_output_points = unnormalized_model_output_points * args.canvas_width
        output_rendered_images, _= rander_image_from_points(unnormalized_model_output_points,args.canvas_width, args.canvas_height)
        output_rendered_images = output_rendered_images.permute(0 ,3, 1, 2).to(x.device)
        lpips_loss = diffusion.loss_func.loss_mapper["LPIPS"](output_rendered_images, target_rendered_images.detach(), mode="train").mean()
        loss = adapt_loss + 0.2 * lpips_loss
        return loss, mse_loss

def stopgrad(x):
    return x.detach()
         

def adaptive_l2_loss(error, gamma=0.5, c=1e-3, beta = None):
    """
    Adaptive L2 loss: sg(w) * ||Δ||_2^2, where w = 1 / (||Δ||^2 + c)^p, p = 1 - γ
    Args:
        error: Tensor of shape (B, C, W, H)
        gamma: Power used in original ||Δ||^{2γ} loss
        c: Small constant for stability
    Returns:
        Scalar loss
    """
    #print(error.shape)
    delta_sq = torch.mean(error ** 2, dim=tuple(range(1, error.ndim)), keepdim=False)
    p = 1.0 - gamma
    w = 1.0 / (delta_sq + c).pow(p)
    if beta is not None:
        loss = beta*delta_sq
    else:
        loss = delta_sq  # ||Δ||^2
    return (stopgrad(w) * loss).mean()

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float, device=dist_util.dev()).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, device=dist_util.dev()).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x):
        # not used in the final model
        x = x + self.pe[:x.shape[0], :]
        return self.dropout(x)

def calc_t_emb(ts, t_emb_dim):
    """
    Embed time steps into a higher dimension space
    """
    assert t_emb_dim % 2 == 0
    t_emb = torch.exp(torch.arange(0, t_emb_dim, 2, device=ts.device).float() * (-math.log(10000.0) / t_emb_dim))
    t_emb = ts[:, None] * t_emb[None, :]
    ret = torch.zeros(t_emb.shape[0], t_emb.shape[1] * 2, dtype=torch.float, device=ts.device)
    ret[:, 0::2] = torch.sin(t_emb)
    ret[:, 1::2] = torch.cos(t_emb)
    return ret.unsqueeze(0).transpose(0, 1)

class TimestepEmbedder(nn.Module):
    def __init__(self, latent_dim, sequence_pos_encoder):
        super().__init__()
        self.latent_dim = latent_dim
        self.sequence_pos_encoder = sequence_pos_encoder

        time_embed_dim = self.latent_dim
        self.time_embed = nn.Sequential(
            nn.Linear(self.latent_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

    def forward(self, timesteps):
        return self.time_embed(calc_t_emb(timesteps, self.latent_dim)).permute(1, 0, 2)


class InputProcess(nn.Module):
    def __init__(self, input_feats_dim, latent_dim):
        super().__init__()
        self.input_feats_dim = input_feats_dim
        self.latent_dim = latent_dim
        self.pointsEmbedding = nn.Linear(self.input_feats_dim, self.latent_dim)


    def forward(self, x):
        # x shape [BS, nstrokes, 4, 2] 
        bs, nstrokes, ncpoints, nfeats = x.shape
        x = x.permute((1, 0, 2, 3)).reshape(nstrokes, bs, ncpoints*nfeats)
        x = self.pointsEmbedding(x)  # [nstrokes, bs, d]
        return x
     


class OutputProcess(nn.Module):
    def __init__(self, output_feats_dim, latent_dim, ncpoints, nfeats, normalize_output, scaling_factor):
        super().__init__()
        self.output_feats_dim = output_feats_dim
        self.latent_dim = latent_dim
        self.ncpoints = ncpoints
        self.nfeats = nfeats
        self.normalize_output = normalize_output
        self.scaling_factor= scaling_factor
        self.pointsFinal = nn.Linear(self.latent_dim, self.output_feats_dim)
      

    def forward(self, output):
        nstrokes, bs, d = output.shape
        output = self.pointsFinal(output)  # [nstrokes, bs, nfeats*nstrokes]
        if self.normalize_output :
            output = torch.tanh(output)  # Normalize to [-1, 1]
            output= output* self.scaling_factor
        
        output = output.reshape(nstrokes, bs, self.ncpoints, self.nfeats)
        output = output.permute(1, 0, 2, 3)  # [bs,nstrokes, ncpoints, nfeats]
        return output

        
    
def embed_image(image_features_dim, latent_dim, cross_attention):
    if cross_attention:
        model= CLIPMiddle_ca(image_features_dim, latent_dim) # output model dim [196, BS 512]
    else:
        model= CLIPMiddle(image_features_dim, latent_dim)  # output model dim [BS, 512]
    return model


class CLIPMiddle_ca(nn.Module): 
    def __init__(self, image_features_dim, latent_dim):
        super(CLIPMiddle_ca, self).__init__()
        input_dim, size = image_features_dim
        self.fc = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim)
        )
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=input_dim, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU()
        )
       

    def forward(self, features):
        x = self.conv(features) # (BS,512,14,14)
        x = x.permute(2, 3, 0, 1).reshape(14 * 14, x.size(0), 512) #(14 * 14, BS, 512)
        x = self.fc(x)   #(14 * 14, BS, 512)
        return x
    
   
class CLIPMiddle(nn.Module):   
    def __init__(self, image_features_dim, latent_dim):
        super(CLIPMiddle, self).__init__()
        input_dim, size = image_features_dim
        self.fc = nn.Sequential(
            nn.Linear(256*size*size, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim)
        )
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=input_dim, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU()
        )

    def forward(self, features):
        x = self.conv(features)
        x = x.reshape(x.size(0), -1) 
        x = self.fc(x)
        return x

class EMA(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        super().__init__()
        self.model = model
        self.decay = decay

        # Put this in a buffer so that it gets included in the state dict
        self.register_buffer("num_updates", torch.tensor(0))

        self.shadow_params = torch.nn.ParameterList(
            [
                torch.nn.Parameter(p.clone().detach(), requires_grad=False)
                for p in model.parameters()
                if p.requires_grad
            ]
        )
        self.backup_params = []

    def train(self, mode: bool):
        if self.training and mode == False:
            # Switching from train mode to eval mode.  Backup the model parameters and
            # overwrite with shadow params
            self.backup()
            self.copy_to_model()
        elif not self.training and mode == True:
            # Switching from eval to train mode.  Restore the `backup_params`
            self.restore_to_model()
        super().train(mode)

    def update_ema(self):
        self.num_updates += 1
        num_updates = self.num_updates.item()
        decay = min(self.decay, (1 + num_updates) / (10 + num_updates))
        with torch.no_grad():
            params = [p for p in self.model.parameters() if p.requires_grad]
            for shadow, param in zip(self.shadow_params, params):
                shadow.sub_((1 - decay) * (shadow - param))

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def copy_to_model(self):
        # copy the shadow (ema) parameters to the model
        params = [p for p in self.model.parameters() if p.requires_grad]
        for shaddow, param in zip(self.shadow_params, params):
            param.data.copy_(shaddow.data)

    def backup(self):
        # Backup the current model parameters
        if len(self.backup_params) > 0:
            for p, b in zip(self.model.parameters(), self.backup_params):
                b.data.copy_(p.data)
        else:
            self.backup_params = [param.clone() for param in self.model.parameters()]

    def restore_to_model(self):
        # Restores the backed up parameters to the model.
        for param, backup in zip(self.model.parameters(), self.backup_params):
            param.data.copy_(backup.data)

class CLIPMidlleFeutures(nn.Module):
    def __init__(self, device, layer):
        super().__init__()
        self.device = device
        self.clip_model, clip_preprocess = clip.load("RN101", device=device, jit=False)
        # Freeze the CLIP model parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.visual_model = self.clip_model.visual
        layers = list(self.visual_model.children())
        self.init_layers = torch.nn.Sequential(*layers[:8])
        self.layer1 = layers[8]
        self.layer2 = layers[9]
        self.layer3 = layers[10]
        self.layer4 = layers[11]
        self.att_pool2d = layers[12]

       
        self.middle_layer_index = layer 
        # clip normalization
        self.normalize_transform = transforms.Compose([
            clip_preprocess.transforms[0],  # Resize
            clip_preprocess.transforms[1],  # CenterCrop
            clip_preprocess.transforms[-1],  # Normalize
        ]) 

        self.transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    def forward_inspection_clip_resnet(self, x):
        def stem(m, x):
            for conv, bn in [(m.conv1, m.bn1), (m.conv2, m.bn2), (m.conv3, m.bn3)]:
                x = m.relu(bn(conv(x)))
            x = m.avgpool(x)
            return x

        x = x.type(self.visual_model.conv1.weight.dtype)
        x = stem(self.visual_model, x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        y = self.att_pool2d(x4)
        return y, [x, x1, x2, x3, x4]

    def get_clip_features_from_middle_layer(self, images):
        images = torch.stack([self.normalize_transform(img) for img in images]).to(self.device)
        fc_features, features_list = self.forward_inspection_clip_resnet(images)
        if self.middle_layer_index<=4:
            return features_list[self.middle_layer_index]
        else:
            return fc_features
    
    def image_preprocessing(self,image):
        image=image.convert("RGB")
        image = self.transform(image) 
        image = image.to(self.device)
        image=image.unsqueeze(0)
        return image
    
    def forward(self, x):
        x= self.image_preprocessing(x)
        with torch.no_grad():
            features = self.get_clip_features_from_middle_layer(x)
        features = features.to(torch.float32)  
        return features[0]
    
class SwiftSketch(nn.Module):
    def __init__(self,image_features_type= "CLIPMiddle_layer4",
                 latent_dim=256, ff_size=1024, num_layers=8, num_heads=4, dropout=0.1,
                 activation="gelu", normalize_model_output=0, 
                 cond_mode="no_cond", cond_mask_prob=0, arch='trans_dec',  emb_trans_dec=0, scaling_factor=2):
        super().__init__()

        print(f'initial SwiftSketch model', flush=True)

        self.arch= arch
        self.ncpoints = 4 #control points
        self.nfeats = 2 #x,y
        
        self.input_feats_dim = self.ncpoints * self.nfeats
        self.output_feats_dim= self.ncpoints * self.nfeats

        self.latent_dim = latent_dim
        self.image_features_dim = get_features_dim(image_features_type)

        self.ff_size = ff_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.activation = activation
    
        self.normalize_output = normalize_model_output
        self.scaling_factor= scaling_factor
        self.cond_mode = cond_mode
        self.cond_mask_prob = cond_mask_prob

        self.input_process = InputProcess( self.input_feats_dim , self.latent_dim) #define linear layer 
        self.sequence_pos_encoder = PositionalEncoding(self.latent_dim, self.dropout)
        self.emb_trans_dec = emb_trans_dec
        
        if self.arch == 'trans_enc':
            seqTransEncoderLayer = nn.TransformerEncoderLayer(d_model=self.latent_dim,
                                                                nhead=self.num_heads,
                                                                dim_feedforward=self.ff_size,
                                                                dropout=self.dropout,
                                                                activation=self.activation)

            self.seqTransEncoder = nn.TransformerEncoder(seqTransEncoderLayer,
                                                            num_layers=self.num_layers)

        elif self.arch == 'trans_dec':
            seqTransDecoderLayer = nn.TransformerDecoderLayer(d_model=self.latent_dim,
                                                              nhead=self.num_heads,
                                                              dim_feedforward=self.ff_size,
                                                              dropout=self.dropout,
                                                              activation=activation)

            self.seqTransDecoder = nn.TransformerDecoder(seqTransDecoderLayer,
                                                         num_layers=self.num_layers) 

        else:
            raise ValueError('Please choose correct architecture [trans_enc, trans_dec]')
                                                   
        

        self.embed_timestep = TimestepEmbedder(self.latent_dim, self.sequence_pos_encoder)

        if self.cond_mode != 'no_cond': #cond_mode = 'image'
            if self.arch == 'trans_enc' or (self.arch == 'trans_dec' and self.emb_trans_dec):
                self.embed_image = embed_image(self.image_features_dim, self.latent_dim,  cross_attention=False)
            if self.arch == 'trans_dec':
                self.embed_image_ca = embed_image(self.image_features_dim, self.latent_dim, cross_attention=True)
        

        self.output_process = OutputProcess(self.output_feats_dim, self.latent_dim, self.ncpoints,
                                            self.nfeats,self.normalize_output, self.scaling_factor) #define linear layer

       
    def parameters(self):
        return [p for name, p in self.named_parameters() if not name.startswith('clip_model.')]


    def mask_cond(self, cond, force_mask=False): #for cfg
        bs = cond.shape[0]
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_mask_prob > 0.: 
            mask = torch.bernoulli(torch.ones(bs, device=cond.device) * self.cond_mask_prob).view(bs, 1,1,1)  # 1-> use null_cond, 0-> use real cond
            return cond * (1. - mask)
        else:
            return cond



    def forward(self, x, timesteps, image_features=None, uncond=False, scale=None):
        """
        x: [batch_size, nstrokes, ncpoints, nfeats], denoted x_t in the paper
        timesteps: [batch_size] (int)
        """
        x = self.input_process(x) #linear layer + reshape  [nstrokes, bs, d]
        emb = self.embed_timestep(timesteps)  # [1,bs, d]

        force_mask = uncond #for cfg 

        # create condition embed 

        if 'image' in self.cond_mode:
            enc_image= image_features
            if self.arch == 'trans_enc' or (self.arch == 'trans_dec' and self.emb_trans_dec):
                condition_emb= self.embed_image(self.mask_cond(enc_image, force_mask=force_mask)) #(BS, 512)
                # adding the image embed to the timestep embed
                emb += condition_emb  #[1, bs,d]

            if self.arch == 'trans_dec':
                condition_emb_ca= self.embed_image_ca(self.mask_cond(enc_image, force_mask=force_mask)) #(196, BS, 512)
                # adding the image embed to the timestep embed
                emb_ca = emb + condition_emb_ca  #[196, bs,d]

         
        if self.arch == 'trans_enc':
            # concatenate the conditions embed to the preprocessed input points 
            xseq = torch.cat((emb, x), axis=0)  # [nstrokes+1, bs, d]
            #PE
            xseq = self.sequence_pos_encoder(xseq)  # [nstrokes+1, bs, d] 
            output = self.seqTransEncoder(xseq)[1:]    # [nstrokes, bs, d]


        elif self.arch == 'trans_dec':
            if self.emb_trans_dec:
                xseq = torch.cat((emb, x), axis=0)  # [nstrokes+1, bs, d]
            else:
                xseq = x #[nstrokes, bs, d]
            xseq = self.sequence_pos_encoder(xseq)  # [nstrokes+1, bs, d]  or # [nstrokes, bs, d]
            if self.emb_trans_dec:
                output = self.seqTransDecoder(tgt=xseq, memory=emb_ca)[1:] # [seqlen, bs, d]  
            else:
                output = self.seqTransDecoder(tgt=xseq, memory=emb_ca)

        output = self.output_process(output)  # [bs, ncpoints, nfeats, nstrokes]
        return output