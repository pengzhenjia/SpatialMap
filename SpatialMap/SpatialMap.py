import torch
import torch.optim as optim
from torch import nn
import numpy as np
import torch.nn.functional as F
from torch_geometric.data import Data
from torch.utils.data import DataLoader
from torch_geometric.loader import ClusterData, ClusterLoader

from .preprocess import *
from .utils import *
from .model import *
from .config import CONFIG



class SpatialMap():
    def __init__(self,
        sc_file,
        srt_file,
        task='annotation',
        device=torch.device('cpu'),
        lr1=None,
        lr2=None,
        epochs1=None,
        epochs2=None,
        seed=None,
        Kn=None,
        gamma=None,
        hidden_dims=None,
        embedding_dims=None,
        batch_size1=None,
        batch_size2=None,
        weight_dict=None,
        alpha=None,
        beta=None,
        num_parts=None,
        spatial=None,
        new_rate=None,
        lr3=None,
        epochs3=None,
        ):
        '''

        Parameters
        ----------
        sc_file (path, required): Path of an AnnData object of reference single cell dataset.

        srt_file (path, required): Path of an AnnData object of target spatial transcriptomics dataset.

        task (string, optional): 'annotation', 'novel' (new cell type discovery), 'malignant' (malignant cell identification) or 'cross_omics' (cross-omics annotation). The default is 'annotation'.
            # Notice: for 'malignant', both datasets are library-size normalized, log-transformed and standardized per gene and per cell. Other tasks standardize each cell.
            # Notice: every parameter left as None takes its value from CONFIG[task] in config.py

        device (string, optional): Device for running SpatialMap model. The default is 'cpu'.

        lr1 (float, optional): Learning rate in the pretrain stage. The default is 1e-4.

        lr2 (float, optional): Learning rate in the annotation stage. The default is 1e-4.

        epochs1 (int, optional): Training epochs in the pretrain stage. The default is 30.

        epochs2 (int, optional): Training epochs in the annotation stage. The default is 100.

        seed (int, optional): Random seed to fix model initialization. The default is 2024.

        Kn (int, optional): The K used for constructed KNN spatial graph. The default is 3.

        gamma (float, optional): Control the relative loss for well-classified samples. The default is 2.0. 
        
        hidden_dims (list, optional): List of dimensions of latent vectors in Encoder and Decoder. The length is the number of layers. The default ('annotation') depends on the number of genes: [256,128] for fewer than 200, [512,256] for 200-800, [1024,512] for more than 800 (other tasks: [512,256]).
        
        embedding_dims (list, optional): List of dimensions of latent vectors in GNN-Encoder. The length is the number of layers. The default is [128].
        
        batch_size1 (int, optional): Batch size in pretrain stage. The default ('annotation') is 512 for references with fewer than 15,000 cells, otherwise 2048 (other tasks: 2048).

        batch_size2 (int, optional): Batch size in annotation stage when 'spatial==False'. The default is 2048.
        
        weight_dict (dict, optional): Specify the loss weight for each cell type during the pre-training process. The larger the weight, the more attention model pays to that type. It is recommended to reasonably increase the weight of rare cells to facilitate identification {'type1': 2, 'type2': 3, ... }. The default is None, that is, 1 for all types. 

        alpha (float, optional): Weight of reconstruction loss in pretrain stage. The default ('annotation') is 10.0 for more than 800 genes, otherwise 2.0 (other tasks: see config.py).
        
        beta (float, optional): Ratio of pseudo-labeled cells to the total number of cells for each predicted cell type. The default is 0.3.
        
        num_parts (int, optional): The number of ClusterData partitions. The default ('annotation') is 100 for targets with more than 200,000 cells, otherwise 10 (other tasks: 10).

        spatial (bool, optional): Whether to build the KNN spatial graph and use the GNN in annotation stage. False for targets without spatial coordinates. The default is True ('cross_omics': False).

        
        
        ## new type discovery (task='novel')
            # Notice: Training GAN is unstable and highly dependent on hyperparameter choices, architecture design, and training strategies

        new_rate (float, optional): Ratio of pseudo-labeled new cell types over the total number of cells in the target data. Only used when 'task==novel'. The default is 0.03.

        lr3 (float, optional): Learning rate for training GAN model. Only used when 'task==novel'. The default is 1e-4.
        
        epochs3 (int, optional): Training epochs for GAN model. Only used when 'task==novel'. The default is 100.




        Return
        -------
        The cell type annotation of target data ('malignant': the malignant score of each cell).

        '''
        if task not in CONFIG:
            raise ValueError(f"task should be one of {list(CONFIG)}")
            
        params=dict(CONFIG[task])
        for key, value in dict(lr1=lr1, lr2=lr2, epochs1=epochs1, epochs2=epochs2, seed=seed, Kn=Kn, gamma=gamma,
                               hidden_dims=hidden_dims, embedding_dims=embedding_dims, batch_size1=batch_size1,
                               batch_size2=batch_size2, weight_dict=weight_dict, alpha=alpha, beta=beta,
                               num_parts=num_parts, spatial=spatial,
                               new_rate=new_rate, lr3=lr3, epochs3=epochs3).items():
            if value is not None:
                params[key]=value
        
        self.sc_file=sc_file
        self.srt_file=srt_file
        self.task=task
        self.device=device
        for key, value in params.items():
            setattr(self, key, value)
        self.new=task=='novel'
        self.binary=task=='malignant'
        self.weight=None
        
        
        #preprocess and load datasets
        self.sc_x, self.sc_y, self.srt_x, self.srt_edges, self.cell_type_dict, self.inverse_dict = load_data(sc_file,srt_file,Kn=self.Kn,spatial=self.spatial,binary=self.binary)
        
        if self.binary:
            if len(self.cell_type_dict)!=2 or True not in self.cell_type_dict:
                raise ValueError(f"task 'malignant' needs reference labels True (malignant) and False, found {list(self.cell_type_dict)}")
            self.sc_y=(self.sc_y==self.cell_type_dict[True]).astype(int)
        
        num_classes = 1 if self.binary else len(self.cell_type_dict)
        self.num_classes=num_classes
        self.input_dim = self.sc_x.shape[1]
        
        if self.hidden_dims is None:
            self.hidden_dims=[256,128] if self.input_dim<200 else [512,256] if self.input_dim<=800 else [1024,512]
        if self.alpha is None:
            self.alpha=10.0 if self.input_dim>800 else 2.0
        if self.batch_size1 is None:
            self.batch_size1=512 if len(self.sc_x)<15000 else 2048
        if self.num_parts is None:
            self.num_parts=100 if len(self.srt_x)>200000 else 10
        
        
    def pretrain(self):
        #fix random seed
        setup_seed(self.seed)
        
        if self.weight_dict:
            self.weight = torch.tensor([self.weight_dict.get(self.inverse_dict[i], 1.0) for i in range(len(self.inverse_dict))],dtype=torch.float32)
    
        criterion = FocalLoss(gamma=self.gamma, weight=self.weight)
        
        self.model1 = Pretrain_model(self.input_dim, self.hidden_dims, self.num_classes)
        
        optimizer = optim.Adam(self.model1.parameters(), lr=self.lr1)
        
        dataset = SingleCellDataset(self.sc_x, self.sc_y)

        dataloader = DataLoader(dataset, batch_size=self.batch_size1, shuffle=True)

        self.model1.to(self.device)
        

        for epoch in range(self.epochs1):
            self.model1.train()
            
            all_loss=0
            all_cls_loss=0
            all_rec_loss=0
            all_pre=[]
            all_label=[]
            
            for batch_idx,(x,y) in enumerate(dataloader):

                x = x.clone().detach().to(torch.float32).to(self.device)
                y = y.clone().detach().to(torch.float32 if self.binary else torch.long).to(self.device)

                z, class_logits, recon_x = self.model1(x)

                if self.binary:
                    class_prob = torch.sigmoid(class_logits).squeeze(-1)
                    class_loss = F.binary_cross_entropy(class_prob, y)
                else:
                    class_loss = criterion(class_logits, y)

                recon_loss = F.mse_loss(x, recon_x)*self.alpha

                loss=class_loss+recon_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if self.binary:
                    all_pre.append((class_prob>=0.5).long().cpu().detach().numpy())
                else:
                    all_pre.append(torch.argmax(class_logits, dim=1).cpu().detach().numpy())
                all_label.append(y.cpu().detach().numpy())
                
                all_loss+=loss.item()
                all_cls_loss+=class_loss.item()
                all_rec_loss+=recon_loss.item()

            predictions = np.concatenate(all_pre)
            label=np.concatenate(all_label)
            acc=((predictions==label).sum()/len(predictions))

            print(f'Epoch {epoch+1}, Loss: {all_loss/(batch_idx+1):.4f},  CLSLoss: {all_cls_loss/(batch_idx+1):.4f}, RECLoss: {all_rec_loss/(batch_idx+1):.4f}, Train_acc: {acc:.4f}')
           
            
    def pretrain_GAN(self):
        
        setup_seed(self.seed)
        
        self.generator = Generator(self.input_dim).to(self.device)
        
        self.discriminator = Discriminator(self.input_dim).to(self.device)
        
        initialize_weights(self.generator)
        initialize_weights(self.discriminator)
        
        optimizer_D = optim.Adam(self.discriminator.parameters(), lr=self.lr3, betas=(0.5, 0.999))
        optimizer_G = optim.Adam(self.generator.parameters(), lr=self.lr3, betas=(0.5, 0.999))
        
        bce_loss = nn.BCELoss()
        
        patience = 10
        cycle = 3
        best_loss=float('inf')
        loss1=[]
        loss2=[]
        loss3=[]
        all_auroc=[]

        for epoch in range(self.epochs3):


            self.generator.train()
            self.discriminator.train()


            for _ in range(2):
                x = torch.tensor(self.sc_x).to(torch.float32).to(self.device)

                noise=torch.randn(self.sc_x.shape).to(self.device)
                x_noise = noise + 0.1 * torch.randn_like(noise).to(self.device)

                x_fake=self.generator(x_noise)

                dis_real=self.discriminator(x).view(-1)
                dis_fake=self.discriminator(x_fake).view(-1)
                
                loss_dis = bce_loss(dis_real, torch.ones(dis_real.shape).to(self.device))+bce_loss(dis_fake, torch.zeros(dis_fake.shape).to(self.device))
                
                optimizer_D.zero_grad()
                loss_dis.backward()
                optimizer_D.step()
                loss1.append(loss_dis.item())

            for _ in range(1):
                noise=torch.randn(self.sc_x.shape).to(self.device)
                x_noise = noise + 0.1 * torch.randn_like(noise).to(self.device)
                
                x_fake=self.generator(x_noise)
                dis_fake=self.discriminator(x_fake).view(-1)

                loss_g=bce_loss(dis_fake,torch.ones(dis_fake.shape).to(self.device))

                optimizer_G.zero_grad()
                loss_g.backward()
                optimizer_G.step()
                loss2.append(loss_g.item())
                
#             if (epoch+1)%10==0:
#                 print(f'Epoch {epoch+1}, Loss D: {loss_dis.item():.4f}, Loss G: {loss_g.item():.4f}')
        print('finished')

        
        
    def pseudo_label(self):
       
        self.model1.eval()
        
        if self.binary:
            target_loader = DataLoader(SingleCellDataset(self.srt_x, np.arange(len(self.srt_x))), batch_size=self.batch_size1, shuffle=False)
            scores = []
            with torch.no_grad():
                for x, _ in target_loader:
                    x = x.clone().detach().to(torch.float32).to(self.device)
                    _, class_logits, _ = self.model1(x)
                    scores.append(torch.sigmoid(class_logits).squeeze(-1))
            self.pretrain_score = torch.cat(scores, dim=0).cpu().numpy().flatten()
            
            num_samples = int(len(self.pretrain_score) * self.beta)
            highest_indices = np.argsort(-self.pretrain_score)[:num_samples]
            lowest_indices = np.argsort(self.pretrain_score)[:num_samples]
            
            self.pseudo_labels=np.full(len(self.srt_x), -1)
            self.pseudo_labels[lowest_indices]=0
            self.pseudo_labels[highest_indices]=1
            self.pseudo_mask=self.pseudo_labels>-1
            
            return self.pseudo_labels, self.pseudo_mask
        
        x = torch.tensor(self.srt_x, dtype=torch.float32).to(self.device)
        z, class_logits,_ = self.model1(x)
        
        class_probs=torch.nn.Softmax(dim=1)(class_logits).cpu().detach().numpy()
        
        # gain the biggest score and label of each sample
        max_probs = np.max(class_probs, axis=1)
        pred_labels = np.argmax(class_probs, axis=1)

        pseudo_label_indices = []

        unique_labels = np.unique(pred_labels)

        for label in unique_labels:

            label_indices = np.where(pred_labels == label)[0]

            label_probs = max_probs[label_indices]

            sorted_indices = np.argsort(label_probs)[::-1]
            cutoff_index = int(len(sorted_indices) * self.beta)
            selected_label_indices = label_indices[sorted_indices[:cutoff_index]]

            pseudo_label_indices.extend(selected_label_indices)

        pseudo_label_indices = np.array(pseudo_label_indices)
        
        if not self.new:
            
            self.pseudo_labels=np.full(len(self.srt_x), -1)
            self.pseudo_labels[pseudo_label_indices]=pred_labels[pseudo_label_indices]
            self.pseudo_mask=self.pseudo_labels>-1
            
        else:
            # select new type
            self.discriminator.eval()
            prob_known = self.discriminator(torch.tensor(self.srt_x).to(torch.float32).to(self.device)).flatten().cpu().detach()
            prob_new = -prob_known
            _, selected_new_indices = torch.topk(prob_new, int(self.new_rate*len(self.srt_x)))

            self.pseudo_labels=np.full(len(self.srt_x), -1)
            self.pseudo_labels[selected_new_indices]=self.num_classes
            self.pseudo_labels[pseudo_label_indices]=pred_labels[pseudo_label_indices]
            self.pseudo_mask=self.pseudo_labels>-1
        
        return self.pseudo_labels, self.pseudo_mask
        
        
    def annotate(self):
        #fix random seed
        setup_seed(self.seed)
        
        if self.spatial:
            target_data = Data(x=torch.FloatTensor(self.srt_x), edge_index=torch.LongTensor(self.srt_edges).T, y=torch.LongTensor(self.pseudo_labels))
            target_data.pseudo_mask=torch.BoolTensor(self.pseudo_mask)
            target_data.index=torch.LongTensor(list(range(len(self.srt_x))))

            target_dataset = ClusterData(target_data, num_parts=self.num_parts, recursive=False)
            target_loader = ClusterLoader(target_dataset, batch_size=1, shuffle=True, num_workers=0)
            pseudo_labels, pseudo_mask = None, None
        else:
            target_dataset = SingleCellDataset(torch.FloatTensor(self.srt_x), torch.LongTensor(list(range(len(self.srt_x)))))
            target_loader = DataLoader(target_dataset, batch_size=self.batch_size2, shuffle=True)
            pseudo_labels = torch.LongTensor(self.pseudo_labels)
            pseudo_mask = torch.BoolTensor(self.pseudo_mask)
        
        annotation_model = Annotation_model if self.spatial else Annotation_mlp
        if not self.new:
            self.model2=annotation_model(self.input_dim, self.embedding_dims, self.num_classes).to(self.device)
        else:
            self.model2=annotation_model(self.input_dim, self.embedding_dims, self.num_classes+1).to(self.device)

        loss_CSL = nn.BCEWithLogitsLoss()
        criterion = nn.CrossEntropyLoss()
        
        optimizer = torch.optim.Adam(self.model2.parameters(),lr=self.lr2)

        for epoch in range(self.epochs2): 
            self.model2.train()
            
            sum_loss=0
            
            for batch_idx, data in enumerate(target_loader):
                x, edge_index, y, pseudo_mask_batch, _ = self.unpack(data, pseudo_labels, pseudo_mask)

                clas= self.model2(x, edge_index) if self.spatial else self.model2(x)

                if self.binary:
                    loss_cls = F.binary_cross_entropy(torch.sigmoid(clas).squeeze(-1)[pseudo_mask_batch], y[pseudo_mask_batch].float())
                else:
                    loss_cls = criterion(clas[pseudo_mask_batch], y[pseudo_mask_batch])


                optimizer.zero_grad()
                loss_cls.backward() 
                optimizer.step()

                sum_loss += loss_cls.item()

            self.model2.eval()
            
            all_clas=[]
            all_index=[]
            
            for batch_idx, data in enumerate(target_loader):
                x, edge_index, _, _, index = self.unpack(data, pseudo_labels, pseudo_mask)

                clas= self.model2(x, edge_index) if self.spatial else self.model2(x)
                if self.binary:
                    clas = torch.sigmoid(clas)
                
                all_clas.append(clas.cpu().detach().numpy())
                all_index.append(index.cpu().detach().numpy())
                
            all_clas=np.concatenate(all_clas)
            annotation = all_clas.argmax(axis=1)
            
            print(f'Epoch {epoch+1}, Loss: {sum_loss / (batch_idx + 1):.4f}')
            
        all_index=np.concatenate(all_index)
        sorted_indices = np.argsort(all_index)
        
        if self.binary:
            self.annotation = all_clas[sorted_indices].ravel()
        elif not self.new:
            self.annotation=[self.inverse_dict[p] for p in annotation[sorted_indices]]
        else:
            self.inverse_dict[self.num_classes]='new'
            self.annotation=[self.inverse_dict[p] for p in annotation[sorted_indices]]
        
        return self.annotation
    
    
    def unpack(self, data, pseudo_labels=None, pseudo_mask=None):
        if self.spatial:
            data=data.to(self.device)
            return data.x, data.edge_index, data.y, data.pseudo_mask, data.index
        x, index = data
        return x.to(self.device), None, pseudo_labels[index].to(self.device), pseudo_mask[index].to(self.device), index
    
    
    def run(self):
        self.pretrain()
        if self.new:
            self.pretrain_GAN()
        self.pseudo_label()
        return self.annotate()
