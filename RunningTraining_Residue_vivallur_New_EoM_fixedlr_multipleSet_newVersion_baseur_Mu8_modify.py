# -*- coding: utf-8 -*-
"""
Created on Fri Feb  7 09:08:27 2025

@author: 2919781
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Nov  6 10:24:15 2024

@author: 12237
"""

    #%%
 


import sys
 
from scipy.io import loadmat
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import fsolve, root
import random
import itertools
from torch.utils.data import DataLoader, TensorDataset
from itertools import cycle
import math
from scipy.stats import qmc

  

# Eqs parameters
  
# reproducible
torch.manual_seed(1234)  
np.random.seed(1234)

DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 
print(DEVICE)
# CUDA support 
 
from scipy.interpolate import Rbf

class CustomedNet_update_trainingwithClosure_noBC():
    def __init__(self, equationMatrixFile=None, TimeseriesFile=None, \
                 Ntraining_Sample=None, NResi_Sample=None, \
                 weight1=None,  weight2x=None,  weight2y=None):
        
        eqsdata = np.load(equationMatrixFile)
        
        self.Mu = eqsdata['Mu']
        self.Mp = eqsdata['Mp']
        
        dataT = loadmat(TimeseriesFile) 
 
        
        Parameter_span0 = dataT['param_span_1ur_New2']
        Ur_input = Parameter_span0[-1,0]
        self.Ur_param_values = np.array([Ur_input])
        selectlargetimespanindex=np.arange(0,len(dataT['param_span_1ur_New2'][0,:]),5)       
        Parameter_span = Parameter_span0[:,selectlargetimespanindex]        
        Parameterlength = int(len(Parameter_span[0,:])/len(self.Ur_param_values))        
        random_sets = [((qmc.LatinHypercube(d=1).random(n=Ntraining_Sample))* Parameterlength).flatten().astype(int) for _ in range(len(self.Ur_param_values))]

        # Reconnect into a long array with the multiplier applied
        long_array = []
        multiplier = Parameterlength
        for i, random_set in enumerate(random_sets):
            offset = multiplier * i   # Calculate the offset for this set
            long_array.extend([x + offset for x in random_set])

 
        self.SampleIndex         =   long_array
          
        self.Parameter_Labeled            =   Parameter_span[0,self.SampleIndex].T[:,None]
        ProjectTimeseries_U_labeled       =   dataT['ProjectTimeseries_U_1ur_New2'][0:self.Mu,selectlargetimespanindex[self.SampleIndex]]
        ProjectTimeseries_P_labeled       =   dataT['ProjectTimeseries_P_1ur_New2'][0:self.Mp,selectlargetimespanindex[self.SampleIndex]]
        
        Timeseries_eta_labeled       =   dataT['eta_1ur_New2'][0:2,selectlargetimespanindex[self.SampleIndex]] 
        
        ProjectTimeseries_Residue_labeled =   dataT['ProjectTimeseries_Residue_1ur_New2'][0:self.Mu,selectlargetimespanindex[self.SampleIndex]]
         
        
        m,Nt= dataT['ProjectTimeseries_U_1ur_New2'].shape
        
        self.lb   = torch.tensor(Parameter_span[0,0].T).float().to(DEVICE) 
        self.ub   = torch.tensor(Parameter_span[0,-1].T).float().to(DEVICE) 

        
        self.proj_std     =  torch.tensor( np.hstack((dataT['projU_std'][0:self.Mu,0],dataT['projP_std'][0:self.Mp,0],dataT['projR_std'][0:self.Mu,0],dataT['projS_std'][0:2,0]) )   ).float().to(DEVICE)
        self.proj_mean    =  torch.tensor( np.hstack((dataT['projU_mean'][0:self.Mu,0],dataT['projP_mean'][0:self.Mp,0],dataT['projR_mean'][0:self.Mu,0],dataT['projS_mean'][0:2,0]) )   ).float().to(DEVICE)
          
        self.labeled_inputs  = torch.tensor( self.Parameter_Labeled ).float().to(DEVICE)
        self.labeled_outputs = torch.tensor( np.hstack(( np.hstack((np.hstack((ProjectTimeseries_U_labeled.T,ProjectTimeseries_P_labeled.T)),ProjectTimeseries_Residue_labeled.T)), Timeseries_eta_labeled.T))             ).float().to(DEVICE)
    
        
        self.Aeqs              =  torch.tensor(  eqsdata['Aeqs']  ).float().to(DEVICE)
        self.Apeqs             =  torch.tensor(  eqsdata['Apeqs']  ).float().to(DEVICE)
        self.Apeqs_div         =  torch.tensor(  eqsdata['Apeqs_div']  ).float().to(DEVICE)
        
        self.Bp_eqs            =  torch.tensor(  eqsdata['Bp_eqs']  ).float().to(DEVICE)
        self.Bp_eqs_div        =  torch.tensor(  eqsdata['Bp_eqs_div']  ).float().to(DEVICE)
          
        self.Bpforu_eqs        =  torch.tensor(  eqsdata['Bpforu_eqs']  ).float().to(DEVICE)
        self.Bu_U0_eqs         =  torch.tensor(  eqsdata['Bu_U0_eqs']  ).float().to(DEVICE)
        self.Bu_nu_eqs         =  torch.tensor(  eqsdata['Bu_nu_eqs']  ).float().to(DEVICE)
        
        
        
        self.Cp1_eqs           =  torch.tensor(  eqsdata['Cp1_eqs']  ).float().to(DEVICE)
        self.Cp1_eqs_div       =  torch.tensor(  eqsdata['Cp1_eqs_div']  ).float().to(DEVICE)
        self.Cp2_eqs           =  torch.tensor(  eqsdata['Cp2_eqs']  ).float().to(DEVICE)
        self.Cp2_eqs_new       =  torch.tensor(  eqsdata['Cp2_eqs_new']  ).float().to(DEVICE)
        
        self.Cpforu_eqs        =  torch.tensor(  eqsdata['Cpforu_eqs']  ).float().to(DEVICE)
        self.Cu_U0_eqs         =  torch.tensor(  eqsdata['Cu_U0_eqs']  ).float().to(DEVICE)
        self.Cu_nu_eqs         =  torch.tensor(  eqsdata['Cu_nu_eqs']  ).float().to(DEVICE)
        self.Dp_eqs_new        =  torch.tensor(  eqsdata['Dp_eqs_new']  ).float().to(DEVICE)
        
        
        self.Cu_etaxtt_eqs        =  torch.tensor(  eqsdata['Cu_etaxtt_eqs']  ).float().to(DEVICE)
        self.Cu_etaytt_eqs        =  torch.tensor(  eqsdata['Cu_etaytt_eqs']  ).float().to(DEVICE)
        
        self.vxMode = torch.tensor(  eqsdata['vxMode']  ).float().to(DEVICE)
        self.pxMode = torch.tensor(  eqsdata['pxMode']  ).float().to(DEVICE)
        self.vyMode = torch.tensor(  eqsdata['vyMode']  ).float().to(DEVICE)
        self.pyMode = torch.tensor(  eqsdata['pyMode']  ).float().to(DEVICE)
        
        self.vx0= torch.tensor(  eqsdata['vx0']  ).float().to(DEVICE)
        self.px0= torch.tensor(  eqsdata['px0']  ).float().to(DEVICE)
        self.vy0= torch.tensor(  eqsdata['vy0']  ).float().to(DEVICE)
        self.py0= torch.tensor(  eqsdata['py0']  ).float().to(DEVICE)
        
        
        self.vx_movingBC = torch.tensor(  eqsdata['vx_movingBC']  ).float().to(DEVICE)
        self.vy_movingBC = torch.tensor(  eqsdata['vy_movingBC']  ).float().to(DEVICE)
        
        
        self.mse = nn.MSELoss() 
        self.lossfun = nn.MSELoss(reduction='mean')
         
        tResiSample = self.GenerateResiSample(Parameter_span[0,0],Parameter_span[0,-1],NResi_Sample)
        
        self.t_Resi_sample = torch.tensor(tResiSample, dtype=torch.float32, requires_grad=True).to(DEVICE)
        ####%%self.t_Resi_sample = torch.tensor(self.Time_Labeled, dtype=torch.float32, requires_grad=True)
        
        self.weight1 =  torch.tensor(weight1).float().to(DEVICE) 
        self.weight2x =  torch.tensor(weight2x).float().to(DEVICE) 
        self.weight2y =  torch.tensor(weight2y).float().to(DEVICE) 


        self.network()
        
        self.ls = 0
        self.eqls = 0
        self.valls = 0

        #iteration number
        self.iter = 0
        
        
        self.optimizer = torch.optim.Adam(itertools.chain(self.netuvp.parameters()), lr=1e-3)

        
          
        
    
    def u_net(self,x):
        x = (x-(self.ub+self.lb)/2)/(self.ub-self.lb)*2
        out = self.netuvp(x)
        out = out*self.proj_std + self.proj_mean
        return out


    def GenerateResiSample(self,lb,ub,NResi):
        tResiSample = (lhs(NResi,1))*(ub-lb) +lb
         
        segments = np.linspace(0, 1, len(self.Ur_param_values) + 1)  # 5 segments from 0 to 1

    # Map each tResiSample to the corresponding parameter based on the segment it falls into
         
        UrResiSample = lhs(NResi,1)
        ur_values    = UrResiSample*0.0
        
        for i in range(NResi):
            for j in range(len(segments) - 1):
                if ((UrResiSample[0,i]>=segments[j]) and (UrResiSample[0,i]<segments[j+1])):
                    ur_values[0,i] = self.Ur_param_values[j]
                  
        paramResiSample=tResiSample.T
         
        return paramResiSample
     
        
    def null(self,x):
        
        return torch.zeros((x.shape[0],1))   
     
    def network(self):
        
        NumNeuron=80

        self.netuvp = nn.Sequential(
            nn.Linear(1, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, 2*self.Mu+self.Mp+2))

        self.netuvp.to(DEVICE)
         
          
     
    def loss_NN(self, xlabel, ylabel):
        y_pred    = self.u_net(xlabel)
             
        loss_NN   = self.lossfun((ylabel - self.proj_mean)/self.proj_std, \
                                 (y_pred - self.proj_mean)/self.proj_std )
        return loss_NN
 
    
    def loss_Eqs(self,parameterinput,weight1=1,weight2x=1,weight2y=1):
        #lamda = self.u_net(x);
           
        t=parameterinput[:,0][:,None] 
        
        t.requires_grad_(True)
          
        lamda = self.u_net(t)
         
        Ur = self.Ur_param_values[0]
        D=1.0
        Uinf=1.0
        fn=Uinf/(D*Ur)      
        mratio=10
        L=0.1
        
        ForceRatio=mratio*math.pi/4*D*D*L
        Stiffness=4*math.pi*math.pi*fn*fn
         
          
        A = self.Aeqs  
        Bu = self.Bu_U0_eqs  + self.Bu_nu_eqs  
        Bpforu = self.Bpforu_eqs  
        Cu = self.Cu_nu_eqs  +self.Cu_U0_eqs 
        Cpforu= self.Cpforu_eqs 
       
        Ap = self.Apeqs    + self.Apeqs_div  
        Bp = self.Bp_eqs   + self.Bp_eqs_div  
        Dp = self.Dp_eqs_new  
        Cp1= self.Cp1_eqs +  self.Cp1_eqs_div  
        Cp2= self.Cp2_eqs_new  

        Cp1= self.Cp1_eqs  
        Cp2= self.Cp2_eqs_new                 
        
        Cu_etaxtt=self.Cu_etaxtt_eqs
        Cu_etaytt=self.Cu_etaytt_eqs
        
        vxMode= self.vxMode
        pxMode= self.pxMode
        vyMode= self.vyMode
        pyMode= self.pyMode
        
        vx0= self.vx0
        px0= self.px0
        vy0= self.vy0
        py0= self.py0
        
        vx_movingBC= self.vx_movingBC
        vy_movingBC= self.vy_movingBC

        dlamda   =torch.zeros_like(lamda[:,0:self.Mu])
        dxy      =torch.zeros_like(lamda[:,0:2])
        dxydt    =torch.zeros_like(lamda[:,0:2])
        dxydt2    =torch.zeros_like(lamda[:,0:2])
         
        for i in range(self.Mu):
            dlamda[:,i:i+1] = torch.autograd.grad(lamda[:,i:i+1], t, grad_outputs=torch.ones_like(lamda[:,i:i+1]), allow_unused=True, create_graph=True)[0]   
           
        for i in range(2):
            dxy[:,i:i+1] = torch.autograd.grad(lamda[:,2*self.Mu+self.Mp+i:2*self.Mu+self.Mp+i+1], t, grad_outputs=torch.ones_like(lamda[:,2*self.Mu+self.Mp+i:2*self.Mu+self.Mp+i+1]), allow_unused=True, create_graph=True)[0]   
            dxydt[:,i:i+1] = torch.autograd.grad(dxy[:,i:i+1], t, grad_outputs=torch.ones_like(dxy[:,i:i+1]), allow_unused=True, create_graph=True)[0]   
            dxydt2[:,i:i+1] = torch.autograd.grad(dxydt[:,i:i+1], t, grad_outputs=torch.ones_like(dxydt[:,i:i+1]), allow_unused=True, create_graph=True)[0]   
        
            
        # for i in range(self.Mu):
        #     lamda_i = lamda[:, i:i+1].squeeze()
        #     grad_outputs = torch.ones_like(lamda_i)
        #     dlamda_i = torch.autograd.grad(lamda_i, t, grad_outputs=grad_outputs, allow_unused=True, create_graph=True)[0]
        #     dlamda[:, i:i+1] = dlamda_i.unsqueeze(1)
        
        # for i in range(2):
        #     dxy_i = lamda[:, 2*self.Mu+self.Mp+i:2*self.Mu+self.Mp+i+1].squeeze()
        #     grad_outputs = torch.ones_like(dxy_i)
        #     dxy_i_grad = torch.autograd.grad(dxy_i, t, grad_outputs=grad_outputs, allow_unused=True, create_graph=True)[0]
        #     dxy[:, i:i+1] = dxy_i_grad.unsqueeze(1)
            
        #     dxydt_i = dxy[:, i:i+1].squeeze()
        #     grad_outputs = torch.ones_like(dxydt_i)
        #     dxydt_i_grad = torch.autograd.grad(dxydt_i, t, grad_outputs=grad_outputs, allow_unused=True, create_graph=True)[0]
        #     dxydt[:, i:i+1] = dxydt_i_grad.unsqueeze(1)
            
        #     dxydt2_i = dxydt[:, i:i+1].squeeze()
        #     grad_outputs = torch.ones_like(dxydt2_i)
        #     dxydt2_i_grad = torch.autograd.grad(dxydt2_i, t, grad_outputs=grad_outputs, allow_unused=True, create_graph=True)[0]
        #     dxydt2[:, i:i+1] = dxydt2_i_grad.unsqueeze(1)
    
    
        ########## nonlinear term for u #####################################
        
        fx_1   = torch.matmul(lamda[:,None,None,0:self.Mu], A)
        fx_1   = torch.matmul(fx_1,lamda[:,None,0:self.Mu,None])

        OnesMat = torch.ones([lamda.shape[0],1]).to(DEVICE)
          
        fx_1   = dlamda + fx_1.view(lamda.shape[0],self.Mu) + torch.matmul(Bpforu,lamda[:,self.Mu:self.Mu+self.Mp,None]).view(lamda.shape[0],self.Mu)  \
                        + torch.matmul(Bu,lamda[:,0:self.Mu,None]).view(lamda.shape[0],self.Mu) \
                        + torch.matmul(OnesMat,Cu)\
                        + torch.matmul(OnesMat,Cpforu) - lamda[:,self.Mu+self.Mp:2*self.Mu+self.Mp] \
                        + torch.matmul(dxydt2[:,0,None],Cu_etaxtt) \
                        + torch.matmul(dxydt2[:,1,None],Cu_etaytt)   
                   
        ########## nonlinear term for p #####################################
        
        fx_2   = torch.matmul(lamda[:,None,None,0:self.Mu], Ap)
        fx_2   = torch.matmul(fx_2,lamda[:,None,0:self.Mu,None])
        
        
        ########## including linear term for p #####################################
        
        fx_2  =  fx_2.view(lamda.shape[0],self.Mp)  + torch.matmul(Bp,lamda[:,0:self.Mu,None]).view(lamda.shape[0],self.Mp) \
                     + torch.matmul(Dp,lamda[:,self.Mu:self.Mu+self.Mp,None]).view(lamda.shape[0],self.Mp) \
                     + torch.matmul(OnesMat,Cp1)\
                     + torch.matmul(OnesMat,Cp2) 
                     
        ########## nonlinear term for p #####################################
        
        fx_3   = dxydt2[:,0] + Stiffness*dxy[:,0] - \
                 (torch.matmul(lamda[:,0:self.Mu],vxMode) + \
                  torch.matmul(lamda[:,self.Mu:self.Mu+self.Mp],pxMode) + \
                  px0 + vx0 - vx_movingBC * dxydt[:,0])/ForceRatio
                  
        fx_4   = dxydt2[:,1] + Stiffness*dxy[:,1] - \
                 (torch.matmul(lamda[:,0:self.Mu],vyMode) + \
                  torch.matmul(lamda[:,self.Mu:self.Mu+self.Mp],pyMode) + \
                  py0 + vy0 - vy_movingBC * dxydt[:,1])/ForceRatio
        
         
        return self.lossfun(weight1*fx_1,  torch.zeros_like(fx_1)) + self.lossfun(weight1*fx_2,  torch.zeros_like(fx_2)) + \
               self.lossfun(weight2x*fx_3,  torch.zeros_like(fx_3)) + self.lossfun(weight2y*fx_4,  torch.zeros_like(fx_4))

  

 
    def train(self):
          
        max_epochs = 50000  # Define the maximum number of epochs
        self.max_epochs = max_epochs
        tolerance = 1e-4    # Set the tolerance for early stopping
        batch_size_residual = 64  # Example larger batch size for residual data
        
        
        self.batch_size_residual = batch_size_residual 
        
        residual_dataset = TensorDataset(self.t_Resi_sample)
        residual_dataloader = DataLoader(residual_dataset, batch_size=batch_size_residual, shuffle=True)
         
        
        self.valls_loss_history = np.zeros((max_epochs, 1))
        self.eqls_loss_history = np.zeros((max_epochs, 1))
         
        
        clipping_active = []
# Training loop

    # Gradient control parameters
        max_grad_norm = 1.0  # Clipping threshold
        base_lr = 1e-3       # Initial learning rate
        min_lr = 1e-5        # Minimum learning rate
        lr_adjust_factor = 0.8  # How aggressively to adjust LR
    
    # Initialize adaptive learning rate
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = base_lr
    
    # Tracking variables
        grad_norm_history = []
        best_loss = float('inf')
        patience = 1000
        no_improve = 0
    
  
        for epoch in range(max_epochs):
   
            # Iterate over labeled data
            
            self.optimizer.zero_grad()

            labeled_predictions_predict_loss = self.loss_NN(self.labeled_inputs, self.labeled_outputs)
 
        # Now iterate over several residual batches for each labeled batch
        # Cycle through residuals multiple times if necessary
        
            residual_loss = 0.0
                
            for batch_residual_inputs, in residual_dataloader:

                batch_residual_inputs = batch_residual_inputs.to(DEVICE)
               
                fx_loss = self.loss_Eqs(batch_residual_inputs, self.weight1, self.weight2x, self.weight2y)
                residual_loss += fx_loss
                
            self.ls = residual_loss + labeled_predictions_predict_loss
            self.eqls =  residual_loss
            self.valls = labeled_predictions_predict_loss

         
            total_loss = residual_loss + labeled_predictions_predict_loss
            total_loss.backward(retain_graph=True)
            
        # ===== GRADIENT CLIPPING =====
            total_norm = torch.nn.utils.clip_grad_norm_(
                        self.netuvp.parameters(),
                        max_norm=max_grad_norm,
                        norm_type=2
                        )
        
        # Record if clipping occurred
        
            grad_norm_history.append(total_norm.item()) 
            
            
        # ================================================
        
        # ===== ADAPTIVE LEARNING RATE =====
            if epoch > 100:  # Wait for stable gradient estimates
                avg_grad_norm = np.mean(grad_norm_history[-100:])
                
                # Adjust LR based on gradient behavior
                if avg_grad_norm > 0.7 * max_grad_norm:  # Gradients too large
                    new_lr = max(min_lr, self.optimizer.param_groups[0]['lr'] * lr_adjust_factor)
                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = new_lr
                elif avg_grad_norm < 0.2 * max_grad_norm:  # Gradients too small
                    new_lr = min(base_lr, self.optimizer.param_groups[0]['lr'] / lr_adjust_factor)
                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = new_lr
        
        
        
            self.optimizer.step()
            
            # ===== EARLY STOPPING =====
            if total_loss.item() < best_loss:
                best_loss = total_loss.item()
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
             
            

        # ===== MONITORING =====
            if epoch % 1 == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                print(f'Epoch {epoch}: '
                      f'Loss = {total_loss.item():.4f}, '
                      f'GradNorm = {total_norm.item():.4f}, '
                      f'LR = {current_lr:.2e} '
                      f'{"(clipped)" if total_norm.item() > max_grad_norm else ""}')
        
    
                 
            self.valls_loss_history[epoch,0] = self.valls.cpu().detach().numpy()
            self.eqls_loss_history[epoch,0] =  self.eqls.cpu().detach().numpy()
 
            if total_loss.item() < tolerance:
                print(f"Early stopping at epoch {epoch} with loss {total_loss.item()}")
                break

        # Backpropagation and optimization step
         

#%%

from pyDOE import lhs 
 
import time


modelUr=5

NResi_Sample_array=[400]

Ntraining_Sample_array = [20,10]

weight1_array = [1]
weight2x = 0.01 
weight2y = 0.01


Mu_input=8
Mp_input=8



equationMatrixFile = 'POD_vivallur_withEoM_Coeffmatrix_Mu_'+str(Mu_input)+'_Mp_'+str(Mp_input)+'_newPPE.npz'
 
TimeseriesFile     = 'trainingTimeSeries_sameinit_viv1ur_'+str(modelUr)+'_New2_Mu_'+str(Mu_input)+'_Mp_'+str(Mp_input)+'.mat'
   

dataT = loadmat(TimeseriesFile) 
Parameter_span0 = dataT['param_span_1ur_New2']
Ur_input=Parameter_span0[-1,0]
 

 
 
for Ntraining_Sample in Ntraining_Sample_array:
    for NResi_Sample in NResi_Sample_array:
        for weight1 in weight1_array:
            
            start_time = time.time()
       
            pinn = CustomedNet_update_trainingwithClosure_noBC(equationMatrixFile,TimeseriesFile,Ntraining_Sample, NResi_Sample,weight1,weight2x,weight2y)
                
            pinn.train()
               
            Mu = pinn.Mu
            Mp = pinn.Mp
             
            modelname='viv_allurNewsameinit_'+'ur'+str(Ur_input)+'_newVesion_'+'EoM_NewwithResi'+'_SampleNum_'+str(Ntraining_Sample)+'_ResiSampleNum_'+str(NResi_Sample)+'_Mu_'+str(Mu)+'_Mp_'+str(Mp)+\
                '_ep'+str(pinn.max_epochs)+'_batch'+str(pinn.batch_size_residual)+'_weight1_'+str(weight1)+'_weight2x_'+str(weight2x)+'_weight2y_'+str(weight2y)+'Modify.pt'
            
            save_model = {
                'model_netuvp': pinn.netuvp.state_dict(),
                }
            torch.save(save_model, modelname) 
             
               
            historyname='viv_allurNew_'+'ur'+str(Ur_input)+'_newVesion_'+'_EoM_NewwithResiHistory'+'_SampleNum_'+str(Ntraining_Sample)+'_ResiSampleNum_'+str(NResi_Sample)+'_Mu_'+str(Mu)+'_Mp_'+str(Mp)+\
                 '_ep'+str(pinn.max_epochs)+'_batch'+str(pinn.batch_size_residual)+'_weight1_'+str(weight1)+'_weight2x_'+str(weight2x)+'_weight2y_'+str(weight2y)+'_Modify'
              
            np.savez(historyname,valls_loss_history=pinn.valls_loss_history,eqls_loss_history=pinn.eqls_loss_history,SampleIndex=pinn.SampleIndex)

            
            end_time = time.time()  # End timing
            elapsed_time = end_time - start_time

            print(f"Training took {elapsed_time:.2f} seconds with (NResi_Sample, Ntraining_Sample) = ({NResi_Sample}, {Ntraining_Sample})")

 