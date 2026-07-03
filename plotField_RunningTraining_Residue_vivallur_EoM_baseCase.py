
import sys
 
from scipy.io import loadmat
import numpy as np
from numpy import *
import torch
import torch.nn as nn
from scipy.optimize import fsolve, root
import random
import itertools
from torch.utils.data import DataLoader, TensorDataset
from itertools import cycle
   
from matplotlib import pyplot as plt
import matplotlib.animation as animation

import Ofpp 

from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable


from pyDOE import lhs 
# Eqs parameters
  
# reproducible
torch.manual_seed(1234)  
np.random.seed(1234)
  
         
Mu_input            =   16
Mp_input            =   16
max_epochs          =   50000

batch_size_residual =   64


modelUr=5.0
newUr=5

equationMatrixFile = 'POD_vivallur_withEoM_Coeffmatrix_Mu_'+str(Mu_input)+'_Mp_'+str(Mp_input)+'_newPPE.npz'
TimeseriesFile     = 'trainingTimeSeries_sameinit_viv1ur_'+str(newUr)+'_New2_Mu_'+str(Mu_input)+'_Mp_'+str(Mp_input)+'.mat'
Orgmodelname = 'savedmodel/viv_allurNewsameinit_ur'+str(modelUr)+'_V2_EoM_NewwithResi_SampleNum_40_ResiSampleNum_400_Mu_16_Mp_16_ep50000_batch64_weight1_1_weight2x_0.01_weight2y_0.1.pt'  
  

NResi_Sample = 400
Ntraining_Sample = 40
weight1 = 1
weight2x = 0.01
weight2y = 0.1
    
dataT = loadmat(TimeseriesFile)
         
Tlower=dataT['param_span_1ur_New2'][0,0]
Tupper=dataT['param_span_1ur_New2'][0,-1]

tmarray_span   =    np.arange(Tlower,Tupper,0.1)
t_test         =    np.ones((1, 1))
ur_test         =    np.ones((1, 1)) 

 
    
pinn = CustomedNet_update_trainingwithClosure_noBC(equationMatrixFile,TimeseriesFile,\
                                                             Ntraining_Sample, NResi_Sample,\
                                                             weight1,weight2x,weight2y)
     
     
  
ResultDir='savedmodel/'
modelname=ResultDir+'viv_allurNewsameinit_ur'+str(modelUr)+'_V2_EoM_NewwithResi'+'_SampleNum_'+str(Ntraining_Sample)+\
          '_ResiSampleNum_'+str(NResi_Sample)+'_Mu_'+str(Mu_input)+'_Mp_'+str(Mp_input)+\
          '_ep'+str(max_epochs)+'_batch'+str(batch_size_residual)+\
          '_weight1_'+str(weight1)+'_weight2x_'+str(weight2x)+'_weight2y_'+str(weight2y)+'.pt'
  
load_models=torch.load(modelname, map_location=torch.device('cpu'))
model_uvp = load_models['model_netuvp']


pinn.netuvp.load_state_dict(model_uvp) 
pinn.netuvp.eval()
   
 

matfilePOD   = 'allPODPINNData_New2_Mu20_allur.mat'
datas = loadmat(matfilePOD)
# data for POD
         
ModesU_cell = datas['ModesU_cell'][:,:Mu_input];
ModesP_cell = datas['ModesP_cell'][:,:Mp_input];
U0_cell = datas['U0_cell']; 
P0_cell = datas['P0_cell']; 

Ncell  = (ModesP_cell).shape[0]


plotmodedir='PODmode_New_allur_V3/' 
xplot=Ofpp.parse_internal_field(plotmodedir+'constant/Cx')
yplot=Ofpp.parse_internal_field(plotmodedir+'constant/Cy')


      
Tlower=dataT['param_span_1ur_New2'][0,0]
Tupper=dataT['param_span_1ur_New2'][0,-1]

tmarray_span   =    np.arange(Tlower,Tupper,0.1)
 
 
flowDir='flowresultBasemodel'+str(newUr)+'_SampleNum_'+str(Ntraining_Sample)+\
          '_ResiSampleNum_'+str(NResi_Sample)+'_Mu_'+str(Mu_input)+'_Mp_'+str(Mp_input)
          
import os
if not os.path.exists(flowDir):
    os.makedirs(flowDir)

          
for tspot in tmarray_span:
    
 
    t_test  =  np.ones((1, 1))
    t_test = torch.tensor(t_test, dtype=torch.float32, requires_grad=True)
     
    a_out   =  pinn.u_net(tspot*t_test)    
    a_test = a_out.data.cpu().numpy() 


    amplitudeU_predict=a_test[0,0:Mu_input]
    amplitudeP_predict=a_test[0,Mu_input:Mu_input+Mp_input]
     
    displacementx_predict=a_test[0,2*Mu_input+Mp_input]
    displacementy_predict=a_test[0,2*Mu_input+Mp_input+1]
    
    u_reconstruct=U0_cell+np.matmul(ModesU_cell,amplitudeU_predict[:,np.newaxis])
    p_reconstruct=P0_cell+np.matmul(ModesP_cell,amplitudeP_predict[:,np.newaxis])
    
    fig,axs = plt.subplots(nrows=1, ncols=3, figsize=(20, 150))
      
    levels=np.arange(-1,2,0.1)
    clb=axs[0].tricontourf(xplot+displacementx_predict,\
                           yplot+displacementy_predict,u_reconstruct[0:Ncell,0] , levels, cmap='RdBu_r')
    axs[0].set_aspect('equal')
    axs[0].set_xlim([-1,7]) 
    axs[0].set_ylim([-4,4]) 
    axs[0].set_xlabel('x/D', fontdict={'family' : 'Times New Roman','style':'italic', 'size':20}) 
    axs[0].set_ylabel('y/D', fontdict={'family' : 'Times New Roman', 'style':'italic','size':20}) 
    axs[0].tick_params(labelsize=14)
    circle = plt.Circle((displacementx_predict, displacementy_predict), radius=0.5, fc='silver', zorder=10,
                    edgecolor='k')
    axs[0].add_patch(circle)
    divider = make_axes_locatable(axs[0])
    cax = divider.append_axes("right", size="5%", pad=0.1)
     
    # Plot vertical colorbar
     
    
    cbar = plt.colorbar(clb,orientation="vertical",cax=cax)
    tick_font_size = 12
    cbar.ax.tick_params(labelsize=tick_font_size)
    
    levels=np.arange(-2,2,0.1)
    clb2=axs[1].tricontourf(xplot+displacementx_predict,\
                           yplot+displacementy_predict,u_reconstruct[Ncell:2*Ncell,0] , levels, cmap='RdBu_r')
    axs[1].set_xlim([-1,7]) 
    axs[1].set_ylim([-4,4]) 
    axs[1].set_aspect('equal')   
    axs[1].tick_params(labelsize=14)   
    axs[1].set_xlabel('x/D', fontdict={'family' : 'Times New Roman','style':'italic', 'size':20}) 
    # axs[1].set_ylabel('y/D', fontdict={'family' : 'Times New Roman', 'size':20}) 
    circle = plt.Circle((displacementx_predict, displacementy_predict), radius=0.5, fc='silver', zorder=10,
                    edgecolor='k')
    axs[1].add_patch(circle)
    divider = make_axes_locatable(axs[1])
    cax = divider.append_axes("right", size="5%", pad=0.15)
     
    # Plot vertical colorbar
     
    
    cbar = plt.colorbar(clb2,orientation="vertical",cax=cax)
     
    cbar.ax.tick_params(labelsize=tick_font_size)
    
    levels_p=np.arange(-2,2.0,0.1)
    clb3=axs[2].tricontourf(xplot+displacementx_predict,\
                            yplot+displacementy_predict,p_reconstruct[:,0], levels_p, cmap='RdBu_r')
    axs[2].set_xlim([-1,7]) 
    axs[2].set_ylim([-4,4]) 
    axs[2].set_aspect('equal')   
    axs[2].tick_params(labelsize=16)   
    axs[2].set_xlabel('x/D', fontdict={'family' : 'Times New Roman','style':'italic', 'size':20}) 
    # axs[2].set_ylabel('y/D', fontdict={'family' : 'Times New Roman', 'size':20}) 
    circle = plt.Circle((displacementx_predict, displacementy_predict), radius=0.5, fc='silver', zorder=10,
                        edgecolor='k')
    axs[2].add_patch(circle)
    divider = make_axes_locatable(axs[2])
    cax = divider.append_axes("right", size="5%", pad=0.15)
     
    # Plot vertical colorbar
         
    cbar = plt.colorbar(clb3,orientation="vertical",cax=cax) 
     
    cbar.ax.tick_params(labelsize=tick_font_size)
    
    filename=flowDir+'/'+'flowfield'+str(round(tspot,1))+'.png'
    plt.savefig(filename, format='png', bbox_inches="tight")
 
    plt.close()


 
      
 
  
 