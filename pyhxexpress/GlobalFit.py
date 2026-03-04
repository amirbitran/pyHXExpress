
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.ticker import ScalarFormatter


import importlib



import sys
sys.path.insert(0, '/Users/amirbitran/Dropbox/CurrentStuff/Postdoc/pyHXExpress') #inserting this path at position 0 means it's at the top of sys.path and thus, in the following import commands, python will priortize this version of pyhxex over the one that pip installed


import pyhxexpress.hxex as hxex
import pyhxexpress.config as config
import pyhxexpress.hxex_aux as aux


import pandas as pd
pd.set_option('display.max_columns',None) 
pd.set_option('display.max_colwidth', None)
import os
from Bio import SeqIO
from Bio.Seq import Seq

import importlib

from scipy.optimize import curve_fit
from scipy.optimize import differential_evolution
import scipy.stats as stats
from functools import partial



from math import gamma, lgamma, exp
from pyteomics import mass
#!pip install brain-isotopic-distribution
from brainpy import isotopic_variants

import copy as cp



def binom_isotope(bins, n,p, Current_Isotope): 
    '''
    binomial function using the Natural Abundance isotopic envelope
    AB: This is same as the one in hxex.py but redefined here so that I can pass in globals..
    Another note by AB: originally, "bins" was supposed to be an integer correspondign to the number of exhangable deuterons, but I changed it so that now, it shoudl be an array ranging from 0 to N deuterons 
    This is because it makes it more compatible with scipy's nan policies if the x input argument to whatever funciton we're fitting is an array rather than a single integer
    '''
    nexchangable_deuts = len(bins) - 1 #minus one because the bins array goes from 0 to Ndeuterons, and the length of tha tarray 1 greater than the # of deuterons
    bs = hxex.binom(nexchangable_deuts,n,p) #AB: simple binomial distribution evaluted between 0 and bins-1. We compute this because this models the deuteration process
    newbs=np.zeros(len(bs) + len(Current_Isotope)+1) #AB: this will be our convolution between the natural isotopic distribution and our binomial deuteration
    for i in range(len(bs)): #AB: loop over all values for our natural isotopic distribution (j) and all possible values for # of deuterons governed by binomial (i) to form the convolution
        for j in range(len(Current_Isotope)):     
            newbs[i+j] += bs[i]*Current_Isotope[j]   #AB: the probabitly that the natural isotopic distr has value j and that the deuterated distribution has value i is simply their product
    return newbs[0:nexchangable_deuts+1]

def n_binom_isotope( bins, Current_Isotope,*params ): #allfracsversion
    '''
    n population binomial using the Natural Abundance isotopic envelope
    AB: this is a probabiltiy distribution that results from the convolution of the natural isotopic distribution with some number of binomials corresponding to different deuterated populations
   
    Another note by AB: originally, "bins" was supposed to be an integer correspondign to the number of exhangable deuterons, but I changed it so that now, it shoudl be an array ranging from 0 to N deuterons 
    This is because it makes it more compatible with scipy's nan policies if the x input argument to whatever funciton we're fitting is an array rather than a single integer
    '''
    # params takes the form [ scaler, mu_1, ..., mu_n, frac_1, ..., frac_n] 
    #print('Howdy from N_Binomial isotope! Here is params: {}'.format(params))
    nexchangable_deuts = len(bins) - 1 #minus one because the bins array goes from 0 to Ndeuterons, and the length of tha tarray 1 greater than the # of deuterons
    n_curves = int(( len(params) + 1) / 3.0 )
    log_scaler = params[0]
    n_array = np.array( params[1:n_curves+1] )
    mu_array = np.array( params[n_curves+1:2*n_curves+1] )
    frac_array = np.array( params[ -n_curves: ] )
    frac_array = frac_array/np.sum(frac_array)

    poissons = [ frac * binom_isotope( bins, n, mu, Current_Isotope ) for frac, n, mu in zip( frac_array, n_array, mu_array ) ]
    truncated = np.power( 10.0, log_scaler ) * np.sum( poissons, axis=0, )[0:nexchangable_deuts+1]
    return truncated 

def Global_binom( x_pep, Current_Isotope,*params ):
    """
    Globally computes N_spectra spectra based on concatenated m/z array in x_pep and params
    x_pep is a concatenated array of m/zs for all spectra to be plotted..for instnace [1,2,3,4, 1,2,3,4,1,2,3,4...]
    This function automatically identifies the indices at which these m/zs reset, and from that can figure out N_spectra


    params takes the form [scalers, ns, mus, fracs], BUT All as a single 1D ARRAY WITH THE PARAMTERS IN ORDER 
    Here's the deal
    scalers must have size N_spectra, and the elemenets correspond to the desired intensities of the different spectra
    ns and mus have size N_curves where N_curves is the number of curves to be fit
    fracs has size N_spectra*N_curves and the element fracs[ns*N_curves+nc] tells you the fraction associated with mode nc from spectra ns
    it must be the case that sum(fracs[ns*N_curves:ns*N_curves+N_curves])=1 for each spectrum ns
    """
    params = list(params)
    #print('Howdy, here is params: {}'.format(params))
    delta = np.diff(x_pep, prepend=[x_pep[-1]]) #difference betweeen element i+1 and i, but shifted forward so that the first element of this array is the difference between first and last
    reset_indices = np.where(delta<0)[0] #indices where the array starts over again
    n_spectra = len(reset_indices )

    #[scalers, Ns, Mus, fracs] = params
    scalers = params[0:n_spectra] 
    #Ns and mus have size N_curves, so between them the size is 2*Ncurves
    #fracs has size N_spectra*N_curves
    #so the total size of the last three parameters is N_curves*(N_spectra+2)
    #so we can extract n_curves as follows

    n_curves = int(len(params[n_spectra:])/(n_spectra+2))
    Ns = params[n_spectra:n_spectra+n_curves]
    mus = params[n_spectra+n_curves:n_spectra+2*n_curves]
    fracs = params[n_spectra+2*n_curves:]


    y_pep =np.nan*np.ones(np.shape(x_pep))

    for ns, rs in enumerate(reset_indices):
        if rs==reset_indices[-1]:
            curr_indices = np.arange(rs,len(y_pep)) #indices for the current spectrum we are fitting
        else:
            curr_indices = np.arange(rs,reset_indices[ns+1])
        #print('Heres fracs[ns*n_curves:ns*n_curves+n_curves]: {}'.format(fracs[ns*n_curves:ns*n_curves+n_curves]))
        
        input = [scalers[ns]] + Ns + mus + fracs[ns*n_curves:ns*n_curves+n_curves] #a single long 1D list of all paramters to be passed to 1D binom isotoope
        
        #print('For iteration {} here is input: \n {}'.format(ns, input))
        y_pep[curr_indices]=n_binom_isotope(np.arange(0,len(curr_indices)),Current_Isotope,*input ) #n_binom_isotope does NOT want any lists. It wants ALL PARAMTERS to be inputted as scalears IN ORDER. The *input takes the list I made above and splits it up into these scalars
    return y_pep
        
def init_params_Global(n_curves,n_spectra, max_n_amides,seed=None, undeut_fit = [], fulldeut_fit = []):
    '''
    generate intial guess parameters for the Global fits. For details see Global_fit_binom
    Returns the following:

    1. initial_estimate is a list of lists, where each sub-list is the guesses for one of the parameters
    2. bounds is a tuple (lower, upper) , each harboring a list of lists, each sublist containing the respective lower or upper bounds for one of the parameters
   
    If you optionally give it fit parameters for both undeuterated control and fully deuterated control,
    Then it will automatically set the nex and mu guesses for the first curve to the respective values from undeuterated, 
    while the guesses for the last curve will be set to the resepctive values from fully deuterated
    While the guesses for all curves in between will be sure to have intermediate values
     '''
    
    init_rng = np.random.default_rng(seed=seed)

    log_scaler_guess = list(np.zeros(n_spectra))
    log_scaler_low = list(np.zeros(n_spectra))
    log_scaler_upper= list(10*np.ones(n_spectra))

    #log_scaler_guess = 0.0  
    #nex_guess = list(max_n_amides/config.Nex_Max_Scale*init_rng.random(n_curves)) #was same for all at max/2 in < ver3.0
    if len(fulldeut_fit)>0 and len(undeut_fit)>0:
        nex_guess = list(fulldeut_fit[1]*init_rng.random(n_curves))
        nex_guess[0] = undeut_fit[1]
        nex_guess[-1] = fulldeut_fit[1]
    else:
        nex_guess = list(max_n_amides/config.Nex_Max_Scale*init_rng.random(n_curves))
    
    nex_low = list(np.zeros(np.shape(nex_guess)))
    nex_upper = list(max_n_amides*np.ones(np.shape(nex_guess)))


    if len(fulldeut_fit)>0 and len(undeut_fit)>0:
        mu_guess = list(fulldeut_fit[2]*init_rng.random(n_curves))
        mu_guess[0] =undeut_fit[2]
        mu_guess[-1] = fulldeut_fit[2]
    else:
        mu_guess = list(init_rng.random(n_curves))
    mu_low = list(np.zeros(n_curves))
    mu_upper = list(np.ones(n_curves))

    fracs_guess = np.zeros(n_curves*n_spectra)
    fracs_low= np.zeros(n_curves*n_spectra)
    fracs_upper = np.ones(n_curves*n_spectra)
    for ns in range(n_spectra):
        fracs_guess[ns*n_curves:ns*n_curves+n_curves] = init_rng.random(n_curves)
        fracs_guess[ns*n_curves:ns*n_curves+n_curves] = fracs_guess[ns*n_curves:ns*n_curves+n_curves]/np.sum(fracs_guess[ns*n_curves:ns*n_curves+n_curves])
    
    fracs_guess = list(fracs_guess)
    fracs_low = list(fracs_low)
    fracs_upper = list(fracs_upper)


    # initial_estimate = [log_scaler_guess] + [nex_guess] + [mu_guess] +  [fracs_guess]
    # lower_bounds = [log_scaler_low] + [nex_low] + [mu_low] + [fracs_low]
    # upper_bounds = [log_scaler_upper] + [nex_upper] + [mu_upper] + [fracs_upper]
    
    initial_estimate = log_scaler_guess + nex_guess + mu_guess +  fracs_guess
    lower_bounds = log_scaler_low + nex_low + mu_low + fracs_low
    upper_bounds = log_scaler_upper + nex_upper + mu_upper + fracs_upper

    bounds = ( lower_bounds, upper_bounds, )

    return initial_estimate, bounds



def Plot_spectrum(mz, y, params=[], ax = None, Current_Isotope = [],fullmz = [], fullInt = [], delta = 0.015, norm=None,  color='blue', linewidth=1, fontsize=12, preserve_lims = True, linestyles = [':','--','-.'], markersize=20, rawcolor='gray'):
    #parmas needs to be delivered as a list [scaler, Ns, mus, fracs]
    #If you give it params, you also need to give it Current_Isotope

    #can optionally give it mz and y for raw data as fullmz and fullInt, wihtout filtering for peaks
    #The delta parmeter gives it th eoption to color the intensities in the regions of the raw m/z space that are within delta of the expected m/z peaks
    #delta = 0.015 is the default and is simliar to what HD examiner uses in those gray shaded in regions
    #preserve_lims is saying not to let the raw data affect the axis limits--solely determined by mz peaks

    #If trying to plot negative contorl data, it is recommendd that you feed it the expected mz peaks with y peaks of all nan. This way, it still highlihgts negative control intensity that happens to cros into the mz regions
    #rawcolor is color used to plot raw spectrum
    if ax==None:
        fig, ax = plt.subplots()
    rgb = mcolors.to_rgb(color)
    face = (*rgb, 0) #empty marker
    edge = (*rgb, 1)

    ax.scatter(mz, y, facecolors=face, edgecolors=edge, s=markersize)
    ax.set_xlabel('m/z', fontsize=fontsize)
    ax.set_ylabel('Intensity', fontsize=fontsize)
    ax.tick_params(labelsize=fontsize)
    if len(params)>0:
        scaler, Ns, mus, fracs = params
        Ns = np.atleast_1d(Ns)
        mus = np.atleast_1d(mus)
        fracs=np.atleast_1d(fracs)

        input = [scaler] + list(Ns) + list(mus) + list(fracs) #a single long 1D list of all paramters to be passed to 1D binom isotoope
        y_fit=n_binom_isotope(np.arange(0,len(mz)),Current_Isotope,*input ) #n_binom_isotope does NOT want any lists. It wants ALL PARAMTERS to be inputted as scalears IN ORDER. The *input takes the list I made above and splits it up into these scalars
        ax.plot(mz, y_fit, color=color)
        n_deuts = np.array([n * mu for n, mu in zip(Ns, mus)])
        frac_deuts = n_deuts / np.max(n_deuts)
        

        for f, frac in enumerate(fracs):
            face = (*rgb, frac_deuts[f])
            edge = (*rgb, 1)
            #xxxx = np.linspace(mz[0], mz[-1], 50)
            #ax.scatter(mz, 
            #           frac * np.power(10.0, scaler) * binom_isotope(np.arange(0,len(mz)), Ns[f], mus[f], Current_Isotope),
            #           facecolors=face, edgecolors=edge, s=0.5*markersize, marker = markers[f]
            #            )


            ax.plot(
                 mz, 
                 frac * np.power(10.0, scaler) * binom_isotope(np.arange(0,len(mz)), Ns[f], mus[f], Current_Isotope),
                 linestyle=linestyles[f], linewidth = 0.8, alpha=0.8, color=color
             )
    
    if len(np.unique(y))>1:
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
    if len(fullInt)>0:
            mask = np.any(np.abs(fullmz[:, None] - mz) < delta, axis=1) #thanks GPT
            indices = np.where(mask)[0]
            reducedmz = np.nan*np.ones(np.shape(fullmz))
            reducedInt =np.nan*np.ones(np.shape(fullInt)) 
            reducedmz[indices] = fullmz[indices]
            reducedInt[indices]=fullInt[indices]
            n_binsdeut = len(y)-1
            scale_ydeut = np.nansum(y)
            if norm=='Sum':
                ydeutnorm = scale_ydeut
            elif norm=='Max':
                ydeutnorm = np.nanmax(y)
            else:
                ydeutnorm = 1
            ax.plot(fullmz, fullInt/ydeutnorm, color=rawcolor, linestyle = ':', alpha= 0.33, linewidth=linewidth)
            ax.plot(reducedmz, reducedInt/ydeutnorm, color=color, linestyle = ':', alpha= 1, linewidth=linewidth)
            if len(np.unique(y))>1:
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
    ax.ticklabel_format(style='sci', axis='y', scilimits=(-1, 1))
    




def PlotFit_vs_length(x_pep, y_pep, global_fit, Current_Isotope, ax = [], color='blue', fit_labels=[], fontsize=12, all_mz_raw=[], all_int_raw=[],  pepz='', markersize=10):
    """
    #x_pep needs to be concatenated mz values for all spectra that we globally fit
    #likewise, y_pep needs to be the respective concatenated intensities

    #can optioanlly give it a list of lists containing mz and intensities for raw spectra

    Decided to make this a super dumb function. It's going to assume that x_pep, y_pep and global_fit, all_mz_raw, and all_int_raw are all consistent with each other in terms of nubmer of spectra that they contain

    """


    delta = np.diff(x_pep, prepend=[x_pep[-1]])  # difference between elements

    reset_indices = np.where(delta < 0)[0]       # indices where spectra start over
    #print(reset_indices)
    n_spectra = len(reset_indices)
    data_sizes = np.diff(reset_indices, append=[len(x_pep)])  # difference between elements
    y_pep_fit = Global_binom(x_pep, Current_Isotope, *global_fit)

    #Ns and mus have size N_curves, so between them the size is 2*Ncurves
    #fracs has size N_spectra*N_curves
    #so the total size of the last three parameters is N_curves*(N_spectra+2)
    #so we can extract n_curves as follows
    n_curves = int(len(global_fit[n_spectra:])/(n_spectra+2))
    scalers = global_fit[0:n_spectra]
    Ns = global_fit[n_spectra:n_spectra+n_curves]
    mus = global_fit[n_spectra+n_curves:n_spectra+2*n_curves]
    fracs = global_fit[n_spectra+2*n_curves:]

    if len(pepz)>0:
        fit_labels[0] = '{} \n {}'.format(pepz, fit_labels[0])



    if len(ax)==0:
        fig, ax = plt.subplots(n_spectra, 1)



    for ns, (rs, ds) in enumerate(zip(reset_indices, data_sizes)): #ns indices the different spectra or conditions
        #print(ns)
        curr_indices = np.arange(rs, rs+ds, dtype=int)
        curr_fracs = fracs[ns*n_curves:ns*n_curves+n_curves]
        curr_fracs = curr_fracs / np.sum(curr_fracs)
        curr_params = [scalers[ns], Ns, mus, curr_fracs ]


        if len(all_mz_raw)>0:
            Plot_spectrum(x_pep[curr_indices], y_pep[curr_indices], params=curr_params, ax = ax[ns],\
                       Current_Isotope = Current_Isotope,  color=color, fontsize=fontsize,\
                        fullmz=all_mz_raw[ns], fullInt=all_int_raw[ns], markersize=markersize)
        else:
            Plot_spectrum(x_pep[curr_indices], y_pep[curr_indices], params=curr_params, ax = ax[ns],\
                       Current_Isotope = Current_Isotope,  color=color, fontsize=fontsize, \
                        markersize=markersize)
        if len(fit_labels)>0:
            ax[ns].set_title(fit_labels[ns], fontsize=fontsize)

        #if len(x_maxdeut)>0: 
        ax[ns].set_xlim(ax[0].get_xlim()) #enforce that all axes share xrange of first
            
    

            




def GetRawData(filtered_df, peptide, charge, condition, rep=1, time=10):
    pepstr = aux.Convert_to_pepstring(*peptide)
    metadf_curr = filtered_df.loc[(filtered_df['charge']==charge) & (filtered_df['peptide_range']==pepstr)]
    row = metadf_curr.loc[metadf_curr['sample']==condition].iloc[0]
    spec_path = os.path.join(config.Data_DIR,row['sample'],row['file'])
    csv_files = [ f for f in os.listdir(spec_path) if f[-5:]==str(int(charge))+'.csv'  ]
    deutdata, rawdata = hxex.read_specexport_data(csv_files,spec_path,row,keep_raw=config.Keep_Raw,mod_dict={})
    rawdata=rawdata.loc[(rawdata['rep']==rep) & (rawdata['time']==time) ]
    mz_raw = rawdata['mz'].to_numpy()
    y_raw = rawdata['Intensity'].to_numpy()
    return mz_raw, y_raw


def Get_NegControl_RawData(filtered_df, peptide, charge, rep=1, NegContrName='NegControl', time=10):
    pepstr = aux.Convert_to_pepstring(*peptide)
    metadf_curr = filtered_df.loc[(filtered_df['charge']==charge) & (filtered_df['peptide_range']==pepstr)]
    neg_contr_path = os.path.join(config.Data_DIR,'NegControl',metadf_curr['file'].iloc[0])
    csv_files = [ f for f in os.listdir(neg_contr_path) if f[-5:]==str(int(charge))+'.csv'  ]

    NegContrName='NegControl'
    row = metadf_curr.iloc[0].copy()
    #print(row)
    row['sample']=NegContrName
    #print(row)


    deutdata, rawdata = hxex.read_specexport_data(csv_files,neg_contr_path,row,keep_raw=True,mod_dict={})
    rawdata=rawdata.loc[(rawdata['rep']==rep) & (rawdata['time']==time) ]
    mz_raw = rawdata['mz'].to_numpy()
    y_raw = rawdata['Intensity'].to_numpy()
    return mz_raw, y_raw

def Pop_vs_time(global_fit, labels, ax=None, color='blue', markersize=100, fontsize=20, 
                cbarlabel='Ndeut', maxdeut=np.nan):
    """
    Plots population vs time for multiple folding modes.
    Marker face color encodes fractional or absolute deuteration.
    Optionally, provide a `maxdeut` value to extend the color scale to that value.
    """

    if ax is None:
        fig, ax = plt.subplots()

    n_spectra = len(labels)
    n_curves = int(len(global_fit[n_spectra:]) / (n_spectra + 2))

    scalers = global_fit[0:n_spectra]
    Ns = global_fit[n_spectra:n_spectra + n_curves]
    mus = global_fit[n_spectra + n_curves:n_spectra + 2 * n_curves]
    fracs = global_fit[n_spectra + 2 * n_curves:]

    populations = np.zeros((n_curves, n_spectra))
    for ns in range(n_spectra):
        curr_fracs = fracs[ns * n_curves:ns * n_curves + n_curves]
        curr_fracs = curr_fracs / np.sum(curr_fracs)
        populations[:, ns] = curr_fracs

    n_deuts = np.array([n * mu for n, mu in zip(Ns, mus)])

    # --- Normalize deuteration values ---
    if not np.isnan(maxdeut) and maxdeut > np.max(n_deuts):
        frac_deuts = n_deuts / maxdeut
        color_scale_max = maxdeut
    else:
        frac_deuts = n_deuts / np.max(n_deuts)
        color_scale_max = np.max(n_deuts)

    rgb = np.array(mcolors.to_rgb(color))

    # --- Plot data ---
    for mode in range(n_curves):
        face = (*rgb, frac_deuts[mode])  # transparency reflects deuteration
        edge = (*rgb, 1)
        ax.plot(np.arange(0, n_spectra), populations[mode, 0:], color=color, linestyle=':')
        ax.scatter(np.arange(0, n_spectra), populations[mode, :],
                   s=markersize, facecolors=face, edgecolors=edge)

    ax.set_xticks(np.arange(0, n_spectra))
    ax.set_xticklabels(labels, fontsize=fontsize)
    ax.set_ylabel('Pop. frac.', fontsize=fontsize)
    ax.set_ylim((-0.06,1.06))
    ax.tick_params(labelsize=fontsize)

    # --- Colorbar ---
    if cbarlabel == 'Fracdeut':
        # Make a set of RGB colors that vary in brightness, not alpha
        sorted_fracs = np.sort(frac_deuts)
        cmap_colors = [rgb * f + (1 - f) * np.ones(3) for f in sorted_fracs]  # fade to white
        cmap = mcolors.ListedColormap(cmap_colors)
        norm = mcolors.Normalize(vmin=0, vmax=1)

        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])

        cbar = plt.colorbar(sm, ax=ax, shrink=0.6)
        #cbar.set_label("Frac. deut.", fontsize=fontsize)
        cbar.set_label("Percent deut.", fontsize=fontsize)
        cbar.ax.tick_params(labelsize=fontsize * 0.8)

        # Ticks only at observed fractional deuterations
        #cbar.set_ticks(sorted_fracs)
        cbar.set_ticks(np.linspace(0,1,n_curves))
        #cbar.set_ticklabels([f"{f:.2f}" for f in sorted_fracs])
        cbar.set_ticklabels([f"{f*100:.0f}%" for f in sorted_fracs])

    else:
        # Absolute deuteration version
        if not np.isnan(maxdeut) and maxdeut > np.max(n_deuts):
            cmap_vals = np.append(np.sort(n_deuts), maxdeut)
        else:
            cmap_vals = np.sort(n_deuts)

        cmap_colors = [rgb * (a / color_scale_max) + (1 - a / color_scale_max) * np.ones(3)
                       for a in cmap_vals]
        cmap = mcolors.ListedColormap(cmap_colors)
        norm = mcolors.Normalize(vmin=0, vmax=color_scale_max)

        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])

        cbar = plt.colorbar(sm, ax=ax, shrink=0.6)
        cbar.set_label("# deuterons", fontsize=fontsize)
        cbar.ax.tick_params(labelsize=fontsize * 0.8)
        cbar.set_ticks(cmap_vals / color_scale_max)
        cbar.set_ticklabels([f"{a:.2f}" for a in cmap_vals])

    return populations

def Fit_multiN_curves(x_pep, y_pep, max_n_amides, undeut_fit, fulldeut_fit, Current_Isotope,fit_labels, peptide='', charge='', max_ncurves=3, maxmz=np.inf, all_mz_raw=[], all_int_raw=[]):
    #can give it a list of raw mzs and raw intensities, this is a list of list where each sublist is raw mz or raw intensity for one of the conditions
    delta = np.diff(x_pep, prepend=[x_pep[-1]])  # difference between elements
    reset_indices = np.where(delta < 0)[0]       # indices where spectra start over
    #print(reset_indices)
    n_spectra = len(reset_indices)
    data_sizes = np.diff(reset_indices, append=[len(x_pep)])  # difference between elements
    #print(n_spectra)

    fig, ax = plt.subplots(n_spectra, max_ncurves, squeeze=False)
    #print(np.shape(ax))
    fig.set_size_inches(4*max_ncurves, 2*n_spectra)
    plt.subplots_adjust(hspace=0.5, wspace=0.5)
    
    # --- Add figure title ---
    fig.suptitle(f'Peptide: {peptide}, Charge: {charge}', fontsize=16)

    # --- Label columns with number of curves ---
    for i, n_curves in enumerate(range(1, max_ncurves + 1)):
        ax[0, i].set_title(f'{n_curves} curves', fontsize=12)

    
    fit_summary = pd.DataFrame(columns=['Ncurves', 'NdegreesFreedom','RSS', 'Var.','R^2', 'F test p-value', 'Best fit params', 'Conditions', 'MZ peaks', 'Intensity peaks'])

    # --- Loop over number of curves ---
    for i, n_curves in enumerate(range(1, max_ncurves + 1)):
        x_pep_red = np.array([])
        y_pep_red = np.array([])
        y_pep_fit_red = np.array([])

        # === your initialization and bounds logic ===
        initial_estimate, bounds = init_params_Global(n_curves, n_spectra, max_n_amides, 
                                                      undeut_fit=undeut_fit, fulldeut_fit=fulldeut_fit)

        #model_with_fixed_isotope = partial(Global_binom, Current_Isotope=Current_Isotope)
        model_with_fixed_isotope = lambda bins, *params: Global_binom(bins, Current_Isotope, *params)
        #lambda creates an 'anonymous' (nameless) funtion that takes the variables indicated before the colon, and passes them to the function after the colon (which can also contain constants defined outside the lambda, as Current_Isotope is here)
        
        global_fit, global_fit_cov = curve_fit(
            model_with_fixed_isotope, x_pep, y_pep, p0=initial_estimate, maxfev=int(1e6),
            bounds=bounds, nan_policy='omit'
        )

        PlotFit_vs_length(x_pep, y_pep, global_fit, Current_Isotope, ax = ax[:,i], color='blue', all_mz_raw=all_mz_raw, all_int_raw=all_int_raw)
        y_pep_fit = Global_binom(x_pep, Current_Isotope,*global_fit)

        for ns, (rs, ds) in enumerate(zip(reset_indices, data_sizes)):
            #print(ns)
            curr_indices = np.arange(rs, rs+ds, dtype=int)
  
            red_indices = np.array([i for i in curr_indices if x_pep[i] < maxmz])


            norm_int = y_pep[curr_indices] / np.sum(y_pep[curr_indices])
            y_pep_red = np.concatenate((y_pep_red, norm_int[red_indices - rs]))

            norm_fit = y_pep_fit[curr_indices] / np.sum(y_pep_fit[curr_indices])
            y_pep_fit_red = np.concatenate((y_pep_fit_red, norm_fit[red_indices - rs]))

            x_pep_red = np.concatenate((x_pep_red, x_pep[red_indices]))

            

        rss = hxex.calc_rss(y_pep_red, y_pep_fit_red)
        var = np.nansum((y_pep_red - np.mean(y_pep_red))**2)
        R2 = 1 - rss/var

        if n_curves > 1:
            rss_r = float(fit_summary.loc[fit_summary['Ncurves']==n_curves-1, 'RSS'].iloc[0])
            pr = int(fit_summary.loc[fit_summary['Ncurves']==n_curves-1, 'NdegreesFreedom'].iloc[0])
            pf = len(global_fit) - n_spectra
            q = pf - pr
            n = len(y_pep_red)
            F = ((rss_r - rss)/q) / (rss / (n - pf))
            p = 1.0 - stats.f.cdf(F, q, n - pf)
        else:
            p = np.nan

        new_df = pd.DataFrame({
            'Ncurves': [n_curves],
            'NdegreesFreedom': [len(global_fit)-n_spectra],
            'RSS': [rss],
            'Var.': [var],
            'R^2': [R2],
            'F test p-value': [p],
            'Best fit params': [global_fit],
            'Conditions': [fit_labels],
            'MZ peaks': [x_pep], 
            'Intensity peaks': [y_pep]
        })
        fit_summary = pd.concat([fit_summary, new_df], ignore_index=True)

    # --- Label rows with condition labels ---

    for ns, label in enumerate(fit_labels):
        #print(ns)
        ax[ns, 0].set_ylabel(label, fontsize=12, rotation=0, labelpad=50, va='center')

    print(fit_summary)
    return fit_summary, fig
    

def Perform_global_fit(filtered_df, output_dir,aa_offset=0, include_max_deut=True ):
    all_pepz = filtered_df[['charge', 'peptide_range']].drop_duplicates()
    #print('Here are all the pepzs: {}'.format(all_pepz))
    conditions = list(filtered_df['sample'].unique())
    for i_pepz, pepz in all_pepz.iterrows(): #loop 
        #display(pepz)
        #print('Here we should define a mega x array and a mega y array that will keep track over all samples for which that pepz is found')
        x_pep = [] #m/z peaks for each peptide but repeated many times, once rep for each sample and one for each deuteration timepoint
        y_pep = [] #intensities for each peptide but repetaed many times, as above

        #now, extract all ros of metadf corresponding to the current peptide + charge
        metadf_curr = filtered_df.loc[(filtered_df['charge']==pepz[0]) & (filtered_df['peptide_range']==pepz[1])]
                                                                        
                                                                        #sort metadf_curr to match the order in the list conditions. Thanks to GPT
        order_map = {cond: i for i, cond in enumerate(conditions)}
        metadf_curr = metadf_curr.loc[
            metadf_curr['sample'].map(order_map)
            .sort_values().index
        ].reset_index(drop=True)
        
        #compile all the relevant spectra for this peptide 
        x_pep = np.array([]) #m/z peaks for each peptide but repeated many times, once rep for each sample and one for each deuteration timepoint
        y_pep = np.array([]) #intensities for each peptide but repetaed many times, as above
        #data_sizes=np.array([]) #for each timepoint + replciate, how big is the respective m/z and intensity array?

        peptide = metadf_curr['peptide'].to_list()[0]
        charge = metadf_curr['charge'].to_list()[0]

        Current_Isotope= hxex.get_na_isotope(peptide,charge,mod_dict={}) #AB: this is the natural isotopic distribution for the undeuterated peptide

        n_amides = hxex.count_amides(peptide,count_sc=0.0)
        try: namide_scale = config.Nex_Max_Scale
        except: namide_scale = 1.2 #instead of using exchangable sidechain fraction to set max_n_amides, just use scale factor
        max_n_amides = hxex.count_amides(peptide,count_sc=0.0)*namide_scale #### Might be better way to set this
        undeut_mz = mass.calculate_mass(sequence=peptide,show_unmodified_termini=True,charge=charge) ####Adjust for mod_dic

        fit_labels = [] #labels for all conditions we fit

        all_mz_raw = [] #a list of lists, where each sublist contains ALL of the raw mz for a given condition
        all_int_raw = [] #a list of lists, where each sublist contains ALL of the raw intensities (matched to above mzs) for a given condition
        for index, row in metadf_curr.iterrows():
            #print(index)
            hdx_file = row['file']
            sample = row['sample']
            #peptide = row['peptide']
            #charge = row['charge']
            peptide_range = row['peptide_range']
            #read the data
            spec_path = os.path.join(config.Data_DIR,row['sample'],row['file'])
            csv_files = [ f for f in os.listdir(spec_path) if f[-5:]==str(int(charge))+'.csv'  ]
            deutdata, rawdata = hxex.read_specexport_data(csv_files,spec_path,row,keep_raw=config.Keep_Raw,mod_dict={})
            if deutdata.empty:
                print("No intensity data for "+str(sample)+' peptide '+peptide_range+' z= '+str(charge))
                continue
            if deutdata.Intensity.sum() == 0: 
                print("No intensity data for "+str(sample)+' peptide '+peptide_range+' z= '+str(charge))
                continue
            #get all the timepoints for this peptide
            time_points = sorted(set(deutdata.time))
            n_time_points = len(time_points)
            time_indexes = sorted(set(deutdata.time_idx)) 
            #print("Found time points (s): "+', '.join(map(str, time_points)))
            max_time_reps = int(sorted(set(deutdata.rep))[-1])
            #grab undeuterated and fully deuterated time points
            if all(tp in time_points for tp in [0,config.FullDeut_Time]): #[0,1e6] #we're checking  whether our current condition contains timepoint 0 (the undeuterated, present always) and 1 millino. If so, then this sample is our fully deuterated one
                #first fit the undeuterated distribution
                #time_reps = deutdata.rep[(deutdata.time==0.0)].unique().astype('int') #what replicates do we have for undeuterated?
                time_reps = [1]
                n_time_reps = len(time_reps)
                centroidUD_all = []
                for r in time_reps: #loop over all reps in that timepoint
                    focal_data = deutdata.copy()[(deutdata.time==0.0) & (deutdata.rep==r)] #AB: extracts the undeuterated times
                    mz=np.array(focal_data.mz.copy()) #AB note: these mz values were previously pre-filtered to only correspond to expected ones given the peptide (i.e. peptide molecular mass + differnet nubmers of deuterons) using the peak_picker ( I think that's the name?) function
                    y=np.array(focal_data.Intensity.copy()) 
                    #x_pep = np.concatenate((x_pep, mz)) #not necessary to concatenate for the undeut control
                    #y_pep = np.concatenate((y_pep, y))
                    initial_estimate, bounds = hxex.init_params(1,max_n_amides,seed=None)#config.Random_Seed-1)
                    p0_UD = (0, 0.05, 0.05, 1.0 ) #scaler (in log scale so 0 means 1 on a linear scale), nex, mu, frac  #AB: nex is the nubmer of exchangeable dueterons, mu is the probabilty that each exchanges, frac is the fraciton associated w the current mode, but since it's only one mode, that value is 1
                    #model_w_fixed_isotope = partial(n_binom_isotope, Current_Isotope=Current_Isotope)
                    model_w_fixed_isotope = lambda bins, *params: n_binom_isotope(bins, Current_Isotope, *params)
                    undeut_fit, undeut_covar = curve_fit( model_w_fixed_isotope, np.arange(len(y)).astype('float64') , y/np.sum(y), p0=p0_UD, maxfev=int(1e6), 
                                            bounds = bounds, nan_policy='omit'    ) 
                    #undeut_fit, undeut_covar = curve_fit( model_w_fixed_isotope, np.arange(len(y)).astype('float64') , y, p0=p0_UD, maxfev=int(1e6), 
                    #                        bounds = bounds, nan_policy='omit'    ) 
                #now fit the fully deuterated distribution
                #time_reps = deutdata.rep[(deutdata.time==config.FullDeut_Time)].unique().astype('int')
                time_reps = [1]
                #n_time_reps = len(time_reps)
                #centroidTD_all = []
                #widthTD_all = []
                #maxTD_all = []           
                for r in time_reps:
                    print('For peptide {}, collecting sample {}, timepoint {}s, replicate {}'.format(peptide_range, sample, config.FullDeut_Time, r)) 
                    focal_data = deutdata.copy()[(deutdata.time==config.FullDeut_Time) & (deutdata.rep==r)] #AB: extracts the fully deuterated times
                    mz=np.array(focal_data.mz.copy())
                    y=np.array(focal_data.Intensity.copy())
                    #print('Max value of y in max deut is {}'.format(np.max(y)))
                    #y = y/np.sum(y)
                    initial_estimate, bounds = hxex.init_params(1,max_n_amides,seed=None)#config.Random_Seed-1)
                    print('For max deut control bounds are {}'.format(bounds))
                    p0_TD = (0, max_n_amides - 1, 0.8, 1.0 )
                    #model_w_fixed_isotope = partial(n_binom_isotope, Current_Isotope=Current_Isotope)
                    model_w_fixed_isotope = lambda bins, *params: n_binom_isotope(bins, Current_Isotope, *params)
                    #fulldeut_fit, fulldeut_covar = curve_fit( model_w_fixed_isotope, np.arange(len(y)).astype('float64') , y, p0=p0_UD, maxfev=int(1e6), 
                    #                       bounds = bounds, nan_policy='omit'    ) 
                    fulldeut_fit, fulldeut_covar = curve_fit( model_w_fixed_isotope, np.arange(len(y)).astype('float64') , y/np.sum(y), p0=p0_TD, maxfev=int(1e6), 
                                             bounds = bounds, nan_policy='omit'    ) 
                    #fulldeut_fit, fulldeut_covar = curve_fit( model_w_fixed_isotope, np.arange(len(y)).astype('float64') , y, p0=p0_TD, maxfev=int(1e6), 
                    #                        bounds = bounds, nan_policy='omit'    ) 
                    
                    scaler,nexs,mus,fracs = hxex.get_params(*fulldeut_fit,sort=True,norm=True,unpack=True)
                    scaler = np.power( 10.0, scaler )  
                    fit_y = scaler * n_binom_isotope( np.arange(len(y)).astype('float64'), Current_Isotope, scaler, nexs[0], mus[0], ) * np.sum(y)
                    #cent_r = sum(mz*fit_y)/sum(fit_y)  #centroid for current replicate
                    #centroidTD_all += [cent_r]

                    #width_r = np.sqrt((sum((mz**2)*fit_y)/sum(fit_y) - cent_r**2 ))
                    #widthTD_all +=[width_r]                    
                    #data_sizes = np.append(data_sizes, len(mz))
                    mz_maxdeut = cp.deepcopy(mz)
                    y_maxdeut = cp.deepcopy(y)
                    mz_raw, y_raw = GetRawData(filtered_df, (int(pepz[1].split('-')[0]),int(pepz[1].split('-')[1])), pepz[0], sample, rep=1)
                    #print('For current condtiion, len(mz_raw) = {}'.format(len(mz_raw) ))
                    if include_max_deut:#whether or not we include the maximally deuterated contorl in the fitting
                        x_pep = np.concatenate((x_pep, mz)) 
                        y_pep = np.concatenate((y_pep, y))
                        all_mz_raw.append(mz_raw)
                        all_int_raw.append(y_raw)
                        if len(time_reps)>1:
                            fit_labels.append('{} rep. {}'.format(sample, r))
                        else:
                            fit_labels.append(sample)
                #centroidTD = np.mean(centroidTD_all) #average centroid for totally deuterated over all replicates
                #widthTD = np.mean(widthTD_all)
            
            else:
                #now collect, but don't yet fit, the m/z and intensity data for each timepoint
                for i, ti in enumerate(time_indexes): #range(0,n_time_points):
                    #n_time_rep = int(max(deutdata.rep[(deutdata.time_idx==ti)]))
                    n_time_rep=1
                    timept = int(max(deutdata.time[(deutdata.time_idx==ti)]))

                    if timept not in [0,int(config.FullDeut_Time), int(config.FullDeut_Time)]:# #collect data but not for undeuterated nor fully deuterated controls 
                        for j in range(1,n_time_rep+1): #loop over replicates
                            print('collecting sample {}, timepoint {}s, replicate {}'.format(sample, timept, j)) 
                            focal_data = deutdata.copy()[(deutdata.time_idx == ti) & (deutdata.rep == j)]
                            mz=np.array(focal_data.mz.copy())
                            y=np.array(focal_data.Intensity.copy()) 
                            #add these to the concatenated arrays
                            x_pep = np.concatenate((x_pep, mz)) 
                            y_pep = np.concatenate((y_pep, y))
                            mz_raw, y_raw = GetRawData(filtered_df, (int(pepz[1].split('-')[0]),int(pepz[1].split('-')[1])), pepz[0], sample, rep=1)
                            all_mz_raw.append(mz_raw)
                            all_int_raw.append(y_raw)
                            #print('For current condtiion, len(mz_raw) = {}'.format(len(mz_raw) ))              
                            #data_sizes = np.append(data_sizes, len(mz))
                            if n_time_rep>1:
                                fit_labels.append('{} rep. {}'.format(sample, j))
                            else:
                                fit_labels.append(sample)
        fit_summary, fig = Fit_multiN_curves(x_pep, y_pep, max_n_amides, undeut_fit, \
                                            fulldeut_fit, Current_Isotope,fit_labels, \
                                                peptide=(int(pepz[1].split('-')[0])-aa_offset, \
                                                        int(pepz[1].split('-')[1])-aa_offset), \
                                                            charge=pepz[0], all_mz_raw=all_mz_raw, all_int_raw=all_int_raw)
        fig.savefig('{}/{}_z{}.png'.format(output_dir, pepz[1], int(pepz[0])))
        plt.close(fig)


        #maxdeut_df =  pd.DataFrame({"MaxDeutFitParams": [fulldeut_fit]})
        fit_summary.insert(len(fit_summary.columns), "MaxDeutFit", [fulldeut_fit for i in range(3)])
        fit_summary.insert(len(fit_summary.columns), "mz_maxdeut", [mz_maxdeut for i in range(3)])
        fit_summary.insert(len(fit_summary.columns), "y_maxdeut", [y_maxdeut for i in range(3)])
        fit_summary.to_csv('{}/{}_z{}_fit_summary.csv'.format(output_dir, pepz[1], int(pepz[0])), index=False)
    #return fit_summary

    
                    
def OptNCurves(fit_summary, p_thresh=0.01): #p_thesh is F test p value threshold for accepting an increment in # of curves
    Ps = fit_summary['F test p-value'].to_numpy()
    if len(np.where(Ps<p_thresh)[0])==0:
        return 1
    else:
        return np.max(np.where(Ps<p_thresh)[0])+1

    #return np.max(np.where(Ps<thresh)[0])+1
    #opt = 0
    #while opt+1<len(Ps) and Ps[opt+1]<thresh:
    #    opt = opt+1
    #return opt+1

def GetATSColor(pep):
    meanvalue = np.mean([pep[0], pep[1]])
    if 1<=meanvalue<=7:
        color = 'darkblue'
    elif 8<=meanvalue<=34:
        color = 'blue'
    elif 35<=meanvalue<=50:
        color = 'cornflowerblue'
    elif 50<=meanvalue<=71:
        color = 'mediumturquoise'
    elif 71<=meanvalue<=81:
        color = 'mediumaquamarine'
    elif 81<=meanvalue<=101:
        color = 'mediumseagreen'
    elif 101<=meanvalue<=115:
        color = 'green'
    elif 115<=meanvalue<=120:
        color = 'olivedrab'  
    elif 120<=meanvalue<=130:
        color = 'olive'
    elif 120<=meanvalue<=150:
        color='goldenrod'
    elif 150<=meanvalue<=160:
        color='orangered'
    elif 160<=meanvalue<=195:
        color='red'
    elif 230<=meanvalue<=255:
        color='firebrick'
    else:
        color='maroon'
    return color


def concat_maxdeut(params,maxdeut_fit, x_pep, x_maxdeut, y_pep, y_maxdeut ):
    '''
    This function takes global fit fitting parameters as well as fitting parameters for a maximally deuterated contorl, 
    and combines it into a single set of fitting parameters as if the max deut had originally been part of the global fit

    Likewise for m/z peaks x_pep and intensity values y_pep

    global_fit are the fitting parametrs for teh global fit for samples excluding max deut contorl
    maxdeut_fit are the parameters for the max deut control
    x_pep and y_pep are the concatenated m/z values and intensity peaks for globally fitted data excluding max deut control
    while x_maxdeut and y_maxdeut are those respective values for just the max deut control

    DON'T USE THIS FUNCTION AS IS, SINCE FOR IT TO REALLY WORK, IT WOULD NEED TO ADD THE SAME # OF CURVES TO MAX DEUT AS FOR ALL THE OTHERS...
    '''
   
    delta = np.diff(x_pep, prepend=[x_pep[-1]])  # difference between elements in x_pep
    reset_indices = np.where(delta < 0)[0]       # indices where spectra start over
    #print(reset_indices)
    n_spectra = len(reset_indices)
    data_sizes = np.diff(reset_indices, append=[len(x_pep)])  # difference between elements

    #Ns and mus have size N_curves, so between them the size is 2*Ncurves
    #fracs has size N_spectra*N_curves
    #so the total size of the last three parameters is N_curves*(N_spectra+2)
    #so we can extract n_curves as follows

    n_curves = int(len(params[n_spectra:])/(n_spectra+2))

    scalers = params[0:n_spectra]
    Ns = params[n_spectra:n_spectra+n_curves]
    mus = params[n_spectra+n_curves:n_spectra+2*n_curves]
    fracs = params[n_spectra+2*n_curves:]


    ncurves_maxdeut = int(len(maxdeut_fit[1:])/3) #maxdeut_fit is formateted as [scaler, nex1, nex2... mu1, mu2,...pop1, pop2...]  
    scaler_maxdeut = maxdeut_fit[0]
    Ns_maxdeut = maxdeut_fit[1:1+ncurves_maxdeut]
    mus_maxdeut = maxdeut_fit[1+ncurves_maxdeut:1+2*ncurves_maxdeut]
    fracs_maxdeut = maxdeut_fit[1+2*ncurves_maxdeut:]

    concat_scalers = np.concatenate([[scaler_maxdeut],scalers])
    concat_Ns = np.concatenate([Ns_maxdeut,Ns])
    concat_mus = np.concatenate([mus_maxdeut,mus])
    concat_fracs = np.concatenate([fracs_maxdeut,fracs])

    concat_params = np.concatenate([concat_scalers,concat_Ns, concat_mus, concat_fracs ])
    concat_x_pep = np.concatenate([x_maxdeut, x_pep])
    concat_y_pep = np.concatenate([y_maxdeut, y_pep])

    return concat_params, concat_x_pep, concat_y_pep


def PlotAll_spectra_and_fracs(filtered_df, all_conditions, directory, NCurves_dic, AllColors_dic, aa_offset=76, output_dir = 'default', colorbar='fracdeut', fontsize=7, markersize=15 ):
    """
    This plots spectra for desired optimal # of curves, and fraction protected vs time
    all_conditions are all the conditions that you want to plot

    give it directory where fit summaries for all peptides are stored
    Also give it a dictionary, NCurves_dic, that tells it how many curves to use for each peptide. Keys are of the form (peptide_start, peptide_end). Here, pepetide_start=1 means the very first methionine of the gene (before the AviTag)
    Also give it a dictionary, AllColors_dic, that tells it the color for each peptide. The keys in this dictionary are shifted by aa_offset relative ot those in NCurves dic such that 1 means the beginning of protein of interest, not the very initial methionine in the gene

    The colorbar keyword tells you, when plotting population vs time curves, does the colorbar give # deuts ('ndeut') of frac deut ('fracdeut) for diff modes
    """
    #sort out where plots will be saved
    if output_dir=='default':
        output_dir = '{}/OptimalNCurves'.format(directory) #where we save
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
        
    all_pepz = filtered_df[['charge', 'peptide_range']].drop_duplicates()
    for i_pepz, pepz in all_pepz.iterrows():
        pepstr = pepz['peptide_range']
        charge = int(pepz['charge'])
        rep = 1 #in case there are multiple replicates, which do we plot? but for now, not using replicates
        #get Current_Isotope
        metadf_curr = filtered_df.loc[(filtered_df['charge']==charge) & (filtered_df['peptide_range']==pepstr)]
        Current_Isotope= hxex.get_na_isotope(metadf_curr['peptide'].to_list()[0],charge,mod_dict={})
        
        #load the fit results
        fit_summary = pd.read_csv('{}/{}_z{}_fit_summary.csv'.format(directory, pepstr, charge))
        import ast
        conditions =  ast.literal_eval(fit_summary['Conditions'][0])    
        n_spectra = len(conditions)
        peptuple = int(pepstr.split('-')[0]), int(pepstr.split('-')[1])
        n_curves = NCurves_dic[peptuple]
        print('For peptide {} and z {}, opt n curves is {}'.format(pepstr, charge, n_curves))
        params = fit_summary['Best fit params'][n_curves-1]
        params = np.fromstring(params.strip("[]").replace("\n", " "), sep=" ")

        x_pep = fit_summary['MZ peaks'][0]
        x_pep = np.fromstring(x_pep.strip("[]").replace("\n", " "), sep=" ")

        y_pep = fit_summary['Intensity peaks'][0]
        y_pep = np.fromstring(y_pep.strip("[]").replace("\n", " "), sep=" ")

        maxdeut_fit = fit_summary['MaxDeutFit'][0]
        maxdeut_fit = np.fromstring(maxdeut_fit.strip("[]").replace("\n", " "), sep=" ")

        x_maxdeut = fit_summary['mz_maxdeut'][0]
        x_maxdeut = np.fromstring(x_maxdeut.strip("[]").replace("\n", " "), sep=" ")

        y_maxdeut = fit_summary['y_maxdeut'][0]
        y_maxdeut = np.fromstring(y_maxdeut.strip("[]").replace("\n", " "), sep=" ")

        shifted_peptide = (int(pepstr.split('-')[0])-aa_offset, int(pepstr.split('-')[1])-aa_offset)
        color = AllColors_dic[shifted_peptide]

        if not np.array_equal(y_pep[0:len(y_maxdeut)],y_maxdeut): #this means that max deut control was not included in global fitting. Let's append it
            fig, ax = plt.subplots(len(all_conditions)+1, 1) #we'll make teh axes have the same number of subplots for all. One more than # of conditions to account for max deut
            plt.subplots_adjust(hspace=0.65)
            fig.set_size_inches(2.0,1.4*len(ax))

            #first plot the max deut separately
            maxdeut_fit[0]=np.log10(np.sum(y_maxdeut))
            Plot_spectrum(x_maxdeut, y_maxdeut, params=maxdeut_fit, ax = ax[0],\
                       Current_Isotope = Current_Isotope,  color=color, fontsize=fontsize,\
                        markersize=markersize)
            ax[0].set_title('{}, z={} MaxDeut'.format(shifted_peptide, charge))
            
            #now plot the others. Figure out what subplots to use
            plot_indices = np.array([i+1 for i in range(len(all_conditions)) if all_conditions[i] in conditions]) #shift plots we use by 1 since first one is already used up for max deut
            labels = conditions
            PlotFit_vs_length(x_pep, y_pep, params, Current_Isotope,  \
                        color=color, ax=ax[plot_indices],  fit_labels=labels, \
                            pepz ='', fontsize=fontsize, markersize=markersize )

        else:
            fig, ax = plt.subplots(len(all_conditions), 1) #we'll make teh axes have the same number of subplots for all. One more than # of conditions to account for max deut
            plt.subplots_adjust(hspace=0.65)
            fig.set_size_inches(2.0,1.4*len(ax))



            plot_indices = np.array([i for i in range(len(all_conditions)) if all_conditions[i] in conditions])
            labels = conditions
            PlotFit_vs_length(x_pep, y_pep, params, Current_Isotope,  \
                        color=color, ax=ax[plot_indices],  fit_labels=labels, \
                            pepz ='{}, z={}'.format(shifted_peptide, charge), fontsize=fontsize, markersize=markersize, )

        
        for i,a in enumerate(ax):
            if not a.has_data():
                a.remove()
            else:
                if i<len(ax)-1:
                    a.set_xlabel('')
                    a.set_ylabel('')
                    a.set_xticklabels([])
                    a.ticklabel_format(style='sci', axis='y', scilimits=(-1, 1))
    
        fig.savefig('{}/{}({})_z{}_spectra.png'.format(output_dir, pepstr, shifted_peptide, charge),dpi=300,bbox_inches='tight')
        
        plt.close(fig)

        conditions =  ast.literal_eval(fit_summary['Conditions'][0]) 
        labels = conditions
    
        fig2,ax2 = plt.subplots()
        if colorbar=='fracdeut':
            populations = Pop_vs_time(params, labels, fontsize=8, ax=ax2, color=color, maxdeut = maxdeut_fit[1]*maxdeut_fit[2], cbarlabel = 'Fracdeut')
        else:
            populations = Pop_vs_time(params, labels, fontsize=8, ax=ax2, color=color)
        ax2.set_title('{}, z={}'.format(shifted_peptide, charge))
        fig2.savefig('{}/{}({})_z{}_popvslen.png'.format(output_dir, pepstr, shifted_peptide, charge),dpi=300,bbox_inches='tight')
        plt.close(fig2)


def Pop_vs_time_multipeptide(filtered_df, pepz_list, directory, all_conditions, ncurves_dic, colors_dic, aa_offset=76):
    """
    pepz_list are the list of peptides and charges to plot. Each entry should be of the form ((pepstart, pepend), charge)
    ncruves_dic is a dictionary that tells, for each peptide, how many curves to use
    directory indicates the directory where the fit is stored
    colors_dic tells you what color to use for each peptide but the peptide nubmering should be shifted by aa_offset
    """
    if output_dir=='default':
        output_dir = '{}/OptimalNCurves'.format(directory) #where we save
    all_pepz = filtered_df[['charge', 'peptide_range']].drop_duplicates()
    for  i_pepz, pepz in all_pepz.iterrows():
        pepstr = pepz['peptide_range']
        peptuple = int(pepstr.split('-')[0]), int(pepstr.split('-')[1])
        charge = int(pepz['charge'])
        print((peptuple, charge))

        if (peptuple, charge) in pepz_list:
            #print((peptuple, charge))
            n_curves = ncurves_dic[(peptuple)]
            rep = 1 #in case there are multiple replicates, which do we plot? but for now, not using replicates
            #get Current_Isotope
            metadf_curr = filtered_df.loc[(filtered_df['charge']==charge) & (filtered_df['peptide_range']==pepstr)]
            Current_Isotope= hxex.get_na_isotope(metadf_curr['peptide'].to_list()[0],charge,mod_dict={})
            
            #load the fit results
            fit_summary = pd.read_csv('{}/{}_z{}_fit_summary.csv'.format(directory, pepstr, charge))
            import ast
            conditions =  ast.literal_eval(fit_summary['Conditions'][0])    
            n_spectra = len(conditions)
            
            



            #print('For peptide {} and z {}, opt n curves is {}'.format(pepstr, charge, n_curves))
            params = fit_summary['Best fit params'][n_curves-1]
            params = np.fromstring(params.strip("[]").replace("\n", " "), sep=" ")

            plot_indices = [i+1 for i in range(len(all_conditions)) if all_conditions[i] in conditions] #also include first axis which is max deut control

            shifted_peptide = (int(pepstr.split('-')[0])-aa_offset, int(pepstr.split('-')[1])-aa_offset)
            color = colors_dic[shifted_peptide]
            #peptide_ranges.append(ats_peptide)
            


            fracs = params[n_spectra + 2 * n_curves:]
            scalers = params[0:n_spectra]
            Ns = params[n_spectra:n_spectra + n_curves]
            mus = params[n_spectra + n_curves:n_spectra + 2 * n_curves]

            Ndeuts = [N*mu for (N, mu) in zip(Ns, mus)]
            ifold = np.argmin(Ndeuts)
            


            fracs_folded = []

            

            x_indices = np.array([i for i in range(len(all_conditions)) if all_conditions[i] in conditions])
            for ns in range(n_spectra):
                if conditions[ns]!='FullyDeutFromApril_inject_Today':
                    curr_fracs = fracs[ns*n_curves:ns*n_curves+n_curves]
                    curr_fracs = curr_fracs / np.sum(curr_fracs)
                    fracs_folded.append(curr_fracs[ifold])
            #fracs_folded = [ff/np.max(fracs_folded) for ff in fracs_folded]
            ax.plot(x_indices, fracs_folded, color = color, linestyle = '-')
            ax.scatter(x_indices, fracs_folded, color = color, label = '{}-{}'.format(shifted_peptide[0], shifted_peptide[1]), marker = markers[ii], s=200)

            if len(Ndeuts)==3: #find element corresponding to intermediate deuteration
                iint = [jj for (jj, nd) in enumerate(Ndeuts) if min(Ndeuts)<nd<max(Ndeuts)][0]
                #print(iint)
                fracs_int = [] #fraction in the intermeidate state in case of three states

                for ns in range(n_spectra):
                    if conditions[ns]!='FullyDeutFromApril_inject_Today':
                        curr_fracs = fracs[ns*n_curves:ns*n_curves+n_curves]
                        curr_fracs = curr_fracs / np.sum(curr_fracs)
                        fracs_int.append(curr_fracs[iint])
                ax.plot(x_indices, fracs_int, color = color, linestyle = ':', alpha=0.5)
                ax.scatter(x_indices, fracs_int, edgecolors = color, facecolors='none',marker = markers[ii], s=200, )


            #print('For pepz {}, fracs_folded = {}'.format((peptuple, charge), fracs_folded))
            print(x_indices)
            ii+=1

    ax.set_xticks(np.arange(0, len(all_conditions)), labels=all_conditions)
    ax.legend(fontsize=10,loc='upper left')
    #ax.set_ylabel('Frac folded/max')
    ax.set_ylabel('Frac folded')