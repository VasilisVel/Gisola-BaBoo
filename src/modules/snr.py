#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#    Copyright (C) 2021 Fountoulakis Ioannis
#    Copyright (C) 2026 Velentzas Vasilis (Gisola-BaBoo modifications)

#    This file is part of Gisola-BaBoo, which is based on Gisola.

#    Gisola is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, 
#    or any later version.

#    Gisola is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.

#    You should have received a copy of the GNU General Public License
#    along with Gisola.  If not, see <https://www.gnu.org/licenses/>.

import numpy as np
from obspy.signal.trigger import classic_sta_lta
import sys, os, inspect
currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)

import config

def check(trace):
    """
    The main function
    """
    try:
        # work on a copy
        # leave original signal untouched
        tr=trace.copy()

        result=getSNR(tr)
        config.logger.info('SNR check for {} passed: {}'.format(trace,result))
        return result
    except:
        config.logger.exception('SNR check error occurred for ' + trace.id)
        return False  

def trigCalc(trace, STA = 1, LTA = 60, threshold=20):
   """
   Simple STA/LTA trigger Algorithm
   [Inputs]:
   trace: Obspy trace
   STA-LTA in seconds
   threshold: For Pick detection
   [Output]:
   start_spot: trigger position
   """
   #Detrend-demean the trace
   trace.detrend('demean')
   trace.detrend('linear')

   #Sampling rate
   df = trace.stats.sampling_rate

   #Filter the signal (Bandpass 2-15 Hz
   trace.filter('bandpass', freqmin=2.0, freqmax=15.0)

   #Do the STA/LTA (trace!!)
   cft = classic_sta_lta(trace.data, int(STA*df), int(LTA*df))

   #Check where in the cft the values exceed the STA_threshold
   start_spot = np.where(cft>=threshold)

   return [start_spot[0], cft]


def SNRampl(trace, start_spot, a_time=10):
   """
   Simple SNR based on amplitude.
   [Inputs]:
   trace: Obpsy trace
   start_spot: trigger position
   a_time (sec): time around the trigger for the SNR calculation
   [Output]:
   SNR value
   """
   df = trace.stats.sampling_rate

   #Translate the seconds in number of points
   slice_pos = int(a_time * df)
   noise_window = trace.data[(start_spot-slice_pos):start_spot]
   signal_window = trace.data[start_spot: (start_spot + slice_pos)]

   #Calculate the SNR(Signal to Ratio) by dividing the RMS amplitude values
   Srms = np.sqrt(1/len(signal_window) * np.sum(np.square(signal_window)))
   Nrms = np.sqrt(1/len(noise_window) * np.sum(np.square(noise_window)))

   SNR = Srms/Nrms

   return SNR


def getSNR(trace, snr_threshold = 5):
  """
  [Inputs]:
  trace: Obspy trace
  [Outputs]:
  True or False
  """
  #Check if the signal has triggers
  trigs = trigCalc(trace, STA = 1, LTA = 20, threshold=8)

  #No triggers
  if len(trigs[0])==0:
     return False
  else:
  #We have trigger
     SNR = SNRampl(trace, trigs[0][0], a_time=5)

     if SNR < snr_threshold:
        return False
     else:
        return True

