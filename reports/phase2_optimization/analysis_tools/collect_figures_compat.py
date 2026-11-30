"""Adapt only Matplotlib's renamed boxplot label keyword; data unchanged."""
import inspect
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reproductions.phase2_optimization import collect_figures
original=plt.boxplot
def compatible_boxplot(*args,**kwargs):
 if 'labels' in kwargs and 'tick_labels' in inspect.signature(original).parameters:kwargs['tick_labels']=kwargs.pop('labels')
 return original(*args,**kwargs)
plt.boxplot=compatible_boxplot
if __name__=='__main__':collect_figures.main()
