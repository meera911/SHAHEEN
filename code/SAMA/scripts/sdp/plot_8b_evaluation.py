#!/usr/bin/env python3
"""Export figures from measured validation and fresh-test counts, without CUDA."""
import csv
import json
from pathlib import Path
from finetune_8b_v3 import OUT


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    evaluation=json.loads((OUT/'evaluation.json').read_text())
    training=json.loads((OUT/'train_result.json').read_text())
    points=sorted((int(path.stem.rsplit('_',1)[1]),json.loads(path.read_text())) for path in OUT.glob('validation_step_*.json'))
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.4),layout='constrained')
    axes[0].plot([step for step,_ in points],[value['correct'] for _,value in points],marker='o',color='#0a4d8c')
    axes[0].axvline(training.get('selected_optimizer_step',training['optimizer_steps']),color='#d4860c',ls='--',label='Selected checkpoint')
    axes[0].set(xlabel='Optimizer update',ylabel='Correct category IDs',ylim=(0,15),title='Validation: 15 videos')
    axes[0].legend(frameon=False);axes[0].grid(alpha=.2)
    values=[evaluation[key]['correct'] for key in ['base','adapted']]
    bars=axes[1].bar(['Original 8B','Experimental adapter'],values,color=['#667085','#0a4d8c'])
    for bar,key in zip(bars,['base','adapted']):
        value=evaluation[key]
        axes[1].text(bar.get_x()+bar.get_width()/2,bar.get_height()+.2,str(value['correct'])+'/'+str(value['videos']),ha='center')
    axes[1].set(ylabel='Correct category IDs',ylim=(0,15),title='Fresh test: '+str(evaluation['base']['videos'])+' videos')
    note='Normal clips flagged: base '+str(evaluation['base']['normal_false_positives'])+'/'+str(evaluation['base']['normal_videos'])+'; adapter '+str(evaluation['adapted']['normal_false_positives'])+'/'+str(evaluation['adapted']['normal_videos'])
    axes[1].set_xlabel(note,fontsize=9)
    fig.suptitle('SHAHEEN SAMA-8B: measured experimental results')
    for extension in ['png','svg']:fig.savefig(OUT/('validation_and_test.'+extension),dpi=180)
    plt.close(fig)
    rows=[json.loads(path.read_text()) for path in sorted((OUT/'fresh_test').glob('*.classification.json'))]
    labels=[f'SDP-{i:02d}' for i in range(1,21)]
    fig,axes=plt.subplots(1,2,figsize=(13,6),layout='constrained')
    for axis,variant in zip(axes,['base','adapted']):
        matrix=np.zeros((20,20),dtype=int)
        for row in rows:matrix[int(row['reference'][-2:])-1,int(row[variant][-2:])-1]+=1
        axis.imshow(matrix,cmap='Blues',vmin=0,vmax=max(1,int(matrix.max())))
        axis.set(xticks=range(20),yticks=range(20),xticklabels=labels,yticklabels=labels,
            xlabel='Predicted category',ylabel='Supplied reference category',title=variant.capitalize())
        axis.tick_params(axis='x',labelrotation=90,labelsize=7);axis.tick_params(axis='y',labelsize=7)
        for y,x in zip(*np.nonzero(matrix)):axis.text(x,y,str(matrix[y,x]),ha='center',va='center',fontsize=8,color='white')
        with (OUT/(variant+'_confusion.csv')).open('w',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['reference/prediction']+labels)
            for label,counts in zip(labels,matrix):writer.writerow([label]+counts.tolist())
    fig.suptitle('Fresh-test category counts; empty reference rows have no evaluated examples')
    for extension in ['png','svg']:fig.savefig(OUT/('category_confusion.'+extension),dpi=180)
    plt.close(fig)
    path=OUT/'evaluation.html';document=path.read_text()
    if 'validation_and_test.png' not in document:
        document+='<h2>Measured counts</h2><p>Constrained output formatting is used for both models. The small test does not establish camera-independent accuracy.</p><img src="validation_and_test.png" alt="Validation and fresh-test counts" style="width:100%"><img src="category_confusion.png" alt="Base and adapted category confusion counts" style="width:100%">'
        path.write_text(document)
    print('Saved measured validation/test figures and confusion CSVs.')


if __name__=='__main__':main()
