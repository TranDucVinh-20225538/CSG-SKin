"""Assemble paper_b.tex from src/ and the generated tables. Re-run after regenerating tables."""
import re,os
D=os.path.dirname(os.path.abspath(__file__))
rd=lambda p:open(os.path.join(D,p)).read()
mt=rd('main_tables.tex'); parts=dict(re.findall(r'%(T\d)\n(.*?)(?=\n%T\d\n|\Z)',mt,re.S))
g1=dict(re.findall(r'%(G\d)\n(.*?)(?=\n%G\d\n|\Z)',rd('r1fix_tables.tex'),re.S))
w4=dict(re.findall(r'%([A-Z]\d)\n(.*?)(?=\n%[A-Z]\d\n|\Z)',rd('wo44_tables.tex'),re.S))
# the earlier clinical table moves to the appendix as the acceptance / per-run range table
old=parts.pop('T4')
old=old.replace('label{tab:clin}','label{tab:clinacc}').replace('\\begin{table}[t]','\\begin{table}[ht]')
old=old.replace('Calibration, confident melanoma errors and acceptance (last checkpoint).','Melanoma acceptance and per-run ranges (last checkpoint), with the measures of the earlier evaluation.')
old=old.replace('(six shared classes; bal.\\ acc not computed for the single-head configuration)','(six shared classes; single-head balanced accuracy is in Table~\\ref{tab:clin})')
old=old.replace('MEL acc.','MEL accepted').replace('PAD acc.','PAD accepted (ISIC-test thr.)')
old=old.replace(', with the measures of the earlier evaluation.','.')
old=old.replace('with a $95\\%$ percentile interval from resampling them (five-head rows only)','with a $95\\%$ percentile interval from resampling them (five-head rows only; it reflects variation between seeds, not between melanoma images)')
old=old.replace('($83$ per run in Fitzpatrick17k, $113$ in SD-198)','($83$ in Fitzpatrick17k, $113$ in SD-198, the same images in every run)')
def sub1(t,a,b):
    assert t.count(a)==1,(t.count(a),a[:60]); return t.replace(a,b)
T1=parts['T1']
i=T1.index(' & best-val & 0 & 3/5'); j=T1.index('\\addlinespace',i)
T1=T1[:i]+g1['G1'].strip()+'\n'+T1[j:]
cap0=T1[T1.index('\\caption{'):T1.index('\\label{tab:main}')]
T1=T1.replace(cap0,r'''\caption{Mahalanobis AUROC (OOD set positive, ISIC test negative; chance $0.5$), seed means over five seeds (42, 52, 62, 72, 82); below each $\lam=2$ row, the $95\%$ seed $t$-interval. Gate: runs with in-distribution (ID) balanced accuracy (eight classes) $\ge0.528$. Probe: held-out domain probe (chance $0.5$; --: not computed). Bold: inverted by the inversion rule (Section~\ref{sec:measure}; pooled intervals in Appendix Table~\ref{tab:pooled}). Best-val: highest plain validation accuracy. $^\dagger$Stored last checkpoints (Section~\ref{sec:model}). $^\ddagger$Means over the runs that meet the gate only, without intervals; the inversion rule is not applied (all runs: Appendix Table~\ref{tab:s09bv}).}
''')
parts['T1']=T1
T2=parts['T2']
i=T2.index('five-head & best-val & 3/5, 2/5'); j=T2.index('\\addlinespace',i)
T2=T2[:i]+g1['G2'].strip()+'\n'+T2[j:]
cap0=T2[T2.index('\\caption{'):T2.index('\\label{tab:paired}')]
T2=T2.replace(cap0,r'''\caption{Paired change, $\lam=2$ minus $\lam=0$ (same seed): mean over five seeds and, below it, the $95\%$ seed $t$-interval. PAD: PAD held-out; ID: in-distribution balanced accuracy. Gate: runs meeting the gate at $\lam=0$ and at $\lam=2$. The epoch-29 row compares both arms at the same epoch. $^\ddagger$Only seed 72 meets the gate in both arms; its single difference is shown, without interval. Holm adjustment of the ten last-checkpoint contrasts: Section~\ref{sec:measure}.}
''')
parts['T2']=T2
parts['T5']=g1['G3']
parts['T3']=parts['T3'].replace('\\begin{table}[t]','\\begin{table}[ht]')
perseed=r"""\begin{figure}[ht]
\centering
\includegraphics[width=\textwidth]{figures/fig_perseed.pdf}
\caption{Per-seed Mahalanobis AUROC, $\lam=0$ (grey) and $\lam=2$ (red); one line per seed. (a, b)
single-head configuration at epochs 9, 19, 29 and the last checkpoint on PAD held-out and MED-NODE.
The $\lam=0$ ``last'' points are the stored last checkpoints (Section~\ref{sec:model}). (c) Best-val and
last checkpoints on PAD held-out for both configurations; hollow markers: best-val runs below the accuracy gate. Dashed line: chance.}
\label{fig:perseed}
\end{figure}"""
at=rd('app_tables.tex'); blocks=at.split('\\begin{table}')[1:]; blocks=['\\begin{table}'+b for b in blocks]
screen=[b for b in blocks if 'label{tab:screen}' in b]; pooled=[b for b in blocks if 'label{tab:pooled}' in b]; mapt=[b for b in blocks if 'label{tab:map}' in b]; r3=[b for b in blocks if any('label{'+k+'}' in b for k in ('tab:fail','tab:accept','tab:split','tab:variants'))]; per=[b for b in blocks if not any('label{'+k+'}' in b for k in ('tab:screen','tab:pooled','tab:map','tab:fail','tab:accept','tab:split','tab:variants'))]
r3=r3+[g1['G4'],g1['G5']]
per=[b.replace('(zero-shot balanced accuracy was not computed for the single-head configuration)','(single-head balanced accuracy is given as a seed mean in Table~\\ref{tab:clin})') for b in per]
app=rd('src/appendix.tex').replace('%%APP_SCREEN','\n'.join(screen)).replace('%%APP_PERSEED',old+'\n'+'\n'.join(per)).replace('%%APP_MAP','\n'.join(mapt)).replace('%%APP_R3','\n'.join(r3))
app=app.replace('%%APP_WO44','\n'.join([w4['E1'],w4['A1'],w4['M1'],perseed,w4['E2']]))
body=rd('src/body.tex')
body=body.replace('%%APPENDIX',app)
body=body.replace('%%POOLED','\n'.join(pooled).replace('[ht]','[t]'))
body=body.replace('%%A0','% generated by tools/wo44_tables.py\n'+w4['A0'].strip())
body=body.replace('%%C1','% generated by tools/wo44_tables.py\n'+w4['C1'].strip())
for k,v in parts.items(): body=body.replace('%%'+k,'% generated by dann_prep/scripts/main_tables.py\n'+v.strip())
for a,b in [('OOD ECE','ECE PAD'),('$113$ (SD-198) per run.','$113$ (SD-198), the same images in every run.'),('constant floor (reversal weight at least $0.2$ from the first step)','floored schedule (Section~\\ref{sec:model})'),('bank, constant floor','bank, floored'),
            ('inverted under Rule A','inverted by the inversion rule'),('(Rule A, Section','(inversion rule, Section'),('Rule A','the inversion rule'),
            ('five-head & best-val & [0.520','five-head & best-val$^\\S$ & [0.520'),('$^{*}$ inverted by the inversion rule.}','$^{*}$ inverted by the inversion rule. $^\\S$All five runs, of which three ($\\lam=0$) and two ($\\lam=2$) meet the gate; not used for claims.}')]:
    body=body.replace(a,b)
body=body.replace('Appendix Table~\\ref{tab:pooled}','Table~\\ref{tab:pooled}')
open(os.path.join(D,'paper_b.tex'),'w').write(rd('src/preamble.tex')+'\n'+body)
print('ok',len(body.splitlines()))
