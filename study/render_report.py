"""Typeset the report for the archived experiment. The text records the released numbers."""
from pathlib import Path
import csv
import json
from xml.sax.saxutils import escape
from PIL import Image
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output/pdf/Path_consistency_for_object_association.pdf'
OUT.parent.mkdir(exist_ok=True,parents=True)
try:
    import matplotlib
    FONT=Path(matplotlib.get_data_path())/'fonts/ttf'
except ImportError:
    FONT=next((ROOT/'.venv').glob('lib/python*/site-packages/matplotlib/mpl-data/fonts/ttf'))
for key,name in [('Body','DejaVuSans'),('Strong','DejaVuSans-Bold'),
        ('Serif','STIXGeneral'),('SerifB','STIXGeneralBol'),('Italic','DejaVuSans-Oblique'),
        ('Code','DejaVuSansMono')]:
    pdfmetrics.registerFont(TTFont(key,str(FONT/(name+'.ttf'))))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Strong',italic='Italic',boldItalic='Strong')
W,H=A4
L=47
R=W-L
M=R-L
navy='#142D40'
text='#243F51'
muted='#52697B'
teal='#007569'
blue='#315EAB'
pale='#E9F5F2'
grey='#EDF2F4'
rust='#A33C23'
line='#C9D6DC'
c=Canvas(str(OUT),pagesize=A4,pageCompression=1)
c.setTitle('Path consistency for object association')
c.setSubject('Controlled GNN training, offline link correction and exact computational shortcuts')
with (ROOT/'team.csv').open(encoding='utf-8-sig',newline='') as f:
    team=list(csv.DictReader(f))
byline=', '.join(r['name'] for r in team)
c.setAuthor(byline)
c.setCreator('Project report generator')
page=0
y=0

def label(s,x,y,size=10,font='Body',col=navy,align='left'):
    c.setFillColor(colors.HexColor(col))
    c.setFont(font,size)
    operation={'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align]
    operation(x,H-y,s)

def rule(x1,x2,top,col=line,lw=.55):
    c.setStrokeColor(colors.HexColor(col))
    c.setLineWidth(lw);c.line(x1,H-top,x2,H-top)

def rect(x,top,w,h,col):
    c.setFillColor(colors.HexColor(col));c.rect(x,H-top-h,w,h,fill=1,stroke=0)

def flow(s,size=10.05,lead=14.25,gap=8,col=text,font='Body',x=L,width=M):
    global y
    para=Paragraph(s,ParagraphStyle('p',fontName=font,fontSize=size,leading=lead,
            textColor=colors.HexColor(col),allowWidows=0,allowOrphans=0,
            spaceBefore=0,spaceAfter=0,splitLongWords=0))
    _,h=para.wrap(width,1000)
    para.drawOn(c,x,H-y-h)
    y+=h+gap

def h(s):
    global y
    y+=4
    flow(s,13,16.5,6,navy,'Strong')

def deck(s):
    flow(s,11.65,16.3,12,muted)

def note(s):
    flow(s,9.0,12.5,10,muted)

def gap(value):
    global y
    y+=value

def end():
    print('page',page,'content end',round(y,1),'bottom clearance',round(785-y,1))
    if y>788:
        print('OVERFLOW',page)
    c.showPage()

def begin(section,title,lead=None):
    global page,y
    if page:
        end()
    page+=1
    c.bookmarkPage('page'+str(page))
    c.addOutlineEntry(title,'page'+str(page),level=0)
    label('AI THROUGH THE LENS OF MATHEMATICS',L,34,8.25,'Strong',teal)
    label(section.upper(),R,34,8.25,'Strong',muted,'right')
    rule(L,R,45)
    rule(L,R,792)
    label('Path consistency for object association',L,811,8.1,'Body',muted)
    label('RESEARCH REPORT    /    '+str(page).zfill(2),R,811,8.1,'Strong',muted,'right')
    y=61
    flow(title,29.4,31.5,9,navy,'SerifB')
    if lead:
        deck(lead)

def table(cols,rows,widths,rowh=20,selected=(),size=9.4):
    global y
    assert len(cols)==len(widths)
    scale=M/sum(widths)
    widths=[x*scale for x in widths]
    for j,items in enumerate([cols]+rows):
        chosen=j-1 in selected
        if j==0:
            rect(L,y,M,rowh,navy)
        elif chosen:
            rect(L,y,M,rowh,pale)
        x=L
        for i,(s,w) in enumerate(zip(items,widths)):
            font='Strong' if j==0 or chosen else 'Body'
            col='#FFFFFF' if j==0 else teal if chosen else navy
            z=size if j else min(8.7,size)
            if pdfmetrics.stringWidth(s,font,z)>w-10:
                print('cell width',page,j,i,s,'need',round(pdfmetrics.stringWidth(s,font,z)+10,2),'have',round(w,1))
            label(s,x+6 if i==0 else x+w-6,y+rowh/2+.345*z,z,font,col,'left' if i==0 else 'right')
            x+=w
        y+=rowh
        if j: rule(L,R,y,lw=.45)
    y+=10

def img(path,w,hh=None,after=6):
    global y
    with Image.open(path) as a:
        x,z=a.size
    height=w*z/x
    if hh and height>hh:
        w*=hh/height
        height=hh
    c.drawImage(str(path),L+(M-w)/2,H-y-height,w,height,mask='auto')
    y+=height+after

def eq(name,h=32):
    img(ROOT/'artifacts/equations'/(name+'.png'),M-34,h,11)

def fig(name,caption,w=M,height=226):
    img(ROOT/'artifacts/figures'/(name+'.png'),w,height,6)
    note(caption)

def ref(n,authors,title,url):
    global y
    label('['+str(n)+']',L,y+9.1,9.5,'Strong',teal)
    flow('<b>'+escape(authors)+'</b>  <link color="'+blue+'" href="'+escape(url)+'">'+escape(title)+'</link>',
         9.35,13.1,6,navy,x=L+24,width=M-24)

begin('Findings','Path consistency for object association',
      'Can a graph neural network make better matches by checking whether different routes through a video lead to the same person?')
flow(escape(byline),10.7,14.2,11,teal,'Strong')
flow('When two people cross, a direct match can swap their identities. We tested whether intermediate observations can resolve the ambiguity using equations from diagram verification [1].')
fig('09-crossing','<b>Figure 1.</b> Synthetic clip 8, seed 11. Solid lines trace two people. Dashed lines show the predicted matches from frame 5 to 10. The demo also shows a harmful correction.',height=170)
h('The effect depends on when we use the equations')
table(['Experiment','Reference','With DFS','Change (pp)'],[
    ('Training on synthetic clips','86.967%','86.920%','−0.047'),
    ('Offline votes on MOT17','89.003%','89.591%','+0.588'),
    ('Transfer to MOT20','86.082%','87.186%','+1.104')],[210,88,95,108],23,(2,),10)
note('Mean link micro-F1 versus supervision alone. Changes are in percentage points (pp).')
flow('<b>During training,</b> a depth-first search (DFS) selected a complete set of checks for exact path independence. Its squared penalty lowered an independent path residual by 37.3% but did not improve link F1. Our random control also implies exact agreement at zero loss.')
flow('<b>After training,</b> the frozen model gained 1.10 pp on four held-out MOT20 scenes when other paths voted on each link. Random paths also helped. DFS beat them by 0.14 pp. The simple track assembler showed no reliable identity gain.')
flow('<b>Where to start.</b> With the same 40 pairs of branches, starting at their split improved F1 by 0.401 pp over the two initial frames in a separate test on seven MOT15 videos (page 12).')
flow('<b>Computational result.</b> For fixed gaps on a complete time window, we evaluated the same loss in linear work. At 128 frames a full GPU training step fell from 58.7 to 17.0 ms.')

flow('<b>Pretrained tracker.</b> In an exploratory test on MOT17 train, an adapted vote raised IDF1 by 0.389 points and reduced identity switches from 498 to 479 (pages 13–14).')

begin('01    Mathematical model','What a path equation guarantees',
      'A missing object makes a correspondence irreversible. The algebra must allow a detection to disappear and a new person to arrive.')
h('Two graphs play different roles')
flow('The time graph has one vertex per frame. Edges point forward by 2, 3 or 5 sampled steps. On each edge a shared graph neural network (GNN) exchanges messages between detections in the two frames. It emits a row-stochastic matrix. Each row distributes probability over the target detections and the absorbing no-match state ⊥.')
eq('kernel',18)
flow('Products act on row vectors from left to right. In code, all frames are padded to the same capacity. Dummy detections and ⊥ go to ⊥ with probability one. Under strict consistency, all parallel paths have the same product. If person B enters after frame zero, routes can disagree about B while agreeing on all earlier arrivals.')
h('Why the search starts in every frame')
flow('For each start s, take the first DFS route to each reachable u. Write its product as C<sub>su</sub>. Check the following equation for every reachable edge u → v that is outside that search tree [1].')
eq('check',17)
flow('Tree edges already satisfy it by construction. If a path prefix equals the reference at u, extending it by the edge gives the reference at v. Induction proves equality for every path, with no inverse required. One shared root can miss a new arrival. The algorithm visits every possible source.')
h('A smaller exact set for this graph')
flow('For a displacement of five, connect the three words (5), (2, 3) and (3, 2) with two equations. For six, equate (2, 2, 2) with (3, 3). Replace all 5s, commute adjacent 2s and 3s, and replace triples of 2s until at most two remain. The total displacement fixes this normal form uniquely.')
eq('min',16)
flow('This bound is tight for fixed path-equality queries. With too few checks in one interval, distinct route classes can disagree there while all outside edges map to ⊥. The full proof in <b>THEORY.md</b> uses the connected components of an open reachability interval, following the theory of acyclic homotopy bases [2, 3].')
table(['16-frame graph','Count'],[('Undirected fundamental cycles','23'),('Minimum fixed equality queries','32'),('All-source DFS comparisons','122'),('All unordered parallel path pairs','10,365')],[385,116],18,(1,),9.3)
note('Any two distinct comparisons connect the three words of length five. At six there is only one choice. The random controls also contain a full basis on this graph.')

begin('02    Primary experiment','Does regularization improve F1?',
      'We compared DFS with fresh random path pairs. Each method uses the same number of comparisons at each pair of endpoints.')
flow('We independently generated 1,024 training, 128 validation and 512 test clips. Each has 16 frames, 5 to 12 latent identities, noisy positions and four appearance features. Two similar people cross. Others can arrive or leave once. Detection order is shuffled. Only the training labels and evaluator use identity information.')
flow('The 3,291-parameter GNN computes edge features, aggregates competing messages at both endpoints and predicts real links plus a rejection logit. It receives labels on 10.01% of frame pairs, or 27,148 source rows. Cross-entropy (CE) anchors the model. The extra term averages a squared difference per real source detection.')
eq('loss',43)
flow('Both sets of 122 checks are complete on this graph (page 2). Monte Carlo (MC) redraws them at each update. Initialization, examples and label masks are paired. We chose the weight on validation using seed 101, then trained for 500 AdamW updates at learning rate 0.003. Both methods selected λ = 1.')
table(['Model','Link F1','Seed SD (pp)','Gap 5 F1','Residual','ms/step'],[
 ('Supervised CE','86.967%','0.108','76.23%','0.1192','4.84'),
 ('Random pairs','86.938%','0.074','75.84%','0.0716','6.42'),
 ('All-source DFS','86.920%','0.066','75.79%','0.0747','5.51')],[133,79,90,73,69,57],20,(2,),9.15)
fig('01-paired-training','<b>Figure 2.</b> Each dot is a paired seed. Intervals resample whole test clips jointly across methods and resample training seeds, with 5,000 replicates. Shared test clips make link-level error bars inappropriate.',height=154)
flow('The three planned runs gave DFS minus MC of −0.025 pp. Including seven repeats gave <b>−0.018 pp</b> with a crossed 95% interval of [−0.040, +0.003]. DFS beat MC in two of ten runs. The held-out residual dropped, while correct long-gap links became slightly less frequent than under CE.')
note('Probes sample up to eight pairs per endpoint independently of training. Timings are measured on Apple MPS and exclude path-plan setup. All models use a validation-calibrated partial assignment. Details appear in the experimental record.')

begin('03    Inference experiment','Let other paths vote on a link',
      'After seeing the primary result, we fixed the trained GNN and used the path equations to revise its predictions. This is a separate exploratory experiment.')
h('How to obtain evidence without an inverse')
flow('Keep only real-to-real scores in each transition. Write R for products of these blocks. Because ⊥ is absorbing, a path that loses its object contributes no further mass. Suppose a checked route p consists of a prefix a, an edge e and a suffix b. The other route q must omit e. Differentiating their matrix inner product yields a vote for the edge.')
eq('vote',24)
flow('The transpose transports scores back to the endpoints of e. The expression omits the scored matrix itself. For a direct edge against two steps, this reduces to multiplying the two alternative transition matrices. Apply the same rule on either side and exclude shared edges from voting for themselves.')
flow('Average eligible votes for one edge into V and use zero when none exist. For each source detection, normalize the adjusted row including the original no-match column.')
eq('update',39)
h('A worked example')
flow('In the crossing shown on page 1, five checks can vote for the link from frame 5 to 10. The first person’s preferred target changes. Each target is assigned at most once.')
table(['Person A','To A','To B'],[
    ('Original probability','0.189','0.707'),
    ('Mean vote','0.570','0.233'),
    ('Adjusted probability at β = 2','0.503','0.444')],[305,98,98],20,(2,),9.5)
flow('Each real link earns its score minus a cost τ. Maximum-weight assignment with a rejection option per row allows unmatched sources. Link F1 is twice the true positive count divided by predicted plus true links. Replacing a true link with a wrong one gives a false positive and a false negative.')
h('A fresh test of the inference rule')
flow('On 1,024 new synthetic clips with β = 2, mean link F1 rose from 86.61% to 88.79% with DFS. Using every pair of paths of at most two edges gave 88.98%. On an irregular graph deliberately constructed to remove those short pairs, DFS gained 0.77 pp. An undirected forest was stronger in a three-seed follow-up on that graph.')
note('Votes are heuristic. The interactive example shows how shared errors can also introduce a swap.')


begin('04    Real detections','What transfers to another dataset?',
      'The model uses boxes and detector confidence. No pixels, image embeddings or annotated identities enter its features.')
flow('<b>MOT17 [7].</b> Each fold held out one of seven training scenes, used the next for validation and trained on the other five with 10% of pairs labelled. We kept FRCNN detections with confidence ≥ 0.5. The 98 disjoint clips contain 17,018 detections. Both studies sample every round(FPS / 7.5) frames. Training used 250 AdamW steps with four clips per batch.')
flow('<b>MOT20 [8].</b> We trained three supervised models on all seven MOT17 scenes. We fixed β = 2 and τ = 0.35 before predicting on four MOT20 training videos. We kept all public boxes because the binary score filter would discard over 98% in two scenes. The 185 clips contain 219,705 detections.')
fig('02-video-transfer','<b>Figure 3.</b> DFS votes versus supervised matching, averaged across three seeds per scene. A separate MOT17 scene selected each vote weight. On MOT20 the prespecified primary comparison used the height tree on page 9 (+1.099 pp). The original DFS was a planned comparison (+1.104 pp).',height=188)
table(['Link micro-F1','Supervised','Random votes','DFS votes','Height tree'],[
  ('MOT17','89.00%','89.42%','89.59%','89.70%'),
  ('MOT20','86.08%','87.05%','87.19%','87.18%')],[125,86,110,85,95],21,(1,),9.4)
flow('<b>How labels are built.</b> At each sampled time, associate boxes to marked class-1 pedestrians by maximum-cardinality matching at intersection over union (IoU) of at least 0.50, with total IoU as the tiebreaker. Unmatched detections get singleton labels and never become positive links. A target is correct only if it represents the same annotated pedestrian.')
flow('Leaving out each MOT20 scene in turn gave pooled DFS gains of +1.05 to +1.13 pp. By comparison, MOT17 link F1 after regularized training was 88.92% for DFS and 88.91% for random checks. Detection and labelling errors remain possible. Official challenge filtering and evaluation differ.')
note('The test units are clips for synthetic data and videos for real data. Neighbouring clips in a video share context. The seven training folds overlap. We do not count 394,040 reference links in MOT20 as independent experiments.')

begin('05    Downstream evaluation','Better links can still lose identity',
      'A correct long jump can improve pairwise matching. A single false join can also connect two people for the rest of the video.')
fig('03-identity','<b>Figure 4.</b> DFS votes minus the original supervised model. The first three rows report link micro-F1. The other two use identity matches over a 16-step clip or an entire sampled sequence. Positive link gains do not carry through consistently.',height=201)
h('A fixed decoder for every method')
flow('For whole videos, slide a 16-step window by eight steps. Assign each eligible edge to the window whose centre is closest to its midpoint. Sort accepted links by descending probability and merge two track components only if they share no frame. Retain singleton detections. This greedy decoder sees future frames and can lock in an early error.')
flow('For each predicted ID and annotated ID, count frames where their boxes overlap at IoU ≥ 0.50. Maximize the sum M of those counts under a one-to-one assignment of entire identities [9]. Score 2M divided by all predicted plus all annotated pedestrian boxes, including pedestrians the detector missed.')
table(['Sampled video identity score','Supervised','DFS votes','Change (pp)'],[
 ('MOT17','48.69%','48.26%','−0.43'),
 ('MOT20','34.32%','34.35%','+0.03')],[207,90,92,112],20,(),9.35)
flow('For MOT20, DFS recovered about 8,193 correct pairwise links per seed and lost about 3,571. At the video level, just one of the three seeds improved. On MOT17 the video score fell in all three runs. The experiment supports an offline link correction method. It provides no consistent evidence for superior tracking of whole identities.')
note('The decoder uses the same sampled frames as the link experiment and includes cross-window edges. Its identity calculation follows the IDF1 matching principle. Frame subsampling, discarded tails and ignore-region handling make these custom research scores.')

begin('06    Controls','How much does the path choice matter?',
      'Use the same supervised probabilities and a vote weight of two for every method. The original training and the fixed transfer estimates stay unchanged.')
fig('10-fixed-votes','<b>Figure 5.</b> Fixed-weight improvements over the supervised model. The split-only variant keeps the 40 DFS checks whose first edges differ. It was evaluated after the main analysis. A positive result for this subset needs independent confirmation.',height=193)
flow('<b>One forest.</b> Form a spanning forest of the undirected time graph, preferring shorter gaps. Each chord gives one cycle. Traverse backward edges by transpose to obtain evidence. The method can exploit cycles that do not correspond to directed path pairs. It has no general verification guarantee.')
flow('<b>Random controls.</b> Across eight path draws per model, the mean MOT20 link score was 87.05%. DFS was higher by 0.13 pp on average. Even pooling the eight draws gave 87.09%. Changing the tree or weighting the same routes differently can matter as much as drawing more of them.')
table(['Fixed β = 2 on MOT20','Checks','Link F1','Change vs. CE'],[
  ('Supervised model','0','86.082%','0.000 pp'),
  ('One spanning forest','23 cycles','86.744%','+0.662 pp'),
  ('DFS','122','87.186%','+1.104 pp'),
  ('Minimum DFS subset','32','87.268%','+1.186 pp'),
  ('Split only','40','87.335%','+1.253 pp')],[204,82,93,122],19,(2,),9.3)
flow('<b>Where the change comes from.</b> Keeping the original conditional target distribution and changing only rejection probability gave 86.23% on MOT20. Keeping rejection probability and changing the target distribution gave 87.06%. Most of the gain comes from choosing a different target.')
note('The minimum and split-only subsets are exploratory. Tree choice is not universally dominant. On the irregular synthetic graph with three seeds, the single-forest heuristic reached 89.00% versus 88.73% for DFS.')

begin('07    Computation','Reuse repeated prefixes exactly',
      'When every edge for a fixed set of positive time gaps is present, the work needed to evaluate the ordered all-source DFS loss grows linearly with clip length.')
flow('Increasing-order DFS finds the lexicographically first gap word. Remove each shared initial step of minimum length m. For gaps 2, 3 and 5 only four templates remain.')
table(['Displacement','Left word','Right word','Shifts in 16 frames'],[
 ('5','(2, 3)','(3, 2)','11'),('5','(2, 3)','(5)','11'),
 ('6','(2, 2, 2)','(3, 3)','10'),('8','(2, 2, 2, 2)','(3, 5)','8')],[114,117,105,165],18,(),9.4)
flow('These 40 pairs represent 122 checks. F<sub>i</sub> is the observed block from i − m to i. Sum normalized prefix Gram matrices at i, omitting the second term for the first m frames.')
eq('gram',33)
flow('For the product difference Δ, the summed loss is tr(ΔᵀW<sub>i</sub>Δ). Differentiate through W. For votes set D<sub>i</sub> to the identity and keep all vote counts. A parallel prefix scan has logarithmic depth. See <b>THEORY.md</b>, Section 8.')
fig('04-lag-scaling','<b>Figure 6.</b> Median and interquartile range over nine blocks, four clips per batch, 12 real states and one absorbing state. Log scales. Timings exclude the GNN, graph setup and assignment.',height=173)
flow('At 128 frames, CPU time fell from 112.1 to 9.6 ms and GPU time from 53.3 to 11.0 ms. The maximum absolute gradient difference was below 3 × 10⁻¹⁰. Missing edges invalidate this template argument.')
flow('<b>Full training step.</b> Including the GNN, supervision, backpropagation and AdamW, 128 frames took 58.7 versus 17.0 ms on the GPU (3.44×) and 137.9 versus 34.1 ms on the CPU (4.05×). At 16 frames, cached DFS won on the GPU, 2.92 versus 4.23 ms.')
note('Apple M5 Pro, PyTorch, ten alternating blocks of four updates after warm-up, with the same batch size and detection capacity as Figure 6. The timing excludes data preparation, validation and tracking.')


begin('08    Limits of verification','What can a small residual certify?',
      'A check can establish a discrepancy. A small average squared loss cannot rule out one bad path. We therefore also evaluated a worst-path bound.')
h('A row-wise certificate')
flow('Measure total variation (TV), half the absolute row difference summed over targets. Right multiplication by a stochastic matrix cannot increase TV. For every source row, let r be the measured defect of a reference extension, α the contraction factor of its edge and R the maximum distance to the reference so far.')
eq('tv',23)
flow('Two paths entering through different edges differ by at most the sum of the two largest incoming bounds. For the same last edge, propagate the predecessor diameter multiplied by α. Take the larger case and cap at one. A lower bound comes from observed defects. This leaves a legitimate unresolved interval.')
flow('If every reference check is at most ε, the resulting worst-case coefficient is 10 on our 16-frame graph. Choosing the parent of greatest accumulated height reduces it to 7 with the same 122 comparisons. A separate backward pass can tighten the bound using coordinate-wise probability intervals.')
fig('07-certificates','<b>Figure 7.</b> The DFS-trained model at seed 11, evaluated on 218,352 detection and endpoint combinations in the 512 synthetic clips. An exhaustive oracle verified all lower and upper bounds within floating-point tolerance. The combined method resolved 91.4% at TV tolerance 0.10.',height=124)
h('When correct partial matches disagree')
flow('Under the proxy identities, the 17,018 MOT17 detections produced 1,311 failed strict checks out of 11,956. This affected 62 of 98 clips. The same test on 30,079 annotated boxes produced none. A temporary gap can therefore create a strict failure even when both endpoints are correct.')
flow('If only two different defined targets count as a contradiction, a missing reference can conceal one. For example, comparing ⊥ with A and ⊥ with B misses A versus B. Merge compatible partial maps in topological order and reject two defined targets in the same row. The union represents all surviving route outputs.')
note('On all 117,649 two-state partial-injection labellings of a three-route graph, the masked reference missed 7,512 of 29,496 conflicts. The union procedure agreed with exhaustive checking every time. These are logical checks on a finite graph, not rates of tracking error.')

begin('09    Case study','An error that two starting frames miss',
      'A frame can be reachable even when one of its detections is not. The following example comes from a held-out MOT17 video [7] after discrete assignment.')
h('MOT17-04, clip 13, supervised model seed 23')
flow('Frame 7 has 23 detections. Every one of the five routes from frame 0 to frame 7 produces the same map. That map reaches 20 of the detections. The two routes from frame 1 also agree, covering 21 detections. Neither starting frame reaches detection 9.')
root_example=json.loads((ROOT/'results/tables/root_witness.json').read_text())
for start in ['0','1']:
    reached=root_example['incoming'][start]['image']
    label('From frame '+start,L,y+13,9.0,'Strong',navy)
    for j in range(23):
        x=L+82+j*18.25
        rect(x,y,16.4,19,('#F9DDD4' if j==9 else pale if j in reached else grey))
        label(str(j),x+8.2,y+12.6,8.15,'Strong',rust if j==9 else teal if j in reached else muted,'center')
    gap(23)
gap(5)
note('<b>Figure 8.</b> Detections reached by an assigned path are green. The highlighted row 9 is absent from both images. The proxy identity of this detection first appears in the clip at step 6.')
table(['Route from frame 7','Detection sequence','Final target','Proxy identity'],[
    ('7 → 9 → 12','9 → 4 → 21','21','Same'),
    ('7 → 10 → 12','9 → 11 → 21','21','Same'),
    ('7 → 12','9 → 17','17','Different')],[149,137,92,123],22,(),9.8)
flow('Every one of the 5,450 parallel path pairs starting at frame 0 agrees. So do all 2,524 pairs from frame 1. Yet two maps from frame 7 to frame 12 disagree. Precomposing them with either initial map erases this discrepancy. A DFS check starting at frame 7 detects it.')
flow('The original link and the vote from frame 0 both select detection 17. DFS from every source, short paths and random paths all change the direct link to detection 21. The proxy annotation supports that change. This example was selected after examining the predictions.')
h('How often does a rooted test miss an entire failure?')
table(['Strict test on MOT17','Predictions','Failures','Missed'],[
    ('Frame 0, reachable subgraph','294','281','11'),
    ('Frames 0 and 1, full graph','294','281','6')],[252,95,79,75],21,(),9.7)
note('Each row compares a rooted decision with exhaustive strict equality on the same graph. The first induced graph excludes only frame 1. The two roots together cover the full graph. The 11 misses span seven clips. Six misses with both roots span three clips.')
flow('In the crowded MOT20 data, all 555 predictions already fail at frame 0. The binary decision cannot improve there. Even so, 19,863 of 393,909 conflicting triples with two defined outputs involve a row unreachable from either root. A triple consists of a starting frame, a detection and an ending frame.')
note('See root_audit.py and the table root_coverage.csv. This test concerns equality after precomposition. An undirected spanning forest used to construct heuristic votes is a separate baseline.')

begin('10    Matched comparison','Where should the comparison start?',
      'Removing a shared prefix makes a stronger test. Does it also improve the votes used for matching? We examined this question after the transfer study.')
h('Hold the branches and the number of votes fixed')
flow('The first two DFS trees give 21 and 19 equations. Strip the common prefix from each. This gives exactly the 40 comparisons in which paths diverge at the start, once each. Both versions cast 175 votes, with the same count on each of the 38 edges. Removing a prefix also shortens the matrix products.')
flow('For a shared prefix C and branches P and Q, the inner product of CP and CQ weights the branches by CᵀC. Removing C replaces that factor by the identity. For a hard partial injection, CᵀC on observed detections is a diagonal mask that drops unreached rows. A soft prefix can mix rows too.')
table(['Source group','Two roots','Split','Random 40','Split − roots'],[
    ('MOT17, all','89.459%','89.754%','89.692%','+0.295 pp'),
    ('MOT20, all','86.947%','87.335%','87.220%','+0.388 pp'),
    ('MOT17, unreached','80.644%','81.379%','81.440%','+0.736 pp'),
    ('MOT20, unreached','77.345%','79.467%','79.634%','+2.122 pp')],[144,83,80,92,102],21,(1,),9.35)
note('Mean link micro-F1 over three seeds, with β = 2 for every rule. Differences use unrounded values. Random 40 matches the split endpoint counts and can have a different number of votes. Unreached means that no hard path from either initial frame reaches that source detection under the frozen supervised model.')
fig('11-prefix-effect','<b>Figure 9.</b> Link F1 gain from starting at the split instead of the two initial frames, by video. The mean change across seeds is positive for each of the eleven videos. The larger effects in the unreached group are descriptive. Group membership depends on the baseline assignments.',height=173)
flow('For proxy identities absent at both initial frames, the split gain over the two roots was 0.710 pp on MOT17 and 0.859 pp on MOT20. This group includes unmatched detections. On the unreached rows, the random control slightly outperformed the split schedule in both datasets.')
note('The result supports changing the starting point in this setting. Other schedules can work well. See COVER.md for the proof of the correspondence and visibility_protocol.md for the post-hoc design.')

begin('11    Held-out comparison','A test on seven more videos',
      'We fixed the 40-pair contrast before making any MOT15 predictions. Five videos favored the split. Two favored starting at the initial frames.')
flow('We excluded four possible overlaps with MOT17 using length, frame rate, resolution and scene descriptions [7, 10]. We kept all public detections on the sampled frames and used a constant confidence feature because the score scales differ. The three MOT17 models, vote weight 2 and rejection cost 0.35 stayed fixed.')
flow('The seven videos yielded 125 clips, 11,331 detections and 15,069 reference links. Starting at each split raised link F1 from <b>70.842% to 71.244%</b>. The gain was <b>0.401 pp</b> using unrounded scores, with a paired 95% interval of <b>[+0.052, +0.971] pp</b>. The supervised model scored 69.922%, DFS 71.114%, random 40 pairs 71.133% and the height tree 71.307%.')
fig('12-mot15-holdout','<b>Figure 10.</b> Numbers beside each video give its count of reference links. The diamond pools counts before averaging F1 over three model seeds. The interval resamples whole videos and model seeds together in 20,000 paired draws. The bars show the change within each video.',height=194)
h('Where the comparison failed')
flow('Across three runs on ETH-Sunnyday, the split produced a net six additional correct links and 31 more false links. TUD-Campus had only one complete clip. There the split lost two correct links and added five false links in total. The videos also differ in size. Giving each equal weight reduced the average gain to 0.167 pp.')
h('Does the direction of a vote matter?')
flow('A prefix can shrink the total vote for a row and change which target receives it. At equal total vote per row, switching from rooted to split target proportions still helped. With the rooted totals held fixed, the changes were +0.146 pp on MOT15, +0.128 on MOT17 and +0.136 on MOT20. These are descriptive interventions before assignment.')
note('The sequence screen cannot rule out all shared locations. Excluding both ETH videos gave +0.233 pp. A subsequent enumeration of the bootstrap distribution on those five videos gave [−0.006, +0.759] pp. See holdout_protocol.md and HOLDOUT.md. These clips evaluate individual links only.')


begin('12    Transfer to a pretrained tracker','Can a tracker keep the same ID?',
      'A man in a checked shirt passes behind another pedestrian. When he reappears, a tracker must decide whether to continue track 34 or start a new one.')
img(ROOT.parent/'lu_transfer/Occlusion_Example.png',M,None,7)
note('<b>Figure 11.</b> MOT17-11-DPM, ground-truth pedestrian 39. Frames 675, 704 and 730 show the two clear views and the occlusion. The decision occurs at frame 722, after the last detection at 687. Cropped frames with our annotations. <link color="'+blue+'" href="https://motchallenge.net/data/MOT17/">MOTChallenge, MOT16 sequence</link>, <link color="'+blue+'" href="https://creativecommons.org/licenses/by-nc-sa/3.0/">CC BY-NC-SA 3.0</link>.')
h('Six frames give eight alternative routes')
flow('Take frames 683, 685 and 687 before the gap and 722, 724 and 726 after it. Connect consecutive frames within each triple. The three earlier frames can each connect to the three later ones. Of the nine possible connections across the gap, we want to check 687 → 722.')
flow('There are 80 pairs of directed paths with common endpoints in this graph. Running the depth-first search in [1] from each start gives 15 comparisons. Removing the seven with a shared prefix leaves eight. On this small graph we can also list them by hand.')
h('A vote that can say “no match”')
flow('Compare 685 → 724 with 685 → 687 → 722 → 724. To score the central link without using it, take the route 687 → 685 → 724 → 722. The network in [6] predicts matches in both directions. Multiply the three real-box probability matrices and assign any missing row mass to “no match.”')
flow('Average the eight distributions to obtain Q. Replace the direct prediction P with <b>(P + 2Q) / 3</b> before assignment. We do this in both directions. The tracker combines these scores across recent observations. In this example only the eight-path score exceeds the threshold of 0.300.')
note('The two trackers see the same boxes. This selected case illustrates one successful repair. Elsewhere in the same video another pedestrian acquires a new ID, leaving both runs with 14 switches on this sequence.')

begin('13    Transfer results','Fewer identity switches on MOT17',
      'We used the published Lu et al. model [6] without retraining. We held the input boxes, motion model, thresholds and track filtering fixed.')
h('Paired comparison on the seven training videos')
flow('We ran the tracker on 5,316 distinct frames, each with three sets of detections refined by Tracktor++. TrackEval pooled counts over the 21 sequence and detector combinations. IDF1 measures how consistently predicted tracks agree with annotated identities across time.')
table(['Condition','IDF1','HOTA','MOTA','ID switches'],[
    ('Published prediction files','69.041','62.122','64.760','544'),
    ('Original tracker, our run','69.242','62.317','64.826','498'),
    ('Direct 16-frame transfer','69.224','62.300','64.818','499'),
    ('Two local alternatives','69.476','62.407','64.837','498'),
    ('Eight alternatives','69.632','62.504','64.830','479')],[207,65,65,65,99],23,(4,),9.5)
note('Our rerun and the archived tracks differ. We compared all modifications with our own unmodified run, using identical model outputs. Differences use unrounded scores. The cause of the discrepancy with the archived tracks is unresolved.')
h('What changed after the first experiment?')
flow('The original 16-frame transfer lowered IDF1 by 0.019 points. We then focused on gaps of 5 to 39 frames and tested whether paths could vote for absence. The best exploratory version raised IDF1 by <b>0.389 points</b> and HOTA by <b>0.187 points</b>. It produced <b>19 fewer ID switches</b>. MOTA changed by only 0.004 points.')
flow('Correcting only the probability that any match exists gave +0.333 IDF1. Redistributing probability only among candidate identities gave +0.041. The tracker makes discrete assignments, so the separate effects need not add up.')
h('How far does the evidence extend?')
flow('IDF1 rose in six of seven videos. Excluding one whole video at a time left gains of +0.321 to +0.527 points. Eight paths beat two by 0.156 points, but the central 95% of the paired scene-bootstrap differences ranged from −0.099 to +0.644. These seven scenes do not establish that eight paths consistently outperform two.')
flow('We selected the variant after examining these training videos. The correction also uses up to four future frames, about 133 ms of buffering at 30 frames per second. An independent evaluation with a baseline that has the same lookahead is still needed.')
note('The repository includes the full selection history in lu_transfer/PROTOCOL.md and all twenty conditions in lu_transfer/comparison.csv. The <link color="'+blue+'" href="https://github.com/amazon-science/path-consistency">original tracker</link> and <link color="'+blue+'" href="https://github.com/JonathonLuiten/TrackEval">TrackEval</link> are available from their authors. We report no hidden-test ranking.')

begin('14    Project record','Contributions and challenges',
      'The project started with a question about a mathematical guarantee. The experiments separate that guarantee from the accuracy of a learned matching rule.')
h('Individual contributions')
for member in team:
    flow('<b>'+escape(member['name'])+'</b>  '+escape(member['contribution']))
h('How the design changed')
flow('<b>1. A single start hides new arrivals.</b> A prediction can merge inputs into the missing state. We constructed a small counterexample, then searched for the same mechanism in frozen predictions. We restricted one comparison to reachable vertices and repeated it with both initial vertices. The example on page 10 survives both controls.')
flow('<b>2. Some correct correspondences violate strict equality.</b> A detector can miss a person in the middle of a route. We compared annotated boxes with noisy detections, distinguished strict equality from compatibility, and tested a union algorithm exhaustively. Nine real missed conflicts can be replayed in the demo.')
flow('<b>3. The original accuracy hypothesis failed.</b> A smaller penalty coexisted with lower F1. We retained the paired comparison and recorded a separate exploratory experiment on inference. Before measuring MOT20 link accuracy we fixed the target rule, thresholds, seeds and metrics. A full-track diagnostic then checked whether better local decisions protected identity over time.')
flow('<b>4. Longer clips make the loss expensive.</b> A direct implementation stores many products with common prefixes. We compressed those prefixes into weighted matrix products, differentiated through the recurrence and checked both loss and gradients against explicit paths. End-to-end measurements include the model and optimizer.')
flow('<b>5. The random control was stronger than expected.</b> Its endpoint quotas force an exact basis on the complete graph. After edge deletions the probability can change. On one graph only 666 of 1,500 draws were complete, close to the exact probability of 4/9. The argument and a concrete failed draw appear in <b>RANDOM_CHECKS.md</b>.')
h('Computational assistance')
flow('AI tools assisted with the literature search, implementation, experiments, derivations, numerical checks and drafting. The published diagram-verification result belongs to its cited authors. The separate mathematical supplement is a working draft and has not undergone independent peer review.')
flow('The project protocols distinguish the initial training hypothesis, the held-out link comparison and the exploratory transfer to a pretrained tracker.')
note('The source files for this report are render_report.py and team.csv. The appendix on ordered graphs is supplied separately as All_source_path_losses.pdf.')

begin('15    Reproduction and sources','How to check the results',
      'The archive contains the source, stored predictions, fitted weights, comparison protocols, test suite and the numerical tables behind the figures.')
h('Reproduction')
flow('Run these commands in <b>study/</b> with Python 3.12 and <b>requirements.txt</b>. The first command verifies saved results offline. The second runs a small CPU experiment. The third regenerates the GNN study. See <b>lu_transfer/REPRODUCE.md</b> for the tracker.')
for command in ['python reproduce.py verify','python reproduce.py smoke --device cpu','python reproduce.py full --device auto']:
    label(command,L+10,y+10,9.6,'Code',teal)
    y+=16
gap(5)
flow('Synthetic training used seeds 11, 23 and 47 plus seven repeats. The label mask, initialization and batch order are paired. MOT17 uses a different validation video in each fold. The protocol files distinguish fixed comparisons from exploratory work.')
flow('Use <b>THEORY.md</b> for proofs and <b>results/tables</b> for numerical results. The study draws on [4–6] and uses its own architecture and evaluation protocol.')
flow('<b>Full rerun on the same Mac.</b> All 972 saved assignment arrays, 231 track component arrays and 8,800 count arrays matched exactly. Of 506 fitted models, 223 had slightly different weights. The largest absolute difference was 2.70 × 10⁻⁵ or less. The 128-frame GPU speedup was 3.20× on the rerun. A separate CPU retraining of 39 models changed two of 5,261,295 assignment decisions. The DFS and MC contrast was unchanged.')
h('References and data')
ref(1,'A. Malko and I. Spiridonov (2025).','Tight complexity bounds for diagram commutativity verification. Section 6.3.','https://arxiv.org/pdf/2509.11331#page=21')
ref(2,'K. Murota (1984).','Homotopy Base of Acyclic Graphs. University of Tsukuba, No. 238.','https://infoshako.sk.tsukuba.ac.jp/~databank/pdf/238.pdf')
ref(3,'K. Murota and S. Fujishige (1987).','Finding a homotopy base for directed paths in an acyclic graph. Discrete Applied Mathematics.','https://www.sciencedirect.com/science/article/pii/0166218X87900102')
ref(4,'Z. Zhang et al. (2019).','Path-Invariant Map Networks. CVPR.','https://arxiv.org/abs/1812.11647')
ref(5,'X. Jiang et al. (2019).','Graph Neural Based End-to-end Data Association Framework for Online Multiple-Object Tracking.','https://arxiv.org/abs/1907.05315')
ref(6,'Z. Lu et al. (2024).','Self-Supervised Multi-Object Tracking with Path Consistency. CVPR.','https://arxiv.org/abs/2404.05136')
ref(7,'MOTChallenge.','MOT17 training data, FRCNN detections and annotations.','https://motchallenge.net/data/MOT17/')
ref(8,'P. Dendorfer et al. (2020).','MOT20 benchmark, public training annotations and detections.','https://motchallenge.net/data/MOT20/')
ref(9,'E. Ristani et al. (2016).','Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking. ECCV Workshops.','https://arxiv.org/abs/1609.01775')
ref(10,'MOTChallenge.','MOT15 training videos, public detections, annotations and sequence metadata.','https://motchallenge.net/data/MOT15/')
gap(3)
note('Data credit goes to MOTChallenge and the original sequence contributors. Follow the dataset terms linked above. The archive excludes the source datasets. The research materials were developed with AI assistance. No priority or benchmark-ranking claim is made.')
end()
c.save()
